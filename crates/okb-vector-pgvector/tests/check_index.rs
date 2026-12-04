//! Runs against a real pgvector in Docker (testcontainers).

use std::time::Duration;

use okb_core::Error;
use okb_core::ids::KnowledgeBaseId;
use okb_core::model::FieldMapping;
use okb_core::vector::{IndexRef, IndexSpec, VectorStore};
use okb_vector_pgvector::PgVectorStore;
use sqlx::PgPool;
use testcontainers::core::{IntoContainerPort, WaitFor};
use testcontainers::runners::AsyncRunner;
use testcontainers::{ContainerAsync, GenericImage, ImageExt};

async fn pgvector() -> (ContainerAsync<GenericImage>, PgPool) {
    let container = GenericImage::new("pgvector/pgvector", "0.8.2-pg17-bookworm")
        .with_exposed_port(5432.tcp())
        .with_wait_for(WaitFor::message_on_stderr(
            "database system is ready to accept connections",
        ))
        .with_env_var("POSTGRES_PASSWORD", "okb")
        .start()
        .await
        .expect("start pgvector container");
    let port = container
        .get_host_port_ipv4(5432.tcp())
        .await
        .expect("port");
    let url = format!("postgres://postgres:okb@127.0.0.1:{port}/postgres");
    // The image restarts Postgres once after initdb; retry until it stays up.
    for _ in 0..60 {
        if let Ok(pool) = PgPool::connect(&url).await {
            if sqlx::query("SELECT 1").execute(&pool).await.is_ok() {
                return (container, pool);
            }
        }
        tokio::time::sleep(Duration::from_millis(500)).await;
    }
    panic!("pgvector did not accept connections");
}

fn spec(table: &str, dimensions: u32) -> IndexSpec {
    IndexSpec {
        index: IndexRef {
            knowledge_base_id: KnowledgeBaseId::new(),
            index_name: table.into(),
            field_mapping: FieldMapping::default(),
        },
        dimensions,
    }
}

async fn exec(pool: &PgPool, sql: &str) {
    sqlx::query(sql).execute(pool).await.expect(sql);
}

fn invalid(err: Error) -> String {
    match err {
        Error::InvalidInput(m) => m,
        other => panic!("expected InvalidInput, got {other}"),
    }
}

#[tokio::test]
async fn accepts_the_table_okb_recommends() {
    let (_c, pool) = pgvector().await;
    let store = PgVectorStore::new(pool.clone());

    store.create_table(&spec("docs", 8)).await.expect("create");
    store.check_index(&spec("docs", 8)).await.expect("check");

    // In another schema, with its own column names.
    exec(&pool, "CREATE SCHEMA kb").await;
    let mut s = spec("kb.docs", 8);
    s.index.field_mapping = FieldMapping {
        primary_key_field: "chunk_id".into(),
        vector_field: "vec".into(),
        text_field: "body".into(),
        metadata_field: "meta".into(),
    };
    store.create_table(&s).await.expect("create in schema");
    store.check_index(&s).await.expect("check in schema");

    // Creating it again fails instead of silently doing nothing.
    assert!(store.create_table(&spec("docs", 8)).await.is_err());
}

#[tokio::test]
async fn accepts_a_bedrock_style_uuid_primary_key_and_ivfflat() {
    let (_c, pool) = pgvector().await;
    exec(&pool, "CREATE EXTENSION vector").await;
    exec(
        &pool,
        "CREATE TABLE bedrock_kb (
            id uuid PRIMARY KEY, embedding vector(8), chunks text, metadata jsonb,
            document_id uuid, data_source_id uuid, document_version text, source_uri text,
            text_search tsvector)",
    )
    .await;
    exec(
        &pool,
        "CREATE INDEX ON bedrock_kb USING ivfflat (embedding vector_l2_ops)",
    )
    .await;
    let mut s = spec("bedrock_kb", 8);
    s.index.field_mapping.text_field = "chunks".into();
    PgVectorStore::new(pool)
        .check_index(&s)
        .await
        .expect("check");
}

#[tokio::test]
async fn explains_what_is_wrong_with_a_table() {
    let (_c, pool) = pgvector().await;
    let store = PgVectorStore::new(pool.clone());

    let m = invalid(store.check_index(&spec("missing", 8)).await.unwrap_err());
    assert!(
        m.contains("does not exist") && m.contains("okb vector-table sql"),
        "{m}"
    );
    let m = invalid(
        store
            .check_index(&spec("nosuch.docs", 8))
            .await
            .unwrap_err(),
    );
    assert!(m.contains("does not exist"), "{m}");

    store.create_table(&spec("docs", 8)).await.expect("create");
    let m = invalid(store.check_index(&spec("docs", 16)).await.unwrap_err());
    assert!(m.contains("vector(8)") && m.contains("vector(16)"), "{m}");

    let mut s = spec("docs", 8);
    s.index.field_mapping.text_field = "content".into();
    let m = invalid(store.check_index(&s).await.unwrap_err());
    assert!(m.contains("no column content"), "{m}");

    exec(&pool, "ALTER TABLE docs DROP COLUMN source_uri").await;
    let m = invalid(store.check_index(&spec("docs", 8)).await.unwrap_err());
    assert!(m.contains("source_uri"), "{m}");

    // Right columns, but no primary key and no vector index.
    store.create_table(&spec("bare", 8)).await.expect("create");
    exec(&pool, "ALTER TABLE bare DROP CONSTRAINT bare_pkey").await;
    let m = invalid(store.check_index(&spec("bare", 8)).await.unwrap_err());
    assert!(m.contains("primary key"), "{m}");
    exec(&pool, "ALTER TABLE bare ADD PRIMARY KEY (id)").await;
    exec(&pool, "DROP INDEX bare_vector_idx").await;
    let m = invalid(store.check_index(&spec("bare", 8)).await.unwrap_err());
    assert!(m.contains("HNSW"), "{m}");
}

#[tokio::test]
async fn rejects_unsafe_names_and_unsupported_sizes() {
    let (_c, pool) = pgvector().await;
    let store = PgVectorStore::new(pool);
    for name in ["Kb", "kb-x", "kb\"; DROP TABLE x; --", "1kb", "", "a.b.c"] {
        let err = store.check_index(&spec(name, 8)).await.unwrap_err();
        assert!(matches!(err, Error::InvalidInput(_)), "{name}: {err}");
    }
    let err = store.check_index(&spec("docs", 3072)).await.unwrap_err();
    assert!(matches!(err, Error::Unsupported(_)), "{err}");
}
