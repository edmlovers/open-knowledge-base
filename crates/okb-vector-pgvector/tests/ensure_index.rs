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

fn spec(index_name: &str, dimensions: u32) -> IndexSpec {
    IndexSpec {
        index: IndexRef {
            knowledge_base_id: KnowledgeBaseId::new(),
            index_name: index_name.into(),
            field_mapping: FieldMapping::default(),
        },
        dimensions,
    }
}

async fn column_type(pool: &PgPool, table: &str, column: &str) -> Option<String> {
    sqlx::query_scalar(
        "SELECT format_type(atttypid, atttypmod) FROM pg_attribute
         WHERE attrelid = to_regclass($1) AND attname = $2",
    )
    .bind(table)
    .bind(column)
    .fetch_optional(pool)
    .await
    .expect("query")
}

#[tokio::test]
async fn creates_a_table_with_an_hnsw_index_sized_to_the_model() {
    let (_c, pool) = pgvector().await;
    let store = PgVectorStore::new(pool.clone());

    store.ensure_index(&spec("kb_a", 8)).await.expect("ensure");

    assert_eq!(
        column_type(&pool, "kb_a", "embedding").await.as_deref(),
        Some("vector(8)")
    );
    assert_eq!(
        column_type(&pool, "kb_a", "text").await.as_deref(),
        Some("text")
    );
    assert_eq!(
        column_type(&pool, "kb_a", "metadata").await.as_deref(),
        Some("jsonb")
    );
    let index: String = sqlx::query_scalar(
        "SELECT indexdef FROM pg_indexes WHERE tablename = 'kb_a' AND indexname = 'kb_a_vector_idx'",
    )
    .fetch_one(&pool)
    .await
    .expect("vector index");
    assert!(
        index.contains("USING hnsw (embedding vector_cosine_ops)"),
        "{index}"
    );
}

#[tokio::test]
async fn is_idempotent() {
    let (_c, pool) = pgvector().await;
    let store = PgVectorStore::new(pool.clone());
    store.ensure_index(&spec("kb_b", 8)).await.expect("first");
    store.ensure_index(&spec("kb_b", 8)).await.expect("second");

    // Concurrent calls must not race on CREATE EXTENSION / CREATE TABLE.
    let s = spec("kb_c", 4);
    let results = tokio::join!(
        store.ensure_index(&s),
        store.ensure_index(&s),
        store.ensure_index(&s)
    );
    assert!(
        results.0.is_ok() && results.1.is_ok() && results.2.is_ok(),
        "{results:?}"
    );
}

#[tokio::test]
async fn rejects_an_existing_table_with_other_dimensions() {
    let (_c, pool) = pgvector().await;
    let store = PgVectorStore::new(pool);
    store.ensure_index(&spec("kb_d", 8)).await.expect("ensure");
    let err = store.ensure_index(&spec("kb_d", 16)).await.unwrap_err();
    assert!(
        matches!(err, Error::Conflict(ref m) if m.contains("vector(8)")),
        "{err}"
    );
}

#[tokio::test]
async fn rejects_unsafe_names_and_unsupported_sizes() {
    let (_c, pool) = pgvector().await;
    let store = PgVectorStore::new(pool);
    for name in ["Kb", "kb-x", "kb\"; DROP TABLE x; --", "1kb", ""] {
        let err = store.ensure_index(&spec(name, 8)).await.unwrap_err();
        assert!(matches!(err, Error::InvalidInput(_)), "{name}: {err}");
    }
    let err = store.ensure_index(&spec("kb_e", 3072)).await.unwrap_err();
    assert!(matches!(err, Error::Unsupported(_)), "{err}");
}

#[tokio::test]
async fn drop_index_removes_the_table() {
    let (_c, pool) = pgvector().await;
    let store = PgVectorStore::new(pool.clone());
    let s = spec("kb_f", 8);
    store.ensure_index(&s).await.expect("ensure");
    store.drop_index(&s.index).await.expect("drop");
    store.drop_index(&s.index).await.expect("drop again");
    assert_eq!(column_type(&pool, "kb_f", "embedding").await, None);
}
