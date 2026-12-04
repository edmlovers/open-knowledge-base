//! Knowledge base endpoints against a real Postgres + pgvector (testcontainers)
//! and a stub OpenAI-compatible embedding server.

use std::time::Duration;

use okb_core::ids::KnowledgeBaseId;
use okb_core::model::FieldMapping;
use okb_core::vector::{IndexRef, IndexSpec};
use okb_vector_pgvector::PgVectorStore;

use axum::body::{Body, to_bytes};
use axum::http::{Request, StatusCode};
use axum::routing::post;
use axum::{Json, Router};
use okb_control_plane::AppDb;
use okb_core::config::AppConfig;
use okb_server::router;
use serde_json::{Value, json};
use sqlx::PgPool;
use testcontainers::core::{IntoContainerPort, WaitFor};
use testcontainers::runners::AsyncRunner;
use testcontainers::{ContainerAsync, GenericImage, ImageExt};
use tower::ServiceExt;

/// Answers model `vec-N` with N-dimensional vectors and fails for `fail`.
async fn stub_embeddings(Json(body): Json<Value>) -> axum::response::Response {
    use axum::response::IntoResponse;
    let model = body["model"].as_str().unwrap_or_default();
    let Some(dims) = model
        .strip_prefix("vec-")
        .and_then(|n| n.parse::<usize>().ok())
    else {
        return (StatusCode::SERVICE_UNAVAILABLE, "model overloaded").into_response();
    };
    let count = body["input"].as_array().map_or(0, Vec::len);
    let data: Vec<Value> = (0..count)
        .map(|i| json!({ "index": i, "embedding": vec![0.5_f32; dims] }))
        .collect();
    Json(json!({ "data": data })).into_response()
}

async fn start_stub() -> String {
    let app = Router::new().route("/v1/embeddings", post(stub_embeddings));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind");
    let addr = listener.local_addr().expect("addr");
    tokio::spawn(async move { axum::serve(listener, app).await.expect("serve") });
    format!("http://{addr}/v1")
}

struct Harness {
    _container: ContainerAsync<GenericImage>,
    app: Router,
    vectors: PgPool,
    db: AppDb,
}

/// One container holding two databases: the app DB and the vector DB stay
/// separate (ADR 0002) without paying for two containers.
async fn harness(migrate: bool) -> Harness {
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
    let url = |db: &str| format!("postgres://postgres:okb@127.0.0.1:{port}/{db}");

    let admin = connect(&url("postgres")).await;
    sqlx::query("CREATE DATABASE okb_vectors")
        .execute(&admin)
        .await
        .expect("create vector database");
    admin.close().await;

    let db = AppDb::connect(&url("postgres")).await.expect("app db");
    if migrate {
        db.migrate().await.expect("migrate");
    }
    let vectors = connect(&url("okb_vectors")).await;

    let config = AppConfig::from_toml_str(&format!(
        r#"
        version = 1
        [app_db]
        url_env = "APP_DATABASE_URL"

        [providers.stub]
        kind = "openai_compatible"
        base_url = "{stub}"

        [providers.cohere]
        kind = "cohere"
        api_key_env = "COHERE_API_KEY"

        [[embedding_models]]
        id = "small"
        provider = "stub"
        model = "vec-8"
        dimensions = 8

        [[embedding_models]]
        id = "misdeclared"
        provider = "stub"
        model = "vec-8"
        dimensions = 16

        [[embedding_models]]
        id = "overloaded"
        provider = "stub"
        model = "fail"
        dimensions = 8

        [[embedding_models]]
        id = "cohere"
        provider = "cohere"
        model = "embed"
        dimensions = 8

        [vector_stores.main]
        kind = "pgvector"
        url_env = "VECTOR_DATABASE_URL"
        "#,
        stub = start_stub().await
    ))
    .expect("config");
    let vector_url = url("okb_vectors");
    let env = move |name: &str| (name == "VECTOR_DATABASE_URL").then(|| vector_url.clone());
    let control_plane =
        okb_server::bootstrap::control_plane(&config, &db, &env).expect("control plane");
    Harness {
        _container: container,
        app: router(control_plane),
        vectors,
        db,
    }
}

async fn connect(url: &str) -> PgPool {
    // The image restarts Postgres once after initdb; retry until it stays up.
    for _ in 0..60 {
        if let Ok(pool) = PgPool::connect(url).await {
            if sqlx::query("SELECT 1").execute(&pool).await.is_ok() {
                return pool;
            }
        }
        tokio::time::sleep(Duration::from_millis(500)).await;
    }
    panic!("Postgres did not accept connections");
}

impl Harness {
    async fn call(&self, request: Request<Body>) -> (StatusCode, Value) {
        let res = self.app.clone().oneshot(request).await.expect("response");
        let status = res.status();
        let body = to_bytes(res.into_body(), usize::MAX).await.expect("body");
        let value = if body.is_empty() {
            Value::Null
        } else {
            serde_json::from_slice(&body)
                .unwrap_or_else(|_| Value::String(String::from_utf8_lossy(&body).into_owned()))
        };
        (status, value)
    }

    async fn get(&self, path: &str) -> (StatusCode, Value) {
        self.call(Request::get(path).body(Body::empty()).expect("request"))
            .await
    }

    async fn create(&self, body: Value) -> (StatusCode, Value) {
        self.call(
            Request::post("/v1/knowledge-bases")
                .header("content-type", "application/json")
                .body(Body::from(body.to_string()))
                .expect("request"),
        )
        .await
    }

    /// What a user does before creating a KB: create the table.
    async fn create_table(&self, table: &str, dimensions: u32, fields: FieldMapping) {
        PgVectorStore::new(self.vectors.clone())
            .create_table(&IndexSpec {
                index: IndexRef {
                    knowledge_base_id: KnowledgeBaseId::new(),
                    index_name: table.into(),
                    field_mapping: fields,
                },
                dimensions,
            })
            .await
            .expect("create table");
    }
}

fn request(name: &str, model: &str, table: &str) -> Value {
    json!({
        "name": name,
        "knowledgeBaseConfiguration": {
            "vectorKnowledgeBaseConfiguration": { "embeddingModelId": model }
        },
        "storageConfiguration": { "vectorStoreId": "main", "tableName": table },
    })
}

#[tokio::test]
async fn creates_lists_and_gets_a_knowledge_base() {
    let h = harness(true).await;
    let (status, list) = h.get("/v1/knowledge-bases").await;
    assert_eq!((status, list), (StatusCode::OK, json!({ "items": [] })));

    // The user's own table, in its own schema with its own column names.
    sqlx::query("CREATE SCHEMA kb")
        .execute(&h.vectors)
        .await
        .expect("schema");
    let fields = FieldMapping {
        primary_key_field: "chunk_id".into(),
        vector_field: "vec".into(),
        text_field: "body".into(),
        metadata_field: "meta".into(),
    };
    h.create_table("kb.docs", 8, fields).await;
    let mut body = request("docs", "small", "kb.docs");
    body["description"] = json!("Product docs");
    body["defaultSearchType"] = json!("HYBRID");
    body["storageConfiguration"]["fieldMapping"] = json!({
        "primaryKeyField": "chunk_id", "vectorField": "vec", "textField": "body", "metadataField": "meta",
    });
    let (status, kb) = h.create(body).await;
    assert_eq!(status, StatusCode::CREATED, "{kb}");

    let id = kb["knowledgeBaseId"].as_str().expect("id").to_owned();
    assert_eq!(kb["name"], "docs");
    assert_eq!(kb["description"], "Product docs");
    assert_eq!(kb["status"], "ACTIVE");
    assert_eq!(kb["defaultSearchType"], "HYBRID");
    assert_eq!(
        kb["knowledgeBaseConfiguration"],
        json!({ "vectorKnowledgeBaseConfiguration": { "embeddingModelId": "small", "dimensions": 8 } })
    );
    assert_eq!(
        kb["storageConfiguration"],
        json!({
            "vectorStoreId": "main",
            "tableName": "kb.docs",
            "fieldMapping": {
                "primaryKeyField": "chunk_id", "vectorField": "vec", "textField": "body", "metadataField": "meta",
            },
        })
    );
    // The provider-side model name is stored but never returned.
    assert!(!kb.to_string().contains("vec-8"), "{kb}");

    let (status, got) = h.get(&format!("/v1/knowledge-bases/{id}")).await;
    assert_eq!((status, &got), (StatusCode::OK, &kb));

    // The default field mapping matches what `okb vector-table sql` creates.
    h.create_table("notes", 8, FieldMapping::default()).await;
    let (status, second) = h.create(request("notes", "small", "notes")).await;
    assert_eq!(status, StatusCode::CREATED, "{second}");
    assert_eq!(
        second["storageConfiguration"]["fieldMapping"],
        json!({ "primaryKeyField": "id", "vectorField": "embedding", "textField": "text", "metadataField": "metadata" })
    );
    let (status, list) = h.get("/v1/knowledge-bases").await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(list["items"], json!([second, kb]), "newest first");

    // The snapshot of the model is stored, and the database refuses changes.
    let stored =
        h.db.knowledge_bases()
            .get(KnowledgeBaseId(id.parse().expect("uuid")))
            .await
            .expect("get")
            .expect("exists");
    assert_eq!(stored.embedding.model, "vec-8");
    let err = sqlx::query("UPDATE knowledge_bases SET index_name = 'other'")
        .execute(h.db.pool())
        .await
        .unwrap_err();
    assert!(err.to_string().contains("cannot change"), "{err}");
}

#[tokio::test]
async fn rejects_invalid_requests_without_recording_anything() {
    let h = harness(true).await;
    h.create_table("docs", 8, FieldMapping::default()).await;
    h.create_table("wide", 16, FieldMapping::default()).await;

    let custom = |field: &str, column: &str| {
        let mut b = request("x", "small", "docs");
        b["storageConfiguration"]["fieldMapping"] = json!({ field: column });
        b
    };
    for (body, expected) in [
        // The model returns 8 dimensions but the catalog declares 16.
        (request("x", "misdeclared", "wide"), "8 dimensions"),
        // The table does not fit the model.
        (
            request("x", "small", "wide"),
            "vector(16), expected vector(8)",
        ),
        (request("x", "small", "missing"), "okb vector-table sql"),
        (custom("textField", "content"), "no column content"),
        (custom("textField", "embedding"), "mapped twice"),
        (request("x", "small", "Bad-Name"), "not a valid name"),
        (request("x", "nope", "docs"), "unknown embedding model"),
        (
            {
                let mut b = request("x", "small", "docs");
                b["storageConfiguration"]["vectorStoreId"] = json!("nope");
                b
            },
            "unknown vector store",
        ),
        (request("bad name", "small", "docs"), "name"),
        (request("x", "cohere", "docs"), "cannot call yet"),
        (
            {
                let mut b = request("x", "small", "docs");
                b["description"] = json!("d".repeat(201));
                b
            },
            "description",
        ),
        // Unknown fields are rejected, so a typo never silently picks a default.
        (custom("textFeld", "body"), "textFeld"),
        (
            {
                let mut b = request("x", "small", "docs");
                b["storageConfiguration"]["indexName"] = json!("docs");
                b
            },
            "indexName",
        ),
    ] {
        let (status, res) = h.create(body.clone()).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{body} -> {res}");
        let message = res["message"].as_str().expect("JSON message");
        assert!(
            message.contains(expected),
            "{expected:?} not in {message:?}"
        );
    }

    let (status, list) = h.get("/v1/knowledge-bases").await;
    assert_eq!((status, list), (StatusCode::OK, json!({ "items": [] })));
}

#[tokio::test]
async fn reports_conflicts_provider_failures_and_missing_knowledge_bases() {
    let h = harness(true).await;
    h.create_table("docs", 8, FieldMapping::default()).await;
    h.create_table("other", 8, FieldMapping::default()).await;

    let (status, body) = h.create(request("docs", "small", "docs")).await;
    assert_eq!(status, StatusCode::CREATED);
    assert_eq!(
        body["storageConfiguration"]["tableName"], "public.docs",
        "the table is stored under its canonical name"
    );
    let (status, body) = h.create(request("docs", "small", "other")).await;
    assert_eq!(status, StatusCode::CONFLICT, "{body}");
    let (status, body) = h.create(request("again", "small", "docs")).await;
    assert_eq!(
        status,
        StatusCode::CONFLICT,
        "one table per knowledge base: {body}"
    );
    let (status, body) = h.create(request("again", "small", "public.docs")).await;
    assert_eq!(
        status,
        StatusCode::CONFLICT,
        "another spelling of the same table: {body}"
    );

    let (status, body) = h.create(request("other", "overloaded", "other")).await;
    assert_eq!(status, StatusCode::BAD_GATEWAY, "{body}");
    assert!(
        body["message"].as_str().expect("message").contains("503"),
        "{body}"
    );

    for id in ["0190a1b2-c3d4-7e5f-8a9b-0c1d2e3f4a5b", "not-a-uuid"] {
        let (status, body) = h.get(&format!("/v1/knowledge-bases/{id}")).await;
        assert_eq!(status, StatusCode::NOT_FOUND, "{body}");
        assert!(body["message"].is_string(), "{body}");
    }
}

#[tokio::test]
async fn the_server_refuses_an_unmigrated_app_database() {
    let h = harness(false).await;
    let err = h.db.check_migrations().await.unwrap_err();
    assert!(err.to_string().contains("okb migrate"), "{err}");

    h.db.migrate().await.expect("migrate");
    h.db.check_migrations().await.expect("migrated");
    assert_eq!(h.db.migrate().await.expect("migrate again"), 0);

    // A newer okb migrated this database, then the binary was rolled back.
    sqlx::query(
        "INSERT INTO _sqlx_migrations (version, description, success, checksum, execution_time)
         VALUES (99991231000000, 'from the future', true, '\\x00', 0)",
    )
    .execute(h.db.pool())
    .await
    .expect("insert");
    let err = h.db.check_migrations().await.unwrap_err();
    assert!(err.to_string().contains("newer version"), "{err}");
}
