//! Knowledge base endpoints against a real Postgres + pgvector (testcontainers)
//! and a stub OpenAI-compatible embedding server.

use std::sync::{Arc, Mutex};
use std::time::Duration;

use async_trait::async_trait;
use okb_core::ids::DataSourceId;
use okb_core::model::KnowledgeBaseStatus;
use okb_core::vector::{
    ChunkRecord, DeleteSelector, IndexRef, IndexSpec, ScoredChunk, StoredDocumentVersion,
    VectorQuery, VectorStore, VectorStoreCapabilities,
};
use okb_server::VectorStores;

use axum::body::{Body, to_bytes};
use axum::http::{Request, StatusCode};
use axum::routing::post;
use axum::{Json, Router};
use okb_app_db::AppDb;
use okb_core::config::AppConfig;
use okb_server::{AppState, router};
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
    state: AppState,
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
    let state = AppState::new(config, db.clone(), &env).expect("state");
    Harness {
        _container: container,
        app: router(state.clone()),
        state,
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

    async fn vector_column(&self, table: &str) -> Option<String> {
        sqlx::query_scalar(
            "SELECT format_type(atttypid, atttypmod) FROM pg_attribute
             WHERE attrelid = to_regclass($1) AND attname = 'embedding'",
        )
        .bind(table)
        .fetch_optional(&self.vectors)
        .await
        .expect("query")
    }

    async fn vector_tables(&self) -> i64 {
        sqlx::query_scalar("SELECT count(*) FROM pg_tables WHERE tablename LIKE 'kb\\_%'")
            .fetch_one(&self.vectors)
            .await
            .expect("count")
    }
}

fn request(name: &str, model: &str) -> Value {
    json!({
        "name": name,
        "knowledgeBaseConfiguration": {
            "vectorKnowledgeBaseConfiguration": { "embeddingModelId": model }
        },
        "storageConfiguration": { "vectorStoreId": "main" },
    })
}

#[tokio::test]
async fn creates_lists_and_gets_a_knowledge_base() {
    let h = harness(true).await;
    let (status, list) = h.get("/v1/knowledge-bases").await;
    assert_eq!((status, list), (StatusCode::OK, json!({ "items": [] })));

    let mut body = request("docs", "small");
    body["description"] = json!("Product docs");
    body["defaultSearchType"] = json!("HYBRID");
    let (status, kb) = h.create(body).await;
    assert_eq!(status, StatusCode::CREATED, "{kb}");

    let id = kb["knowledgeBaseId"].as_str().expect("id").to_owned();
    let table = format!("kb_{}", id.replace('-', ""));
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
            "indexName": table,
            "fieldMapping": { "vectorField": "embedding", "textField": "text", "metadataField": "metadata" },
        })
    );
    // The provider-side model name is stored but never returned.
    assert!(!kb.to_string().contains("vec-8"), "{kb}");

    // The KB's own table exists in the vector database, sized to the model.
    assert_eq!(h.vector_column(&table).await.as_deref(), Some("vector(8)"));

    let (status, got) = h.get(&format!("/v1/knowledge-bases/{id}")).await;
    assert_eq!((status, &got), (StatusCode::OK, &kb));

    let (_, second) = h.create(request("notes", "small")).await;
    let (status, list) = h.get("/v1/knowledge-bases").await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(list["items"], json!([second, kb]), "newest first");

    // The snapshot of the model is stored, and the database refuses changes.
    let stored =
        h.db.get_knowledge_base(okb_core::ids::KnowledgeBaseId(id.parse().expect("uuid")))
            .await
            .expect("get")
            .expect("exists");
    assert_eq!(stored.embedding.model, "vec-8");
    let err = sqlx::query("UPDATE knowledge_bases SET embedding_dimensions = 16")
        .execute(h.db.pool())
        .await
        .unwrap_err();
    assert!(err.to_string().contains("cannot change"), "{err}");
}

#[tokio::test]
async fn rejects_invalid_requests_without_leaving_anything_behind() {
    let h = harness(true).await;

    // The model returns 8 dimensions but the catalog declares 16.
    let (status, body) = h.create(request("liar", "misdeclared")).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
    let message = body["message"].as_str().expect("message");
    assert!(
        message.contains("8 dimensions") && message.contains("16"),
        "{message}"
    );

    for (body, expected) in [
        (request("x", "nope"), "unknown embedding model"),
        (
            {
                let mut b = request("x", "small");
                b["storageConfiguration"]["vectorStoreId"] = json!("nope");
                b
            },
            "unknown vector store",
        ),
        (request("bad name", "small"), "name"),
        (request("x", "cohere"), "cannot call yet"),
        (
            {
                let mut b = request("x", "small");
                b["description"] = json!("d".repeat(201));
                b
            },
            "description",
        ),
    ] {
        let (status, res) = h.create(body.clone()).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{body} -> {res}");
        assert!(
            res["message"].as_str().expect("message").contains(expected),
            "{res}"
        );
    }

    // Unknown fields are rejected, so a typo never silently picks a default.
    let mut body = request("x", "small");
    body["storageConfiguration"]["indexName"] = json!("mine");
    let (status, res) = h.create(body).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{res}");
    assert!(
        res["message"]
            .as_str()
            .expect("JSON message")
            .contains("indexName"),
        "{res}"
    );

    let (status, list) = h.get("/v1/knowledge-bases").await;
    assert_eq!((status, list), (StatusCode::OK, json!({ "items": [] })));
    assert_eq!(h.vector_tables().await, 0);
}

#[tokio::test]
async fn reports_conflicts_provider_failures_and_missing_knowledge_bases() {
    let h = harness(true).await;

    let (status, _) = h.create(request("docs", "small")).await;
    assert_eq!(status, StatusCode::CREATED);
    let (status, body) = h.create(request("docs", "small")).await;
    assert_eq!(status, StatusCode::CONFLICT, "{body}");
    assert_eq!(h.vector_tables().await, 1, "the duplicate created no table");

    let (status, body) = h.create(request("other", "overloaded")).await;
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

/// A store whose `ensure_index` fails after the table may have been made,
/// as when a commit goes through but its reply is lost.
struct FailingStore {
    capabilities: VectorStoreCapabilities,
    drop_fails: bool,
    dropped: Mutex<Vec<String>>,
}

#[async_trait]
impl VectorStore for FailingStore {
    fn capabilities(&self) -> &VectorStoreCapabilities {
        &self.capabilities
    }
    async fn ensure_index(&self, _: &IndexSpec) -> okb_core::Result<()> {
        Err(okb_core::Error::Storage {
            message: "connection reset".into(),
            retryable: true,
        })
    }
    async fn drop_index(&self, index: &IndexRef) -> okb_core::Result<()> {
        self.dropped
            .lock()
            .expect("lock")
            .push(index.index_name.clone());
        if self.drop_fails {
            Err(okb_core::Error::Storage {
                message: "still down".into(),
                retryable: true,
            })
        } else {
            Ok(())
        }
    }
    async fn upsert(&self, _: &IndexRef, _: &[ChunkRecord]) -> okb_core::Result<()> {
        unreachable!()
    }
    async fn delete(&self, _: &IndexRef, _: &DeleteSelector) -> okb_core::Result<u64> {
        unreachable!()
    }
    async fn query(&self, _: &IndexRef, _: &VectorQuery) -> okb_core::Result<Vec<ScoredChunk>> {
        unreachable!()
    }
    async fn document_versions(
        &self,
        _: &IndexRef,
        _: DataSourceId,
    ) -> okb_core::Result<Vec<StoredDocumentVersion>> {
        unreachable!()
    }
}

#[tokio::test]
async fn a_failed_table_creation_is_undone() {
    let h = harness(true).await;
    for drop_fails in [false, true] {
        let store = Arc::new(FailingStore {
            capabilities: okb_vector_pgvector::capabilities(),
            drop_fails,
            dropped: Mutex::new(Vec::new()),
        });
        let mut state = h.state.clone();
        let stores: VectorStores = [("main".to_owned(), store.clone() as Arc<dyn VectorStore>)]
            .into_iter()
            .collect();
        state.vector_stores = Arc::new(stores);
        let app = router(state);

        let res = app
            .oneshot(
                Request::post("/v1/knowledge-bases")
                    .header("content-type", "application/json")
                    .body(Body::from(request("docs", "small").to_string()))
                    .expect("request"),
            )
            .await
            .expect("response");
        assert_eq!(res.status(), StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(
            store.dropped.lock().expect("lock").len(),
            1,
            "the table is dropped"
        );

        let kbs = h.db.list_knowledge_bases().await.expect("list");
        if drop_fails {
            // The table may still exist, so the record stays to track it.
            assert_eq!(kbs.len(), 1);
            assert_eq!(kbs[0].status, KnowledgeBaseStatus::Failed);
        } else {
            assert!(kbs.is_empty(), "{kbs:?}");
        }
    }
}
