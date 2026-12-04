use axum::Router;
use axum::body::{Body, to_bytes};
use axum::http::{Request, StatusCode};
use okb_control_plane::AppDb;
use okb_core::config::AppConfig;
use okb_server::router;
use serde_json::{Value, json};
use tower::ServiceExt;

const EXAMPLE: &str = include_str!("../../../okb.example.toml");

/// The catalog needs no database; nothing here ever connects.
fn app(config: AppConfig) -> Router {
    const UNUSED: &str = "postgres://unused@127.0.0.1:1/unused";
    let db = AppDb::connect_lazy(UNUSED).expect("lazy pool");
    let env = |_: &str| Some(UNUSED.to_owned());
    router(okb_server::bootstrap::control_plane(&config, &db, &env).expect("control plane"))
}

/// Strings from the example config that must never leave the server.
const SECRETS_AND_INTERNALS: [&str; 9] = [
    "OPENAI_API_KEY",
    "COHERE_API_KEY",
    "VECTOR_DATABASE_URL",
    "APP_DATABASE_URL",
    "_env",
    "http",
    "localhost",
    "\"provider\"",
    "search_query",
];

async fn get(path: &str) -> Value {
    let config = AppConfig::from_toml_str(EXAMPLE).expect("example config must parse");
    let app = app(config);
    let res = app
        .oneshot(Request::get(path).body(Body::empty()).expect("request"))
        .await
        .expect("response");
    assert_eq!(res.status(), StatusCode::OK, "GET {path}");
    let body = to_bytes(res.into_body(), usize::MAX).await.expect("body");
    let text = String::from_utf8(body.to_vec()).expect("utf-8 body");
    for s in SECRETS_AND_INTERNALS {
        assert!(!text.contains(s), "GET {path} leaks {s:?}: {text}");
    }
    serde_json::from_str(&text).expect("JSON body")
}

#[tokio::test]
async fn lists_embedding_models() {
    assert_eq!(
        get("/v1/embedding-models").await,
        json!({ "items": [
            { "id": "openai-small", "displayName": "OpenAI text-embedding-3-small", "dimensions": 1536 },
            { "id": "local-nomic", "displayName": "nomic-embed-text (Ollama)", "dimensions": 768 },
            { "id": "cohere-embed-v4", "displayName": "Cohere embed v4", "dimensions": 1024 },
        ]})
    );
}

#[tokio::test]
async fn lists_rerank_models() {
    assert_eq!(
        get("/v1/rerank-models").await,
        json!({ "items": [
            { "id": "cohere-rerank", "displayName": "Cohere rerank 3.5" },
        ]})
    );
}

#[tokio::test]
async fn lists_vector_stores() {
    assert_eq!(
        get("/v1/vector-stores").await,
        json!({ "items": [
            {
                "id": "main",
                "displayName": "Main pgvector",
                "kind": "pgvector",
                "capabilities": { "hybridSearch": true },
            },
        ]})
    );
}

#[tokio::test]
async fn display_name_falls_back_to_id() {
    let config = AppConfig::from_toml_str(
        r#"
        version = 1
        [app_db]
        url_env = "APP_DATABASE_URL"
        [providers.p]
        kind = "openai_compatible"
        base_url = "http://localhost:1/v1"
        [[embedding_models]]
        id = "plain"
        provider = "p"
        model = "m"
        dimensions = 8
        "#,
    )
    .expect("config");
    let app = app(config);
    let res = app
        .oneshot(
            Request::get("/v1/embedding-models")
                .body(Body::empty())
                .expect("request"),
        )
        .await
        .expect("response");
    let body = to_bytes(res.into_body(), usize::MAX).await.expect("body");
    let value: Value = serde_json::from_slice(&body).expect("JSON body");
    assert_eq!(
        value,
        json!({ "items": [{ "id": "plain", "displayName": "plain", "dimensions": 8 }] })
    );
}

#[tokio::test]
async fn serves_openapi_document() {
    let doc = get("/v1/openapi.json").await;
    let paths = doc["paths"].as_object().expect("paths");
    for p in [
        "/v1/embedding-models",
        "/v1/rerank-models",
        "/v1/vector-stores",
        "/v1/knowledge-bases",
        "/v1/knowledge-bases/{knowledgeBaseId}",
    ] {
        assert!(paths.contains_key(p), "missing {p}");
    }
}

/// The UI generates its API client from `ui/openapi.json`. This keeps the
/// committed file equal to what the Rust code produces.
#[test]
fn committed_openapi_document_is_current() {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../ui/openapi.json");
    let generated = okb_server::openapi()
        .to_pretty_json()
        .expect("serialize OpenAPI")
        + "\n";
    if std::env::var_os("OKB_UPDATE_OPENAPI").is_some() {
        std::fs::write(path, &generated).expect("write ui/openapi.json");
        return;
    }
    let committed = std::fs::read_to_string(path).unwrap_or_default();
    assert!(
        committed == generated,
        "ui/openapi.json is out of date; run `OKB_UPDATE_OPENAPI=1 cargo test -p okb-server --test catalog`"
    );
}
