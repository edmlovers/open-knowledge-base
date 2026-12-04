//! The process wiring: every adapter the example config declares is built
//! and mounted. Nothing connects.

use axum::body::{Body, to_bytes};
use axum::http::{Request, StatusCode};
use okb_control_plane::AppDb;
use okb_core::config::AppConfig;
use tower::ServiceExt;

const EXAMPLE: &str = include_str!("../../../okb.example.toml");
const UNUSED: &str = "postgres://unused@127.0.0.1:1/unused";

async fn get(path: &str) -> (StatusCode, String) {
    let config = AppConfig::from_toml_str(EXAMPLE).expect("example config");
    let db = AppDb::connect_lazy(UNUSED).expect("lazy pool");
    let env = |_: &str| Some(UNUSED.to_owned());
    let control_plane =
        okb_server::bootstrap::control_plane(&config, &db, &env).expect("control plane");
    let res = okb_server::router(control_plane)
        .oneshot(Request::get(path).body(Body::empty()).expect("request"))
        .await
        .expect("response");
    let status = res.status();
    let body = to_bytes(res.into_body(), usize::MAX).await.expect("body");
    (status, String::from_utf8_lossy(&body).into_owned())
}

#[tokio::test]
async fn serves_health_and_the_control_plane() {
    assert_eq!(get("/healthz").await, (StatusCode::OK, "ok".to_owned()));
    let (status, body) = get("/v1/vector-stores").await;
    assert_eq!(status, StatusCode::OK);
    assert!(body.contains("\"kind\":\"pgvector\""), "{body}");
}

#[tokio::test]
async fn a_missing_vector_store_url_is_a_config_error() {
    let config = AppConfig::from_toml_str(EXAMPLE).expect("example config");
    let db = AppDb::connect_lazy(UNUSED).expect("lazy pool");
    let err = okb_server::bootstrap::control_plane(&config, &db, &|_| None)
        .err()
        .expect("missing URL");
    assert!(err.to_string().contains("VECTOR_DATABASE_URL"), "{err}");
}
