use std::sync::{Arc, Mutex};
use std::time::Duration;

use axum::extract::State;
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::post;
use axum::{Json, Router};
use okb_core::Error;
use okb_core::embedding::{EmbeddingProvider, InputType};
use okb_providers::openai_compatible::{ApiKey, OpenAiCompatibleEmbedder, OpenAiCompatibleOptions};
use serde_json::{Value, json};

/// What the stub received.
#[derive(Default)]
struct Seen {
    inputs: Vec<Vec<String>>,
    auth: Vec<Option<String>>,
}

#[derive(Clone)]
struct Stub {
    seen: Arc<Mutex<Seen>>,
    /// Status and headers to answer with instead of embeddings.
    fail: Option<(StatusCode, Vec<(&'static str, &'static str)>)>,
}

/// Answers each input with `[input length, position in batch]`, listed in
/// reverse order to check the adapter sorts by `index`.
async fn embeddings(
    State(stub): State<Stub>,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> Response {
    let input: Vec<String> = serde_json::from_value(body["input"].clone()).expect("input array");
    {
        let mut seen = stub.seen.lock().expect("lock");
        seen.inputs.push(input.clone());
        seen.auth.push(
            headers
                .get("authorization")
                .map(|v| v.to_str().expect("ascii").to_owned()),
        );
    }
    if let Some((status, extra)) = stub.fail {
        let mut res = (
            status,
            "{\"error\":{\"message\":\"stub failure, key sk-ab***wxyz\"}}",
        )
            .into_response();
        for (k, v) in extra {
            res.headers_mut().insert(k, v.parse().expect("header"));
        }
        return res;
    }
    let data: Vec<Value> = input
        .iter()
        .enumerate()
        .rev()
        .map(|(i, t)| json!({ "object": "embedding", "index": i, "embedding": [t.len() as f32, i as f32] }))
        .collect();
    Json(json!({ "object": "list", "data": data, "model": body["model"] })).into_response()
}

async fn start(
    fail: Option<(StatusCode, Vec<(&'static str, &'static str)>)>,
) -> (String, Arc<Mutex<Seen>>) {
    let seen = Arc::new(Mutex::new(Seen::default()));
    let app = Router::new()
        .route("/v1/embeddings", post(embeddings))
        .with_state(Stub {
            seen: seen.clone(),
            fail,
        });
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind");
    let addr = listener.local_addr().expect("addr");
    tokio::spawn(async move { axum::serve(listener, app).await.expect("serve") });
    (format!("http://{addr}/v1"), seen)
}

fn embedder(base_url: String, api_key: ApiKey, batch_size: usize) -> OpenAiCompatibleEmbedder {
    OpenAiCompatibleEmbedder::new(OpenAiCompatibleOptions {
        base_url,
        api_key,
        model: "stub-model".into(),
        query_prefix: Some("q: ".into()),
        document_prefix: Some("doc: ".into()),
        batch_size,
    })
    .expect("embedder")
}

fn texts(n: usize) -> Vec<String> {
    (0..n).map(|i| "x".repeat(i + 1)).collect()
}

#[tokio::test]
async fn splits_into_batches_and_keeps_input_order() {
    let (url, seen) = start(None).await;
    let vectors = embedder(url, ApiKey::None, 2)
        .embed(InputType::Document, &texts(5))
        .await
        .expect("embed");

    // "doc: " is 5 characters, then 1..=5 x's; position restarts per batch.
    assert_eq!(
        vectors,
        vec![
            vec![6.0, 0.0],
            vec![7.0, 1.0],
            vec![8.0, 0.0],
            vec![9.0, 1.0],
            vec![10.0, 0.0],
        ]
    );
    let seen = seen.lock().expect("lock");
    let sizes: Vec<usize> = seen.inputs.iter().map(Vec::len).collect();
    assert_eq!(sizes, [2, 2, 1]);
}

#[tokio::test]
async fn applies_the_prefix_for_the_input_type() {
    let (url, seen) = start(None).await;
    let e = embedder(url, ApiKey::None, 8);
    e.embed(InputType::Query, &["hello".into()])
        .await
        .expect("query");
    e.embed(InputType::Document, &["hello".into()])
        .await
        .expect("document");
    let seen = seen.lock().expect("lock");
    assert_eq!(seen.inputs, [vec!["q: hello"], vec!["doc: hello"]]);
}

#[tokio::test]
async fn sends_the_api_key_as_a_bearer_token() {
    let (url, seen) = start(None).await;
    embedder(url, ApiKey::Value("sk-test".into()), 8)
        .embed(InputType::Query, &["a".into()])
        .await
        .expect("embed");
    assert_eq!(
        seen.lock().expect("lock").auth,
        [Some("Bearer sk-test".to_owned())]
    );
}

#[tokio::test]
async fn missing_api_key_fails_without_calling_the_provider() {
    let (url, seen) = start(None).await;
    let err = embedder(
        url,
        ApiKey::Missing {
            env: "SOME_KEY".into(),
        },
        8,
    )
    .embed(InputType::Query, &["a".into()])
    .await
    .unwrap_err();
    assert!(
        matches!(err, Error::Config(ref m) if m.contains("SOME_KEY")),
        "{err}"
    );
    assert!(seen.lock().expect("lock").inputs.is_empty());
}

#[tokio::test]
async fn empty_input_needs_no_request() {
    let (url, seen) = start(None).await;
    let vectors = embedder(url, ApiKey::None, 8)
        .embed(InputType::Document, &[])
        .await
        .expect("embed");
    assert!(vectors.is_empty());
    assert!(seen.lock().expect("lock").inputs.is_empty());
}

#[tokio::test]
async fn too_many_requests_is_retryable_and_honours_retry_after() {
    let (url, _) = start(Some((
        StatusCode::TOO_MANY_REQUESTS,
        vec![("retry-after", "7")],
    )))
    .await;
    let err = embedder(url, ApiKey::None, 8)
        .embed(InputType::Query, &["a".into()])
        .await
        .unwrap_err();
    assert!(err.is_retryable(), "{err}");
    assert_eq!(err.retry_after(), Some(Duration::from_secs(7)));
    assert!(err.to_string().contains("stub failure"), "{err}");
}

#[tokio::test]
async fn server_errors_are_retryable() {
    for status in [
        StatusCode::INTERNAL_SERVER_ERROR,
        StatusCode::SERVICE_UNAVAILABLE,
    ] {
        let (url, _) = start(Some((status, vec![]))).await;
        let err = embedder(url, ApiKey::None, 8)
            .embed(InputType::Query, &["a".into()])
            .await
            .unwrap_err();
        assert!(err.is_retryable(), "{status}: {err}");
        assert_eq!(err.retry_after(), None);
    }
}

#[tokio::test]
async fn client_errors_are_permanent() {
    for status in [
        StatusCode::BAD_REQUEST,
        StatusCode::UNAUTHORIZED,
        StatusCode::NOT_FOUND,
    ] {
        let (url, _) = start(Some((status, vec![("retry-after", "3")]))).await;
        let err = embedder(url, ApiKey::None, 8)
            .embed(InputType::Query, &["a".into()])
            .await
            .unwrap_err();
        assert!(!err.is_retryable(), "{status}: {err}");
        assert_eq!(err.retry_after(), None);
    }
}

#[tokio::test]
async fn credential_errors_never_echo_the_provider_body() {
    for status in [StatusCode::UNAUTHORIZED, StatusCode::FORBIDDEN] {
        let (url, _) = start(Some((status, vec![]))).await;
        let err = embedder(url, ApiKey::Value("sk-test".into()), 8)
            .embed(InputType::Query, &["a".into()])
            .await
            .unwrap_err();
        let message = err.to_string();
        assert!(!message.contains("sk-"), "{status}: {message}");
        assert!(message.contains("API key"), "{status}: {message}");
    }
    // Other client errors keep the body: it says what to fix.
    let (url, _) = start(Some((StatusCode::BAD_REQUEST, vec![]))).await;
    let err = embedder(url, ApiKey::None, 8)
        .embed(InputType::Query, &["a".into()])
        .await
        .unwrap_err();
    assert!(err.to_string().contains("stub failure"), "{err}");
}

#[tokio::test]
async fn a_body_that_is_not_the_expected_json_is_permanent() {
    let app = Router::new().route("/v1/embeddings", post(|| async { "not json" }));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind");
    let addr = listener.local_addr().expect("addr");
    tokio::spawn(async move { axum::serve(listener, app).await.expect("serve") });
    let err = embedder(format!("http://{addr}/v1"), ApiKey::None, 8)
        .embed(InputType::Query, &["a".into()])
        .await
        .unwrap_err();
    assert!(!err.is_retryable(), "{err}");
}

#[tokio::test]
async fn unreachable_provider_is_retryable() {
    // Port 1 is privileged and unused. A freed ephemeral port could be
    // picked up by another test's stub server running in parallel.
    let err = embedder("http://127.0.0.1:1/v1".into(), ApiKey::None, 8)
        .embed(InputType::Query, &["a".into()])
        .await
        .unwrap_err();
    assert!(err.is_retryable(), "{err}");
}

#[tokio::test]
async fn a_body_cut_off_mid_way_is_retryable() {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind");
    let addr = listener.local_addr().expect("addr");
    tokio::spawn(async move {
        let (mut socket, _) = listener.accept().await.expect("accept");
        let mut request = [0_u8; 4096];
        let _ = socket.read(&mut request).await;
        // Promise 1000 bytes, send a few, hang up.
        let head =
            "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: 1000\r\n\r\n";
        socket
            .write_all(format!("{head}{{\"data\":[").as_bytes())
            .await
            .expect("write");
    });
    let err = embedder(format!("http://{addr}/v1"), ApiKey::None, 8)
        .embed(InputType::Query, &["a".into()])
        .await
        .unwrap_err();
    assert!(err.is_retryable(), "{err}");
}
