//! Embeddings over the OpenAI `/embeddings` API, spoken by OpenAI, Ollama,
//! vLLM, LM Studio, TEI and others.
//!
//! The API has no notion of query vs document, so models that need one
//! (nomic, e5, bge, ...) get it through the catalog's `query_prefix` /
//! `document_prefix`, prepended to every text.

use std::time::Duration;

use async_trait::async_trait;
use okb_core::embedding::{EmbeddingProvider, InputType};
use okb_core::{Error, Result};
use reqwest::StatusCode;
use reqwest::header::{HeaderMap, RETRY_AFTER};
use serde::{Deserialize, Serialize};

/// Texts per request when the caller does not say. Well under OpenAI's limit
/// of 2048 inputs, and small enough for local servers.
pub const DEFAULT_BATCH_SIZE: usize = 64;

const REQUEST_TIMEOUT: Duration = Duration::from_secs(120);

/// Longest provider error body kept in an error message.
const MAX_ERROR_BODY: usize = 500;

#[derive(Debug, Clone)]
pub struct OpenAiCompatibleOptions {
    /// For example `https://api.openai.com/v1`.
    pub base_url: String,
    pub api_key: ApiKey,
    /// Provider-side model name, sent as `model`.
    pub model: String,
    pub query_prefix: Option<String>,
    pub document_prefix: Option<String>,
    pub batch_size: usize,
}

/// The API key, read from the environment when the server starts.
#[derive(Clone)]
pub enum ApiKey {
    /// The provider needs no key (a local Ollama, for example).
    None,
    Value(String),
    /// The config names an environment variable that is not set. Calls fail
    /// with a configuration error instead of the server refusing to start, so
    /// an instance can run with only some providers set up.
    Missing {
        env: String,
    },
}

impl std::fmt::Debug for ApiKey {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::None => f.write_str("None"),
            Self::Value(_) => f.write_str("Value(<redacted>)"),
            Self::Missing { env } => write!(f, "Missing {{ env: {env:?} }}"),
        }
    }
}

pub struct OpenAiCompatibleEmbedder {
    http: reqwest::Client,
    endpoint: String,
    options: OpenAiCompatibleOptions,
}

impl OpenAiCompatibleEmbedder {
    pub fn new(options: OpenAiCompatibleOptions) -> Result<Self> {
        if options.batch_size == 0 {
            return Err(Error::Config("batch size must be > 0".into()));
        }
        let http = reqwest::Client::builder()
            .timeout(REQUEST_TIMEOUT)
            .build()
            .map_err(|e| Error::Internal(format!("cannot build HTTP client: {e}")))?;
        let endpoint = format!("{}/embeddings", options.base_url.trim_end_matches('/'));
        Ok(Self {
            http,
            endpoint,
            options,
        })
    }

    async fn embed_batch(&self, input: Vec<String>) -> Result<Vec<Vec<f32>>> {
        let mut request = self.http.post(&self.endpoint).json(&EmbeddingsRequest {
            model: &self.options.model,
            input: &input,
            encoding_format: "float",
        });
        match &self.options.api_key {
            ApiKey::None => {}
            ApiKey::Value(key) => request = request.bearer_auth(key),
            ApiKey::Missing { env } => {
                return Err(Error::Config(format!(
                    "the API key for model {:?} is missing: environment variable {env} is not set",
                    self.options.model
                )));
            }
        }

        let response = request.send().await.map_err(|e| Error::Provider {
            message: format!("embedding request failed: {e}"),
            // Connection problems and timeouts are usually transient.
            retryable: e.is_connect() || e.is_timeout(),
            retry_after: None,
        })?;

        let status = response.status();
        if !status.is_success() {
            let retry_after = retry_after(response.headers());
            let body = response.text().await.unwrap_or_default();
            return Err(status_error(status, &body, retry_after));
        }

        // Read, then parse: reqwest's `json()` reports a body cut off mid-way
        // as a decode error, but that one is worth retrying and bad JSON is not.
        let bytes = response.bytes().await.map_err(|e| Error::Provider {
            message: format!("cannot read the embedding response: {e}"),
            retryable: true,
            retry_after: None,
        })?;
        let body: EmbeddingsResponse =
            serde_json::from_slice(&bytes).map_err(|e| Error::Provider {
                message: format!("unexpected embedding response: {e}"),
                retryable: false,
                retry_after: None,
            })?;
        order_vectors(body.data, input.len())
    }

    fn prefix(&self, input_type: InputType) -> Option<&str> {
        match input_type {
            InputType::Query => self.options.query_prefix.as_deref(),
            InputType::Document => self.options.document_prefix.as_deref(),
        }
    }
}

#[async_trait]
impl EmbeddingProvider for OpenAiCompatibleEmbedder {
    async fn embed(&self, input_type: InputType, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        let prefix = self.prefix(input_type).unwrap_or("");
        let mut vectors = Vec::with_capacity(texts.len());
        for batch in texts.chunks(self.options.batch_size) {
            let input = batch.iter().map(|t| format!("{prefix}{t}")).collect();
            vectors.extend(self.embed_batch(input).await?);
        }
        Ok(vectors)
    }
}

#[derive(Serialize)]
struct EmbeddingsRequest<'a> {
    model: &'a str,
    input: &'a [String],
    encoding_format: &'static str,
}

#[derive(Deserialize)]
struct EmbeddingsResponse {
    data: Vec<EmbeddingItem>,
}

#[derive(Deserialize)]
struct EmbeddingItem {
    index: usize,
    embedding: Vec<f32>,
}

/// The API returns an `index` per item; do not rely on response order.
fn order_vectors(items: Vec<EmbeddingItem>, expected: usize) -> Result<Vec<Vec<f32>>> {
    let bad = |message: String| Error::Provider {
        message,
        retryable: false,
        retry_after: None,
    };
    if items.len() != expected {
        return Err(bad(format!(
            "the provider returned {} embeddings for {expected} inputs",
            items.len()
        )));
    }
    let mut slots: Vec<Option<Vec<f32>>> = vec![None; expected];
    for item in items {
        let slot = slots
            .get_mut(item.index)
            .ok_or_else(|| bad(format!("embedding index {} out of range", item.index)))?;
        if slot.replace(item.embedding).is_some() {
            return Err(bad(format!("embedding index {} repeated", item.index)));
        }
    }
    slots
        .into_iter()
        .map(|v| v.ok_or_else(|| bad("an embedding is missing".into())))
        .collect()
}

/// 429 and 5xx are worth retrying; other errors (bad key, unknown model,
/// input too long) are not.
///
/// The body is kept in the message to say what to fix, except for 401/403:
/// providers echo part of the key there (OpenAI: "Incorrect API key
/// provided: sk-ab***wxyz"), and the message reaches API clients. It is
/// logged instead.
fn status_error(status: StatusCode, body: &str, retry_after: Option<Duration>) -> Error {
    let retryable = status == StatusCode::TOO_MANY_REQUESTS || status.is_server_error();
    let message = if status == StatusCode::UNAUTHORIZED || status == StatusCode::FORBIDDEN {
        tracing::warn!(%status, body, "the embedding provider rejected the credentials");
        format!(
            "embedding request returned {status}: the provider rejected the API key; \
             ask the admin to check it"
        )
    } else {
        let mut detail: String = body.chars().take(MAX_ERROR_BODY).collect();
        if detail.len() < body.len() {
            detail.push('…');
        }
        format!("embedding request returned {status}: {}", detail.trim())
    };
    Error::Provider {
        message,
        retryable,
        retry_after: if retryable { retry_after } else { None },
    }
}

/// `Retry-After` in seconds. The HTTP-date form is rare for these APIs and is
/// ignored, leaving the delay to the caller's backoff.
fn retry_after(headers: &HeaderMap) -> Option<Duration> {
    let value = headers.get(RETRY_AFTER)?.to_str().ok()?.trim();
    let seconds: f64 = value.parse().ok()?;
    (seconds.is_finite() && seconds >= 0.0).then(|| Duration::from_secs_f64(seconds))
}
