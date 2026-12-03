use std::time::Duration;

pub type Result<T, E = Error> = std::result::Result<T, E>;

/// Errors shared across okb crates.
///
/// The split between retryable and permanent failures matters to ingestion:
/// a retryable error is retried with backoff, a permanent one marks the
/// document `FAILED` without retrying.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("invalid input: {0}")]
    InvalidInput(String),

    #[error("not found: {0}")]
    NotFound(String),

    #[error("conflict: {0}")]
    Conflict(String),

    #[error("unsupported: {0}")]
    Unsupported(String),

    #[error("configuration error: {0}")]
    Config(String),

    /// A remote provider (embedding, rerank) failed.
    #[error("provider error: {message}")]
    Provider {
        message: String,
        retryable: bool,
        retry_after: Option<Duration>,
    },

    /// The vector store or the app database failed.
    #[error("storage error: {message}")]
    Storage { message: String, retryable: bool },

    /// A document could not be parsed. Never retried.
    #[error("parse error: {0}")]
    Parse(String),

    #[error("internal error: {0}")]
    Internal(String),
}

impl Error {
    /// Whether retrying the same operation may succeed.
    pub fn is_retryable(&self) -> bool {
        match self {
            Error::Provider { retryable, .. } | Error::Storage { retryable, .. } => *retryable,
            _ => false,
        }
    }

    /// The delay a provider asked for (for example from `Retry-After`).
    pub fn retry_after(&self) -> Option<Duration> {
        match self {
            Error::Provider { retry_after, .. } => *retry_after,
            _ => None,
        }
    }
}
