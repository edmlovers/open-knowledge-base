use async_trait::async_trait;

use crate::Result;

#[derive(Debug, Clone)]
pub struct RerankRequest<'a> {
    pub model: &'a str,
    pub query: &'a str,
    pub documents: &'a [String],
    pub top_n: usize,
}

#[derive(Debug, Clone, PartialEq)]
pub struct RerankResult {
    /// Index into `RerankRequest::documents`.
    pub index: usize,
    pub relevance_score: f32,
}

/// A connection to a rerank API (Cohere-style `/rerank`).
#[async_trait]
pub trait RerankProvider: Send + Sync {
    /// Returns at most `top_n` results, best first.
    async fn rerank(&self, request: RerankRequest<'_>) -> Result<Vec<RerankResult>>;
}
