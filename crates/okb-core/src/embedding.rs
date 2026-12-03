use async_trait::async_trait;
use serde::{Deserialize, Serialize};

use crate::Result;

/// Whether the text being embedded is a search query or a document.
///
/// Asymmetric models (Cohere, Voyage, nomic, e5, bge, ...) embed the two
/// differently; symmetric ones ignore it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum InputType {
    Query,
    Document,
}

#[derive(Debug, Clone)]
pub struct EmbedRequest<'a> {
    /// Provider-side model name (e.g. `text-embedding-3-small`).
    pub model: &'a str,
    pub input_type: InputType,
    pub texts: &'a [String],
    /// Expected vector length; providers that support it request this size.
    pub dimensions: u32,
}

/// A connection to an embedding API. One instance per `[providers.*]` entry.
#[async_trait]
pub trait EmbeddingProvider: Send + Sync {
    /// Returns one vector per input text, in order.
    async fn embed(&self, request: EmbedRequest<'_>) -> Result<Vec<Vec<f32>>>;

    /// Largest number of texts accepted in one call.
    fn max_batch_size(&self) -> usize;
}
