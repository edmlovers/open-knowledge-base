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

/// One embedding model from the config catalog, ready to call.
///
/// There is one instance per `[[embedding_models]]` entry: the model name,
/// query/document prefixes and provider connection are fixed when it is
/// built, so callers only say what to embed.
#[async_trait]
pub trait EmbeddingProvider: Send + Sync {
    /// Returns one vector per input text, in order.
    ///
    /// Inputs larger than one provider call are split into batches.
    async fn embed(&self, input_type: InputType, texts: &[String]) -> Result<Vec<Vec<f32>>>;
}
