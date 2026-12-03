//! Chunking: a [`ParsedDocument`] to text chunks.
//!
//! Chunkers must be deterministic: chunk ids are derived from the chunk's
//! position, so re-running ingestion must produce the same chunks.

use serde::{Deserialize, Serialize};

use crate::Result;
use crate::parse::ParsedDocument;

/// Per data source. Mirrors Bedrock's `chunkingConfiguration`.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(tag = "chunkingStrategy", rename_all = "SCREAMING_SNAKE_CASE")]
pub enum ChunkingConfiguration {
    FixedSize {
        #[serde(rename = "fixedSizeChunkingConfiguration")]
        config: FixedSizeChunking,
    },
    /// Each document is one chunk.
    None,
    // Later: Hierarchical, Semantic.
}

impl Default for ChunkingConfiguration {
    fn default() -> Self {
        ChunkingConfiguration::FixedSize {
            config: FixedSizeChunking::default(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct FixedSizeChunking {
    pub max_tokens: u32,
    pub overlap_percentage: u8,
}

impl Default for FixedSizeChunking {
    fn default() -> Self {
        Self {
            max_tokens: 300,
            overlap_percentage: 20,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TextChunk {
    /// Position in the document, starting at 0. Part of the chunk id.
    pub index: u32,
    pub text: String,
    /// Pages the chunk spans, when known.
    pub page_start: Option<u32>,
    pub page_end: Option<u32>,
}

pub trait Chunker: Send + Sync {
    /// Short stable name, part of the config hash.
    fn name(&self) -> &'static str;

    /// Bumped whenever output for the same input changes.
    fn version(&self) -> u32;

    fn chunk(&self, document: &ParsedDocument) -> Result<Vec<TextChunk>>;
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn chunking_config_matches_bedrock_json() {
        let value = json!({
            "chunkingStrategy": "FIXED_SIZE",
            "fixedSizeChunkingConfiguration": { "maxTokens": 300, "overlapPercentage": 20 }
        });
        let parsed: ChunkingConfiguration = serde_json::from_value(value.clone()).expect("parse");
        assert_eq!(parsed, ChunkingConfiguration::default());
        assert_eq!(serde_json::to_value(&parsed).expect("serialize"), value);

        let none: ChunkingConfiguration =
            serde_json::from_value(json!({ "chunkingStrategy": "NONE" })).expect("parse");
        assert_eq!(none, ChunkingConfiguration::None);
    }
}
