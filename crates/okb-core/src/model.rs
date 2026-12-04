//! Control-plane entities stored in the app database.
//!
//! Chunks are deliberately absent: they live only in the vector store, which
//! is a separate database from the app database.

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};

use crate::chunk::ChunkingConfiguration;
use crate::ids::{DataSourceId, DocumentId, IngestionJobId, KnowledgeBaseId};
use crate::parse::ParsingConfiguration;
use crate::vector::SearchType;
use crate::{Error, Result};

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct KnowledgeBase {
    pub id: KnowledgeBaseId,
    pub name: String,
    pub description: Option<String>,
    /// Immutable after creation.
    pub embedding: EmbeddingSnapshot,
    /// Immutable after creation.
    pub storage: StorageConfiguration,
    pub default_search_type: SearchType,
    pub status: KnowledgeBaseStatus,
    pub created_at: DateTime<Utc>,
    pub updated_at: DateTime<Utc>,
}

/// Longest knowledge base name, as in Bedrock's `CreateKnowledgeBase`.
pub const NAME_MAX_LEN: usize = 100;
/// Longest knowledge base description, as in Bedrock's `CreateKnowledgeBase`.
pub const DESCRIPTION_MAX_LEN: usize = 200;

impl KnowledgeBase {
    /// Checks a name against Bedrock's pattern `([0-9a-zA-Z][_-]?){1,100}`:
    /// letters and digits, each optionally followed by a single `-` or `_`.
    pub fn validate_name(name: &str) -> Result<()> {
        let mut groups = 0;
        let mut prev_alnum = false;
        for c in name.chars() {
            if c.is_ascii_alphanumeric() {
                groups += 1;
                prev_alnum = true;
            } else if (c == '-' || c == '_') && prev_alnum {
                prev_alnum = false;
            } else {
                return Err(Error::InvalidInput(
                    "name may contain letters and digits, each optionally followed by a single - or _"
                        .into(),
                ));
            }
        }
        if groups == 0 || groups > NAME_MAX_LEN {
            return Err(Error::InvalidInput(format!(
                "name must have 1 to {NAME_MAX_LEN} letters or digits"
            )));
        }
        Ok(())
    }

    pub fn validate_description(description: &str) -> Result<()> {
        if description.chars().count() > DESCRIPTION_MAX_LEN {
            return Err(Error::InvalidInput(format!(
                "description must be at most {DESCRIPTION_MAX_LEN} characters"
            )));
        }
        Ok(())
    }
}

/// The embedding model a KB was created with, copied from the config
/// catalog. At startup the server compares it with the config and refuses to
/// start if the entry changed or disappeared.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct EmbeddingSnapshot {
    pub model_id: String,
    pub model: String,
    pub dimensions: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct StorageConfiguration {
    /// Name of a `[vector_stores.*]` entry in the config.
    pub vector_store_id: String,
    /// Table / index / collection name in that store, created by the user
    /// before the KB (okb never creates or drops it). One per KB.
    pub index_name: String,
    pub field_mapping: FieldMapping,
}

/// Which of the user's columns hold what, as in Bedrock's RDS field mapping.
/// Bookkeeping columns okb needs besides these have fixed names.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct FieldMapping {
    /// Holds the chunk id.
    pub primary_key_field: String,
    pub vector_field: String,
    /// Holds the chunk text.
    pub text_field: String,
    /// Holds the chunk metadata (`jsonb`), which filters run on.
    pub metadata_field: String,
}

impl Default for FieldMapping {
    fn default() -> Self {
        Self {
            primary_key_field: "id".into(),
            vector_field: "embedding".into(),
            text_field: "text".into(),
            metadata_field: "metadata".into(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum KnowledgeBaseStatus {
    Creating,
    Active,
    Deleting,
    Failed,
}

impl KnowledgeBaseStatus {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Creating => "CREATING",
            Self::Active => "ACTIVE",
            Self::Deleting => "DELETING",
            Self::Failed => "FAILED",
        }
    }
}

impl std::str::FromStr for KnowledgeBaseStatus {
    type Err = Error;

    fn from_str(s: &str) -> Result<Self> {
        [Self::Creating, Self::Active, Self::Deleting, Self::Failed]
            .into_iter()
            .find(|v| v.as_str() == s)
            .ok_or_else(|| Error::Internal(format!("unknown knowledge base status {s:?}")))
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DataSource {
    pub id: DataSourceId,
    pub knowledge_base_id: KnowledgeBaseId,
    pub name: String,
    pub description: Option<String>,
    pub source: DataSourceConfiguration,
    pub parsing: ParsingConfiguration,
    pub chunking: ChunkingConfiguration,
    pub data_deletion_policy: DataDeletionPolicy,
    pub created_at: DateTime<Utc>,
    pub updated_at: DateTime<Utc>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "SCREAMING_SNAKE_CASE")]
pub enum DataSourceConfiguration {
    S3(S3Configuration),
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct S3Configuration {
    pub bucket: String,
    /// Only objects under these prefixes are ingested. Empty = whole bucket.
    #[serde(default)]
    pub inclusion_prefixes: Vec<String>,
    /// For S3-compatible services (MinIO, R2). `None` = AWS.
    #[serde(default)]
    pub endpoint_url: Option<String>,
    #[serde(default)]
    pub region: Option<String>,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum DataDeletionPolicy {
    /// Delete the data source's chunks from the vector store.
    #[default]
    Delete,
    /// Keep them.
    Retain,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Document {
    pub id: DocumentId,
    pub knowledge_base_id: KnowledgeBaseId,
    pub data_source_id: DataSourceId,
    /// e.g. `s3://bucket/key`.
    pub uri: String,
    /// Version reported by the source (S3 ETag) of the content last indexed.
    pub source_version: Option<String>,
    /// Hash of the parsing + chunking config used for the indexed version.
    pub config_hash: Option<String>,
    pub status: DocumentStatus,
    pub status_reason: Option<String>,
    pub updated_at: DateTime<Utc>,
}

/// Mirrors Bedrock's document statuses.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum DocumentStatus {
    Starting,
    InProgress,
    Indexed,
    Failed,
    Deleting,
    NotFound,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct IngestionJob {
    pub id: IngestionJobId,
    pub knowledge_base_id: KnowledgeBaseId,
    pub data_source_id: DataSourceId,
    pub status: IngestionJobStatus,
    pub statistics: IngestionJobStatistics,
    pub failure_reasons: Vec<String>,
    pub started_at: DateTime<Utc>,
    pub updated_at: DateTime<Utc>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum IngestionJobStatus {
    Starting,
    InProgress,
    Complete,
    Failed,
    Stopping,
    Stopped,
}

/// Same fields as Bedrock's `IngestionJobStatistics`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct IngestionJobStatistics {
    pub number_of_documents_scanned: u64,
    pub number_of_metadata_documents_scanned: u64,
    pub number_of_new_documents_indexed: u64,
    pub number_of_modified_documents_indexed: u64,
    pub number_of_metadata_documents_modified: u64,
    pub number_of_documents_deleted: u64,
    pub number_of_documents_failed: u64,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn accepts_bedrock_style_names() {
        for name in [
            "a",
            "kb1",
            "knowledge-base-x1y2z",
            "a_b-c",
            "a-",
            &"x".repeat(100),
        ] {
            assert!(KnowledgeBase::validate_name(name).is_ok(), "{name}");
        }
    }

    #[test]
    fn rejects_other_names() {
        for name in ["", "-a", "a--b", "a_-b", "a b", "é", &"x".repeat(101)] {
            assert!(KnowledgeBase::validate_name(name).is_err(), "{name}");
        }
    }

    #[test]
    fn limits_description_length() {
        assert!(KnowledgeBase::validate_description(&"é".repeat(200)).is_ok());
        assert!(KnowledgeBase::validate_description(&"x".repeat(201)).is_err());
    }

    #[test]
    fn status_round_trips_through_its_string_form() {
        for s in [
            KnowledgeBaseStatus::Creating,
            KnowledgeBaseStatus::Active,
            KnowledgeBaseStatus::Deleting,
            KnowledgeBaseStatus::Failed,
        ] {
            assert_eq!(s.as_str().parse::<KnowledgeBaseStatus>().ok(), Some(s));
        }
    }
}
