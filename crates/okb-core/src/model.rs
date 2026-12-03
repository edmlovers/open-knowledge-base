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
    /// Table / index / collection name in that store. One per KB.
    pub index_name: String,
    pub field_mapping: FieldMapping,
    /// Whether okb created the index (and may drop it when the KB is deleted).
    pub managed: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct FieldMapping {
    pub vector_field: String,
    pub text_field: String,
    pub metadata_field: String,
}

impl Default for FieldMapping {
    fn default() -> Self {
        Self {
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
