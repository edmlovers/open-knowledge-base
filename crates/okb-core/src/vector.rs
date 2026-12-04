//! The vector store abstraction.
//!
//! Each knowledge base owns one index (table / collection) in one store, shared
//! by all of its data sources. Chunks carry everything `Retrieve` needs, so
//! the query path never reads chunk data from the app database.

use std::collections::BTreeSet;

use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::Result;
use crate::filter::{FilterOp, RetrievalFilter};
use crate::ids::{ChunkId, DataSourceId, DocumentId, KnowledgeBaseId};
use crate::model::FieldMapping;

/// Bedrock's `overrideSearchType`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum SearchType {
    #[default]
    Semantic,
    Hybrid,
}

impl SearchType {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Semantic => "SEMANTIC",
            Self::Hybrid => "HYBRID",
        }
    }
}

impl std::str::FromStr for SearchType {
    type Err = crate::Error;

    fn from_str(s: &str) -> Result<Self> {
        [Self::Semantic, Self::Hybrid]
            .into_iter()
            .find(|v| v.as_str() == s)
            .ok_or_else(|| crate::Error::InvalidInput(format!("unknown search type {s:?}")))
    }
}

/// What a store can do. Requests that need more fail with a clear error
/// instead of silently degrading.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct VectorStoreCapabilities {
    pub hybrid_search: bool,
    pub filter_ops: BTreeSet<FilterOp>,
}

/// Where a knowledge base's chunks live inside a store.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IndexRef {
    pub knowledge_base_id: KnowledgeBaseId,
    pub index_name: String,
    pub field_mapping: FieldMapping,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IndexSpec {
    pub index: IndexRef,
    pub dimensions: u32,
}

/// One chunk as written to the store.
#[derive(Debug, Clone, PartialEq)]
pub struct ChunkRecord {
    pub id: ChunkId,
    pub document_id: DocumentId,
    pub data_source_id: DataSourceId,
    /// Source version + config hash of the document this chunk came from.
    /// Used to delete the previous version after the new one is committed.
    pub document_version: String,
    pub source_uri: String,
    pub text: String,
    pub embedding: Vec<f32>,
    /// User metadata (from `.metadata.json`) plus page number etc.
    pub metadata: Map<String, Value>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct VectorQuery {
    pub embedding: Vec<f32>,
    /// Raw query text, used by the keyword side of hybrid search.
    pub text: String,
    pub search_type: SearchType,
    pub filter: Option<RetrievalFilter>,
    pub limit: usize,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ScoredChunk {
    pub id: ChunkId,
    pub document_id: DocumentId,
    pub data_source_id: DataSourceId,
    pub source_uri: String,
    pub text: String,
    pub metadata: Map<String, Value>,
    pub score: f32,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DeleteSelector {
    /// Every chunk of a document whose version is not `keep_version`
    /// (`None` deletes all of the document's chunks).
    Document {
        document_id: DocumentId,
        keep_version: Option<String>,
    },
    /// Every chunk of a data source.
    DataSource(DataSourceId),
}

/// A document version present in the store, for reconciliation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StoredDocumentVersion {
    pub document_id: DocumentId,
    pub document_version: String,
}

#[async_trait]
pub trait VectorStore: Send + Sync {
    fn capabilities(&self) -> &VectorStoreCapabilities;

    /// Checks that the user-created index exists and fits the spec (vector
    /// size, mapped fields, the columns okb needs, a vector index). okb never
    /// creates or drops indexes itself: users create them beforehand, as with
    /// Bedrock's own vector stores.
    ///
    /// Returns the index's canonical name (for pgvector, `schema.table`):
    /// two spellings of one index give the same name, so it is what a
    /// knowledge base stores.
    async fn check_index(&self, spec: &IndexSpec) -> Result<String>;

    /// Inserts or replaces chunks by id. Must be idempotent.
    async fn upsert(&self, index: &IndexRef, chunks: &[ChunkRecord]) -> Result<()>;

    /// Returns the number of chunks deleted.
    async fn delete(&self, index: &IndexRef, selector: &DeleteSelector) -> Result<u64>;

    async fn query(&self, index: &IndexRef, query: &VectorQuery) -> Result<Vec<ScoredChunk>>;

    /// Lists the document versions stored for a data source.
    async fn document_versions(
        &self,
        index: &IndexRef,
        data_source_id: DataSourceId,
    ) -> Result<Vec<StoredDocumentVersion>>;
}
