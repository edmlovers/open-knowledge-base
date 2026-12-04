//! Ports for the app database: where control-plane entities are kept.
//!
//! The control plane writes through them; the data plane (`Retrieve`,
//! ingestion) reads knowledge base configuration through them too, so they
//! live here rather than in the control plane.

use async_trait::async_trait;

use crate::Result;
use crate::ids::KnowledgeBaseId;
use crate::model::KnowledgeBase;

/// Where knowledge bases are kept.
#[async_trait]
pub trait KnowledgeBaseRepository: Send + Sync {
    /// Fails with [`crate::Error::Conflict`] if the name is taken, or if
    /// another knowledge base uses the same table in the same store.
    async fn insert(&self, kb: &KnowledgeBase) -> Result<()>;

    /// Newest first.
    async fn list(&self) -> Result<Vec<KnowledgeBase>>;

    async fn get(&self, id: KnowledgeBaseId) -> Result<Option<KnowledgeBase>>;
}
