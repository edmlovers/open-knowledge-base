use async_trait::async_trait;
use okb_core::Result;
use okb_core::ids::KnowledgeBaseId;
use okb_core::model::KnowledgeBase;

/// Where knowledge bases are kept.
#[async_trait]
pub trait KnowledgeBaseRepository: Send + Sync {
    /// Fails with [`okb_core::Error::Conflict`] if the name is taken, or if
    /// another knowledge base uses the same table in the same store.
    async fn insert(&self, kb: &KnowledgeBase) -> Result<()>;

    /// Newest first.
    async fn list(&self) -> Result<Vec<KnowledgeBase>>;

    async fn get(&self, id: KnowledgeBaseId) -> Result<Option<KnowledgeBase>>;
}
