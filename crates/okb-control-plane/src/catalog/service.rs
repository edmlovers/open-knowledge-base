use std::sync::Arc;

use okb_core::embedding::EmbeddingProvider;
use okb_core::vector::VectorStore;

/// The options the admin declared, each with the adapter that serves it.
pub struct Catalog {
    embedding_models: Vec<EmbeddingModel>,
    rerank_models: Vec<RerankModel>,
    vector_stores: Vec<VectorStoreEntry>,
}

pub struct EmbeddingModel {
    pub id: String,
    pub display_name: String,
    /// The provider's model name, kept on knowledge bases as a snapshot.
    pub model: String,
    pub dimensions: u32,
    /// `None` when this build cannot call the model's provider yet.
    pub provider: Option<Arc<dyn EmbeddingProvider>>,
}

pub struct RerankModel {
    pub id: String,
    pub display_name: String,
}

pub struct VectorStoreEntry {
    pub id: String,
    pub display_name: String,
    /// The kind of store, such as `pgvector`.
    pub kind: String,
    pub store: Arc<dyn VectorStore>,
}

impl Catalog {
    /// The entries in the order the admin declared them. Ids are unique:
    /// the config is validated before the catalog is built.
    pub fn new(
        embedding_models: Vec<EmbeddingModel>,
        rerank_models: Vec<RerankModel>,
        vector_stores: Vec<VectorStoreEntry>,
    ) -> Self {
        Self {
            embedding_models,
            rerank_models,
            vector_stores,
        }
    }

    pub fn embedding_models(&self) -> &[EmbeddingModel] {
        &self.embedding_models
    }

    pub fn embedding_model(&self, id: &str) -> Option<&EmbeddingModel> {
        self.embedding_models.iter().find(|m| m.id == id)
    }

    pub fn rerank_models(&self) -> &[RerankModel] {
        &self.rerank_models
    }

    pub fn vector_stores(&self) -> &[VectorStoreEntry] {
        &self.vector_stores
    }

    pub fn vector_store(&self, id: &str) -> Option<&VectorStoreEntry> {
        self.vector_stores.iter().find(|s| s.id == id)
    }
}
