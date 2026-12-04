use std::collections::BTreeMap;
use std::sync::Arc;

use okb_core::config::{AppConfig, VectorStoreConfig};
use okb_core::embedding::EmbeddingProvider;
use okb_core::vector::VectorStore;
use okb_core::{Error, Result};

/// The catalog, in config order, joined with the adapters built for it.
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
    pub kind: &'static str,
    pub store: Arc<dyn VectorStore>,
}

impl Catalog {
    /// Joins the config's entries with the adapters built for them, by id.
    /// Every vector store needs an adapter; an embedding model without one
    /// is listed but cannot be used.
    pub fn new(
        config: &AppConfig,
        mut embedders: BTreeMap<String, Arc<dyn EmbeddingProvider>>,
        mut stores: BTreeMap<String, Arc<dyn VectorStore>>,
    ) -> Result<Self> {
        let embedding_models = config
            .embedding_models
            .iter()
            .map(|m| EmbeddingModel {
                id: m.id.clone(),
                display_name: display_name(m.display_name.as_deref(), &m.id),
                model: m.model.clone(),
                dimensions: m.dimensions,
                provider: embedders.remove(&m.id),
            })
            .collect();
        let rerank_models = config
            .rerank_models
            .iter()
            .map(|m| RerankModel {
                id: m.id.clone(),
                display_name: display_name(m.display_name.as_deref(), &m.id),
            })
            .collect();
        let vector_stores = config
            .vector_stores
            .iter()
            .map(|(id, entry)| {
                let VectorStoreConfig::Pgvector {
                    display_name: d, ..
                } = entry;
                let store = stores
                    .remove(id)
                    .ok_or_else(|| Error::Config(format!("vector store {id:?} has no adapter")))?;
                Ok(VectorStoreEntry {
                    id: id.clone(),
                    display_name: display_name(d.as_deref(), id),
                    kind: "pgvector",
                    store,
                })
            })
            .collect::<Result<_>>()?;
        Ok(Self {
            embedding_models,
            rerank_models,
            vector_stores,
        })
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

fn display_name(declared: Option<&str>, id: &str) -> String {
    declared.unwrap_or(id).to_owned()
}
