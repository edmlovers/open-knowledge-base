//! The options the admin declared in the config file: embedding models,
//! rerank models and vector stores, each with the adapter that serves it.

pub(crate) mod http;
mod service;

pub use service::{Catalog, EmbeddingModel, RerankModel, VectorStoreEntry};
