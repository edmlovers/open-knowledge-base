//! Wires the control plane with the real adapters, as `okb-server` does.

use std::collections::BTreeMap;
use std::sync::Arc;

use okb_control_plane::catalog::Catalog;
use okb_control_plane::clock::SystemClock;
use okb_control_plane::{AppDb, ControlPlane};
use okb_core::config::{AppConfig, VectorStoreConfig};
use okb_core::vector::VectorStore;
use okb_vector_pgvector::PgVectorStore;

/// `env` gives each vector store's URL; nothing connects yet.
pub fn control_plane(
    config: &AppConfig,
    db: &AppDb,
    env: &dyn Fn(&str) -> Option<String>,
) -> ControlPlane {
    let embedders = okb_providers::embedding_models(config, env).expect("embedders");
    let stores: BTreeMap<String, Arc<dyn VectorStore>> = config
        .vector_stores
        .iter()
        .map(|(id, store)| {
            let VectorStoreConfig::Pgvector { url_env, .. } = store;
            let url = env(url_env).expect("vector store URL");
            let store: Arc<dyn VectorStore> =
                Arc::new(PgVectorStore::connect_lazy(&url).expect("pool"));
            (id.clone(), store)
        })
        .collect();
    let catalog = Catalog::new(config, embedders, stores).expect("catalog");
    ControlPlane::new(
        catalog,
        Arc::new(db.knowledge_bases()),
        Arc::new(SystemClock),
    )
}
