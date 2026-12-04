//! Builds the adapters the config declares. Secrets and URLs come from
//! environment variables, read through `env`, never from the file.

use std::sync::Arc;

use okb_control_plane::catalog::{Catalog, EmbeddingModel, RerankModel, VectorStoreEntry};
use okb_control_plane::clock::SystemClock;
use okb_control_plane::{AppDb, ControlPlane};
use okb_core::config::{AppConfig, VectorStoreConfig};
use okb_core::{Error, Result};
use okb_vector_pgvector::PgVectorStore;

/// Reads an environment variable.
pub type Env<'a> = &'a dyn Fn(&str) -> Option<String>;

/// The process environment.
pub fn process_env(name: &str) -> Option<String> {
    std::env::var(name).ok()
}

/// The control plane on the given app database. Nothing connects yet.
pub fn control_plane(config: &AppConfig, db: &AppDb, env: Env<'_>) -> Result<ControlPlane> {
    Ok(ControlPlane::new(
        catalog(config, env)?,
        db.knowledge_bases(),
        Arc::new(SystemClock),
    ))
}

/// The catalog the config declares, each entry joined with its adapter.
/// An embedding model whose provider this build cannot call is listed
/// without one.
pub fn catalog(config: &AppConfig, env: Env<'_>) -> Result<Catalog> {
    let mut embedders = okb_providers::embedding_models(config, env)?;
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
        .map(|(id, store)| {
            let VectorStoreConfig::Pgvector {
                display_name: d, ..
            } = store;
            Ok(VectorStoreEntry {
                id: id.clone(),
                display_name: display_name(d.as_deref(), id),
                kind: "pgvector".to_owned(),
                store: Arc::new(pgvector_store(config, id, env)?),
            })
        })
        .collect::<Result<_>>()?;
    Ok(Catalog::new(embedding_models, rerank_models, vector_stores))
}

fn display_name(declared: Option<&str>, id: &str) -> String {
    declared.unwrap_or(id).to_owned()
}

/// Connects to the app database and checks that it is migrated.
pub async fn app_db(config: &AppConfig, env: Env<'_>) -> Result<AppDb> {
    let db = AppDb::connect(&app_db_url(config, env)?).await?;
    db.check_migrations().await?;
    Ok(db)
}

/// The app database URL, read from the variable the config names.
pub fn app_db_url(config: &AppConfig, env: Env<'_>) -> Result<String> {
    let name = &config.app_db.url_env;
    required(env, name).ok_or_else(|| {
        Error::Config(format!(
            "environment variable {name} is not set (app database URL)"
        ))
    })
}

/// The pgvector adapter for one configured store.
pub fn pgvector_store(config: &AppConfig, id: &str, env: Env<'_>) -> Result<PgVectorStore> {
    let store = config
        .vector_stores
        .get(id)
        .ok_or_else(|| Error::Config(format!("unknown vector store {id:?}")))?;
    let VectorStoreConfig::Pgvector { url_env, .. } = store;
    let url = required(env, url_env).ok_or_else(|| {
        Error::Config(format!(
            "vector store {id:?}: environment variable {url_env} is not set"
        ))
    })?;
    Ok(PgVectorStore::connect_lazy(&url)?.with_store_id(id))
}

fn required(env: Env<'_>, name: &str) -> Option<String> {
    env(name).filter(|v| !v.is_empty())
}
