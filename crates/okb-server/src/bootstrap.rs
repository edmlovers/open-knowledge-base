//! Builds the adapters the config declares. Secrets and URLs come from
//! environment variables, read through `env`, never from the file.

use std::collections::BTreeMap;
use std::sync::Arc;

use okb_control_plane::catalog::Catalog;
use okb_control_plane::clock::SystemClock;
use okb_control_plane::{AppDb, ControlPlane};
use okb_core::config::{AppConfig, VectorStoreConfig};
use okb_core::vector::VectorStore;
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
    let embedders = okb_providers::embedding_models(config, env)?;
    let catalog = Catalog::new(config, embedders, vector_stores(config, env)?)?;
    Ok(ControlPlane::new(
        catalog,
        db.knowledge_bases(),
        Arc::new(SystemClock),
    ))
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

/// One adapter per vector store, by config id. Connects on first use.
pub fn vector_stores(
    config: &AppConfig,
    env: Env<'_>,
) -> Result<BTreeMap<String, Arc<dyn VectorStore>>> {
    config
        .vector_stores
        .keys()
        .map(|id| {
            let store: Arc<dyn VectorStore> = Arc::new(pgvector_store(config, id, env)?);
            Ok((id.clone(), store))
        })
        .collect()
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
