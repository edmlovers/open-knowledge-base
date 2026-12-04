//! The okb HTTP server.
//!
//! Routes:
//! - `/healthz`: the process is alive
//! - `/v1/...`: control plane (knowledge bases, data sources, ingestion jobs,
//!   catalog), described by OpenAPI
//! - `/v1/openapi.json`: the OpenAPI document of the control plane
//! - Bedrock Agent Runtime data plane (`Retrieve`, document ingestion)
//! - `/`: the embedded UI

pub mod catalog;
pub mod error;
pub mod knowledge_bases;

use std::collections::BTreeMap;
use std::sync::Arc;

use axum::routing::get;
use axum::{Json, Router};
use okb_app_db::AppDb;
use okb_core::config::{AppConfig, VectorStoreConfig};
use okb_core::vector::VectorStore;
use okb_core::{Error, Result};
use okb_providers::EmbeddingModels;
use okb_vector_pgvector::PgVectorStore;
use tokio::net::TcpListener;
use utoipa::OpenApi;
use utoipa_axum::router::OpenApiRouter;

/// Vector stores by config name.
pub type VectorStores = BTreeMap<String, Arc<dyn VectorStore>>;

/// Shared state for handlers.
#[derive(Clone)]
pub struct AppState {
    pub config: Arc<AppConfig>,
    pub db: AppDb,
    /// Callable embedding models by catalog id.
    pub embedding_models: Arc<EmbeddingModels>,
    pub vector_stores: Arc<VectorStores>,
}

impl AppState {
    /// Builds the providers and vector stores the config declares. `env`
    /// reads environment variables: secrets and URLs never live in the file.
    /// Nothing connects yet.
    pub fn new(config: AppConfig, db: AppDb, env: &dyn Fn(&str) -> Option<String>) -> Result<Self> {
        let embedding_models = okb_providers::embedding_models(&config, env)?;
        let mut vector_stores = VectorStores::new();
        for (id, store) in &config.vector_stores {
            match store {
                VectorStoreConfig::Pgvector { url_env, .. } => {
                    let url = env(url_env).filter(|u| !u.is_empty()).ok_or_else(|| {
                        Error::Config(format!(
                            "vector store {id:?}: environment variable {url_env} is not set"
                        ))
                    })?;
                    vector_stores.insert(id.clone(), Arc::new(PgVectorStore::connect_lazy(&url)?));
                }
            }
        }
        Ok(Self {
            config: Arc::new(config),
            db,
            embedding_models: Arc::new(embedding_models),
            vector_stores: Arc::new(vector_stores),
        })
    }

    /// Connects to the app database named by the config, checks that it is
    /// migrated, and builds the state from the process environment.
    pub async fn from_env(config: AppConfig) -> Result<Self> {
        let env = |name: &str| std::env::var(name).ok();
        let db = AppDb::connect(&app_db_url(&config, &env)?).await?;
        db.check_migrations().await?;
        Self::new(config, db, &env)
    }
}

/// The app database URL, read from the variable the config names.
pub fn app_db_url(config: &AppConfig, env: &dyn Fn(&str) -> Option<String>) -> Result<String> {
    let name = &config.app_db.url_env;
    env(name).filter(|u| !u.is_empty()).ok_or_else(|| {
        Error::Config(format!(
            "environment variable {name} is not set (app database URL)"
        ))
    })
}

#[derive(OpenApi)]
#[openapi(
    info(title = "okb control plane", description = "Manage knowledge bases and read the model catalog."),
    tags(
        (name = catalog::TAG, description = "Options declared by the admin in the config file"),
        (name = knowledge_bases::TAG, description = "Knowledge bases"),
    )
)]
struct ApiDoc;

/// The control plane routes under `/v1` and their OpenAPI document.
fn control_plane() -> (Router<AppState>, utoipa::openapi::OpenApi) {
    OpenApiRouter::with_openapi(ApiDoc::openapi())
        .nest("/v1", catalog::router().merge(knowledge_bases::router()))
        .split_for_parts()
}

/// The OpenAPI document of the control plane, generated from the handlers.
pub fn openapi() -> utoipa::openapi::OpenApi {
    control_plane().1
}

pub fn router(state: AppState) -> Router {
    let (api, doc) = control_plane();
    api.route("/v1/openapi.json", get(move || async move { Json(doc) }))
        .route("/healthz", get(healthz))
        .with_state(state)
}

async fn healthz() -> &'static str {
    "ok"
}

/// Serves until Ctrl-C / SIGTERM.
pub async fn serve(state: AppState) -> std::io::Result<()> {
    let bind = state.config.server.bind;
    let listener = TcpListener::bind(bind).await?;
    tracing::info!(%bind, "okb listening");
    axum::serve(listener, router(state))
        .with_graceful_shutdown(shutdown_signal())
        .await
}

async fn shutdown_signal() {
    let ctrl_c = async {
        if let Err(e) = tokio::signal::ctrl_c().await {
            tracing::error!(error = %e, "cannot listen for Ctrl-C");
        }
    };

    #[cfg(unix)]
    let terminate = async {
        match tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()) {
            Ok(mut signal) => {
                signal.recv().await;
            }
            Err(e) => {
                tracing::error!(error = %e, "cannot listen for SIGTERM");
                std::future::pending::<()>().await;
            }
        }
    };
    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();

    tokio::select! {
        () = ctrl_c => {},
        () = terminate => {},
    }
    tracing::info!("shutting down");
}
