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

use std::sync::Arc;

use axum::routing::get;
use axum::{Json, Router};
use okb_core::config::AppConfig;
use tokio::net::TcpListener;
use utoipa::OpenApi;
use utoipa_axum::router::OpenApiRouter;

/// Shared state for handlers.
#[derive(Clone)]
pub struct AppState {
    pub config: Arc<AppConfig>,
}

#[derive(OpenApi)]
#[openapi(
    info(title = "okb control plane", description = "Manage knowledge bases and read the model catalog."),
    tags((name = catalog::TAG, description = "Options declared by the admin in the config file"))
)]
struct ApiDoc;

/// The control plane routes under `/v1` and their OpenAPI document.
fn control_plane() -> (Router<AppState>, utoipa::openapi::OpenApi) {
    OpenApiRouter::with_openapi(ApiDoc::openapi())
        .nest("/v1", catalog::router())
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
pub async fn serve(config: AppConfig) -> std::io::Result<()> {
    let bind = config.server.bind;
    let state = AppState {
        config: Arc::new(config),
    };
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
