//! The okb HTTP server.
//!
//! Routes:
//! - `/healthz`: the process is alive
//! - `/v1/...`: control plane (knowledge bases, data sources, ingestion jobs,
//!   catalog), described by OpenAPI
//! - Bedrock Agent Runtime data plane (`Retrieve`, document ingestion)
//! - `/`: the embedded UI

use std::sync::Arc;

use axum::Router;
use axum::routing::get;
use okb_core::config::AppConfig;
use tokio::net::TcpListener;

/// Shared state for handlers.
#[derive(Clone)]
pub struct AppState {
    pub config: Arc<AppConfig>,
}

pub fn router(state: AppState) -> Router {
    Router::new()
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
