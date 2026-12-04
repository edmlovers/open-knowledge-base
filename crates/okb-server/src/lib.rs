//! The okb process: builds every adapter the config declares, wires them
//! into the control plane (and later the data plane), and serves them.
//!
//! Routes:
//! - `/healthz`: the process is alive
//! - `/v1/...`: control plane (knowledge bases, data sources, ingestion jobs,
//!   catalog), described by OpenAPI at `/v1/openapi.json`
//! - Bedrock Agent Runtime data plane (`Retrieve`, document ingestion)
//! - `/`: the embedded UI
//!
//! This is the only crate that knows which adapter implements which port.

pub mod bootstrap;

use std::net::SocketAddr;

use axum::Router;
use axum::routing::get;
use okb_control_plane::ControlPlane;
use tokio::net::TcpListener;

pub use okb_control_plane::openapi;

/// Every route the process serves.
pub fn router(control_plane: ControlPlane) -> Router {
    okb_control_plane::router(control_plane).route("/healthz", get(healthz))
}

async fn healthz() -> &'static str {
    "ok"
}

/// Serves until Ctrl-C / SIGTERM.
pub async fn serve(bind: SocketAddr, app: Router) -> std::io::Result<()> {
    let listener = TcpListener::bind(bind).await?;
    tracing::info!(%bind, "okb listening");
    axum::serve(listener, app)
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
