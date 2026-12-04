//! Turning [`okb_core::Error`] into HTTP responses.

use axum::Json;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use serde::Serialize;
use utoipa::ToSchema;

/// The body of every control-plane error response.
#[derive(Debug, Serialize, ToSchema)]
pub struct ErrorBody {
    /// What went wrong, for a person to read.
    pub message: String,
}

#[derive(Debug)]
pub struct ApiError(pub okb_core::Error);

impl From<okb_core::Error> for ApiError {
    fn from(e: okb_core::Error) -> Self {
        Self(e)
    }
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        use okb_core::Error as E;
        let (status, message) = match self.0 {
            E::InvalidInput(m) | E::Unsupported(m) => (StatusCode::BAD_REQUEST, m),
            E::NotFound(m) => (StatusCode::NOT_FOUND, format!("not found: {m}")),
            E::Conflict(m) => (StatusCode::CONFLICT, m),
            // Provider messages are what the provider said; they carry no
            // secrets of ours and tell the user what to fix.
            e @ E::Provider { .. } => (StatusCode::BAD_GATEWAY, e.to_string()),
            // These may name environment variables, hosts or SQL: log them,
            // return a generic message.
            e @ E::Storage { .. } => {
                tracing::error!(error = %e, "storage failure");
                (
                    StatusCode::SERVICE_UNAVAILABLE,
                    "a database is unavailable; see the server logs".to_owned(),
                )
            }
            e @ (E::Config(_) | E::Parse(_) | E::Internal(_)) => {
                tracing::error!(error = %e, "request failed");
                (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "the server could not complete the request; see the server logs".to_owned(),
                )
            }
        };
        (status, Json(ErrorBody { message })).into_response()
    }
}
