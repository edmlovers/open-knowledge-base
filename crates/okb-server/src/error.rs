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

/// A request body axum could not read (bad JSON, wrong shape, unknown
/// field): a 400 in the usual `{ message }` shape.
impl From<axum::extract::rejection::JsonRejection> for ApiError {
    fn from(r: axum::extract::rejection::JsonRejection) -> Self {
        Self(okb_core::Error::InvalidInput(r.body_text()))
    }
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        use okb_core::Error as E;
        let (status, message) = match self.0 {
            E::InvalidInput(m) | E::Unsupported(m) => (StatusCode::BAD_REQUEST, m),
            E::NotFound(m) => (StatusCode::NOT_FOUND, format!("not found: {m}")),
            E::Conflict(m) => (StatusCode::CONFLICT, m),
            // Provider messages tell the user what to fix. The adapters leave
            // out bodies that may echo credentials (401/403).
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
