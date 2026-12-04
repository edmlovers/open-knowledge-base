//! The control plane's REST API under `/v1`, and its OpenAPI document.

pub mod error;

use axum::routing::get;
use axum::{Json, Router};
use utoipa::OpenApi;
use utoipa_axum::router::OpenApiRouter;

use crate::{ControlPlane, catalog, knowledge_bases};

#[derive(OpenApi)]
#[openapi(
    info(title = "okb control plane", description = "Manage knowledge bases and read the model catalog."),
    tags(
        (name = catalog::http::TAG, description = "Options declared by the admin in the config file"),
        (name = knowledge_bases::http::TAG, description = "Knowledge bases"),
    )
)]
struct ApiDoc;

fn routes() -> (Router<ControlPlane>, utoipa::openapi::OpenApi) {
    OpenApiRouter::with_openapi(ApiDoc::openapi())
        .nest(
            "/v1",
            catalog::http::router().merge(knowledge_bases::http::router()),
        )
        .split_for_parts()
}

/// The OpenAPI document of the control plane, generated from the handlers.
pub fn openapi() -> utoipa::openapi::OpenApi {
    routes().1
}

/// The `/v1` routes, with the OpenAPI document at `/v1/openapi.json`.
pub fn router(control_plane: ControlPlane) -> Router {
    let (api, doc) = routes();
    api.route("/v1/openapi.json", get(move || async move { Json(doc) }))
        .with_state(control_plane)
}
