//! Read-only catalog endpoints: the embedding models, rerank models and vector
//! stores the admin declared in the config file.
//!
//! The response types are separate from the config types on purpose: they
//! carry only what a user needs to pick an option, never provider names,
//! URLs, model names or environment variable names.

use axum::Json;
use axum::extract::State;
use okb_core::config::{AppConfig, VectorStoreConfig};
use serde::Serialize;
use utoipa::ToSchema;
use utoipa_axum::router::OpenApiRouter;
use utoipa_axum::routes;

use crate::AppState;

pub const TAG: &str = "catalog";

pub fn router() -> OpenApiRouter<AppState> {
    OpenApiRouter::new()
        .routes(routes!(list_embedding_models))
        .routes(routes!(list_rerank_models))
        .routes(routes!(list_vector_stores))
}

#[derive(Debug, Serialize, ToSchema)]
#[serde(rename_all = "camelCase")]
pub struct EmbeddingModel {
    pub id: String,
    pub display_name: String,
    pub dimensions: u32,
}

#[derive(Debug, Serialize, ToSchema)]
#[serde(rename_all = "camelCase")]
pub struct RerankModel {
    pub id: String,
    pub display_name: String,
}

#[derive(Debug, Serialize, ToSchema)]
#[serde(rename_all = "camelCase")]
pub struct VectorStore {
    pub id: String,
    pub display_name: String,
    /// The kind of store, such as `pgvector`.
    pub kind: String,
    pub capabilities: VectorStoreCapabilities,
}

#[derive(Debug, Serialize, ToSchema)]
#[serde(rename_all = "camelCase")]
pub struct VectorStoreCapabilities {
    /// Whether the store can serve `HYBRID` searches.
    pub hybrid_search: bool,
}

#[derive(Debug, Serialize, ToSchema)]
pub struct EmbeddingModelList {
    pub items: Vec<EmbeddingModel>,
}

#[derive(Debug, Serialize, ToSchema)]
pub struct RerankModelList {
    pub items: Vec<RerankModel>,
}

#[derive(Debug, Serialize, ToSchema)]
pub struct VectorStoreList {
    pub items: Vec<VectorStore>,
}

/// Lists the embedding models a knowledge base can use.
#[utoipa::path(
    get,
    path = "/embedding-models",
    tag = TAG,
    operation_id = "listEmbeddingModels",
    responses((status = OK, description = "The declared embedding models", body = EmbeddingModelList))
)]
async fn list_embedding_models(State(state): State<AppState>) -> Json<EmbeddingModelList> {
    Json(embedding_models(&state.config))
}

/// Lists the rerank models a retrieval can use.
#[utoipa::path(
    get,
    path = "/rerank-models",
    tag = TAG,
    operation_id = "listRerankModels",
    responses((status = OK, description = "The declared rerank models", body = RerankModelList))
)]
async fn list_rerank_models(State(state): State<AppState>) -> Json<RerankModelList> {
    Json(rerank_models(&state.config))
}

/// Lists the vector stores a knowledge base can live in.
#[utoipa::path(
    get,
    path = "/vector-stores",
    tag = TAG,
    operation_id = "listVectorStores",
    responses((status = OK, description = "The declared vector stores", body = VectorStoreList))
)]
async fn list_vector_stores(State(state): State<AppState>) -> Json<VectorStoreList> {
    Json(vector_stores(&state.config))
}

fn embedding_models(config: &AppConfig) -> EmbeddingModelList {
    let items = config
        .embedding_models
        .iter()
        .map(|m| EmbeddingModel {
            id: m.id.clone(),
            display_name: display_name(m.display_name.as_deref(), &m.id),
            dimensions: m.dimensions,
        })
        .collect();
    EmbeddingModelList { items }
}

fn rerank_models(config: &AppConfig) -> RerankModelList {
    let items = config
        .rerank_models
        .iter()
        .map(|m| RerankModel {
            id: m.id.clone(),
            display_name: display_name(m.display_name.as_deref(), &m.id),
        })
        .collect();
    RerankModelList { items }
}

fn vector_stores(config: &AppConfig) -> VectorStoreList {
    let items = config
        .vector_stores
        .iter()
        .map(|(id, store)| match store {
            VectorStoreConfig::Pgvector {
                display_name: d, ..
            } => {
                let caps = okb_vector_pgvector::capabilities();
                VectorStore {
                    id: id.clone(),
                    display_name: display_name(d.as_deref(), id),
                    kind: "pgvector".to_owned(),
                    capabilities: VectorStoreCapabilities {
                        hybrid_search: caps.hybrid_search,
                    },
                }
            }
        })
        .collect();
    VectorStoreList { items }
}

fn display_name(declared: Option<&str>, id: &str) -> String {
    declared.unwrap_or(id).to_owned()
}
