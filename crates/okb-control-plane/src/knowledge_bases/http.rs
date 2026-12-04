//! The knowledge base endpoints. The request is shaped after Bedrock's
//! `CreateKnowledgeBase`, with catalog ids in place of ARNs and no IAM
//! (ADR 0001).

use axum::Json;
use axum::extract::rejection::{JsonRejection, PathRejection};
use axum::extract::{Path, State};
use axum::http::StatusCode;
use chrono::{DateTime, Utc};
use okb_core::Error;
use okb_core::ids::KnowledgeBaseId;
use okb_core::model::{self, FieldMapping as CoreFieldMapping, KnowledgeBaseStatus as CoreStatus};
use okb_core::vector::SearchType as CoreSearchType;
use serde::{Deserialize, Serialize};
use utoipa::ToSchema;
use utoipa_axum::router::OpenApiRouter;
use utoipa_axum::routes;
use uuid::Uuid;

use super::CreateKnowledgeBase;
use crate::ControlPlane;
use crate::http::error::{ApiError, ErrorBody};

pub const TAG: &str = "knowledge-bases";

pub fn router() -> OpenApiRouter<ControlPlane> {
    OpenApiRouter::new()
        .routes(routes!(create_knowledge_base, list_knowledge_bases))
        .routes(routes!(get_knowledge_base))
}

// ------------------------------------------------------------------ request --

#[derive(Debug, Deserialize, ToSchema)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct CreateKnowledgeBaseRequest {
    /// Letters and digits, each optionally followed by a single `-` or `_`;
    /// up to 100 letters and digits. Unique within the instance.
    pub name: String,
    /// Up to 200 characters.
    #[serde(default)]
    pub description: Option<String>,
    pub knowledge_base_configuration: CreateKnowledgeBaseConfiguration,
    pub storage_configuration: CreateStorageConfiguration,
    /// Used when a `Retrieve` request does not set `overrideSearchType`.
    /// Defaults to `SEMANTIC`; `HYBRID` needs a store that supports it.
    #[serde(default)]
    pub default_search_type: Option<SearchType>,
}

#[derive(Debug, Deserialize, ToSchema)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct CreateKnowledgeBaseConfiguration {
    pub vector_knowledge_base_configuration: CreateVectorKnowledgeBaseConfiguration,
}

#[derive(Debug, Deserialize, ToSchema)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct CreateVectorKnowledgeBaseConfiguration {
    /// An id from `GET /v1/embedding-models`.
    pub embedding_model_id: String,
}

#[derive(Debug, Deserialize, ToSchema)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct CreateStorageConfiguration {
    /// An id from `GET /v1/vector-stores`.
    pub vector_store_id: String,
    /// A table you created in that store, as `table` or `schema.table`.
    /// It must have the mapped columns, okb's bookkeeping columns and a
    /// vector index; `okb vector-table sql` prints a matching schema.
    /// One table per knowledge base.
    pub table_name: String,
    /// Which columns hold what. Each field defaults to the column name in
    /// the schema `okb vector-table sql` prints.
    #[serde(default)]
    pub field_mapping: FieldMapping,
}

impl From<CreateKnowledgeBaseRequest> for CreateKnowledgeBase {
    fn from(r: CreateKnowledgeBaseRequest) -> Self {
        Self {
            name: r.name,
            description: r.description,
            embedding_model_id: r
                .knowledge_base_configuration
                .vector_knowledge_base_configuration
                .embedding_model_id,
            vector_store_id: r.storage_configuration.vector_store_id,
            table_name: r.storage_configuration.table_name,
            field_mapping: r.storage_configuration.field_mapping.into(),
            default_search_type: r.default_search_type.map(Into::into),
        }
    }
}

// ----------------------------------------------------------------- response --

#[derive(Debug, Serialize, ToSchema)]
#[serde(rename_all = "camelCase")]
pub struct KnowledgeBase {
    pub knowledge_base_id: Uuid,
    pub name: String,
    pub description: Option<String>,
    pub knowledge_base_configuration: KnowledgeBaseConfiguration,
    pub storage_configuration: StorageConfiguration,
    pub default_search_type: SearchType,
    pub status: KnowledgeBaseStatus,
    pub created_at: DateTime<Utc>,
    pub updated_at: DateTime<Utc>,
}

#[derive(Debug, Serialize, ToSchema)]
#[serde(rename_all = "camelCase")]
pub struct KnowledgeBaseConfiguration {
    pub vector_knowledge_base_configuration: VectorKnowledgeBaseConfiguration,
}

/// Fixed at creation.
#[derive(Debug, Serialize, ToSchema)]
#[serde(rename_all = "camelCase")]
pub struct VectorKnowledgeBaseConfiguration {
    pub embedding_model_id: String,
    /// Length of the vectors, checked against the model at creation.
    pub dimensions: u32,
}

/// Fixed at creation.
#[derive(Debug, Serialize, ToSchema)]
#[serde(rename_all = "camelCase")]
pub struct StorageConfiguration {
    pub vector_store_id: String,
    /// The knowledge base's table in the vector store.
    pub table_name: String,
    pub field_mapping: FieldMapping,
}

/// The table's columns for okb's fields, as in Bedrock's RDS field mapping.
#[derive(Debug, Serialize, Deserialize, ToSchema)]
#[serde(rename_all = "camelCase", default, deny_unknown_fields)]
pub struct FieldMapping {
    /// Primary key, holding the chunk id (`text` or `uuid`). Default `id`.
    pub primary_key_field: String,
    /// `vector(n)` with the model's dimensions. Default `embedding`.
    pub vector_field: String,
    /// `text`, the chunk text. Default `text`.
    pub text_field: String,
    /// `jsonb`, the chunk metadata that filters run on. Default `metadata`.
    pub metadata_field: String,
}

impl Default for FieldMapping {
    fn default() -> Self {
        CoreFieldMapping::default().into()
    }
}

impl From<CoreFieldMapping> for FieldMapping {
    fn from(f: CoreFieldMapping) -> Self {
        Self {
            primary_key_field: f.primary_key_field,
            vector_field: f.vector_field,
            text_field: f.text_field,
            metadata_field: f.metadata_field,
        }
    }
}

impl From<FieldMapping> for CoreFieldMapping {
    fn from(f: FieldMapping) -> Self {
        Self {
            primary_key_field: f.primary_key_field,
            vector_field: f.vector_field,
            text_field: f.text_field,
            metadata_field: f.metadata_field,
        }
    }
}

#[derive(Debug, Serialize, ToSchema)]
pub struct KnowledgeBaseList {
    /// Newest first.
    pub items: Vec<KnowledgeBase>,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, ToSchema)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum SearchType {
    Semantic,
    Hybrid,
}

#[derive(Debug, Clone, Copy, Serialize, ToSchema)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum KnowledgeBaseStatus {
    Creating,
    Active,
    Deleting,
    Failed,
}

impl From<SearchType> for CoreSearchType {
    fn from(s: SearchType) -> Self {
        match s {
            SearchType::Semantic => Self::Semantic,
            SearchType::Hybrid => Self::Hybrid,
        }
    }
}

impl From<CoreSearchType> for SearchType {
    fn from(s: CoreSearchType) -> Self {
        match s {
            CoreSearchType::Semantic => Self::Semantic,
            CoreSearchType::Hybrid => Self::Hybrid,
        }
    }
}

impl From<CoreStatus> for KnowledgeBaseStatus {
    fn from(s: CoreStatus) -> Self {
        match s {
            CoreStatus::Creating => Self::Creating,
            CoreStatus::Active => Self::Active,
            CoreStatus::Deleting => Self::Deleting,
            CoreStatus::Failed => Self::Failed,
        }
    }
}

impl From<model::KnowledgeBase> for KnowledgeBase {
    fn from(kb: model::KnowledgeBase) -> Self {
        Self {
            knowledge_base_id: kb.id.0,
            name: kb.name,
            description: kb.description,
            knowledge_base_configuration: KnowledgeBaseConfiguration {
                vector_knowledge_base_configuration: VectorKnowledgeBaseConfiguration {
                    embedding_model_id: kb.embedding.model_id,
                    dimensions: kb.embedding.dimensions,
                },
            },
            storage_configuration: StorageConfiguration {
                vector_store_id: kb.storage.vector_store_id,
                table_name: kb.storage.index_name,
                field_mapping: kb.storage.field_mapping.into(),
            },
            default_search_type: kb.default_search_type.into(),
            status: kb.status.into(),
            created_at: kb.created_at,
            updated_at: kb.updated_at,
        }
    }
}

// ----------------------------------------------------------------- handlers --

/// Creates a knowledge base.
///
/// Checks that the embedding model returns vectors of the declared size and
/// that the table exists and fits the model and field mapping.
#[utoipa::path(
    post,
    path = "/knowledge-bases",
    tag = TAG,
    operation_id = "createKnowledgeBase",
    request_body = CreateKnowledgeBaseRequest,
    responses(
        (status = CREATED, description = "The knowledge base is ready", body = KnowledgeBase),
        (status = BAD_REQUEST, description = "Invalid request, the table is missing or does not fit, or the model returned vectors of another size", body = ErrorBody),
        (status = CONFLICT, description = "The name or the table is taken", body = ErrorBody),
        (status = BAD_GATEWAY, description = "The embedding provider failed", body = ErrorBody),
    )
)]
async fn create_knowledge_base(
    State(cp): State<ControlPlane>,
    request: Result<Json<CreateKnowledgeBaseRequest>, JsonRejection>,
) -> Result<(StatusCode, Json<KnowledgeBase>), ApiError> {
    let Json(request) = request?;
    let kb = cp.knowledge_bases().create(request.into()).await?;
    Ok((StatusCode::CREATED, Json(kb.into())))
}

/// Lists the knowledge bases, newest first.
#[utoipa::path(
    get,
    path = "/knowledge-bases",
    tag = TAG,
    operation_id = "listKnowledgeBases",
    responses((status = OK, description = "The knowledge bases", body = KnowledgeBaseList))
)]
async fn list_knowledge_bases(
    State(cp): State<ControlPlane>,
) -> Result<Json<KnowledgeBaseList>, ApiError> {
    let items = cp
        .knowledge_bases()
        .list()
        .await?
        .into_iter()
        .map(Into::into)
        .collect();
    Ok(Json(KnowledgeBaseList { items }))
}

/// Gets one knowledge base.
#[utoipa::path(
    get,
    path = "/knowledge-bases/{knowledgeBaseId}",
    tag = TAG,
    operation_id = "getKnowledgeBase",
    params(("knowledgeBaseId" = Uuid, Path, description = "The knowledge base id")),
    responses(
        (status = OK, description = "The knowledge base", body = KnowledgeBase),
        (status = NOT_FOUND, description = "No such knowledge base", body = ErrorBody),
    )
)]
async fn get_knowledge_base(
    State(cp): State<ControlPlane>,
    id: Result<Path<Uuid>, PathRejection>,
) -> Result<Json<KnowledgeBase>, ApiError> {
    // Something that is not a knowledge base id names no knowledge base.
    let Ok(Path(id)) = id else {
        return Err(Error::NotFound("knowledge base".into()).into());
    };
    let kb = cp.knowledge_bases().get(KnowledgeBaseId(id)).await?;
    Ok(Json(kb.into()))
}
