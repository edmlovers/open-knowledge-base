//! Knowledge base endpoints: create, list, get.
//!
//! The request is shaped after Bedrock's `CreateKnowledgeBase`, with catalog
//! ids in place of ARNs and no IAM (ADR 0001). The embedding model and the
//! storage are fixed at creation; nothing here changes them afterwards.

use axum::Json;
use axum::extract::rejection::{JsonRejection, PathRejection};
use axum::extract::{Path, State};
use axum::http::StatusCode;
use chrono::{DateTime, Utc};
use okb_core::embedding::InputType;
use okb_core::ids::KnowledgeBaseId;
use okb_core::model::{
    self, EmbeddingSnapshot, FieldMapping as CoreFieldMapping, KnowledgeBaseStatus as CoreStatus,
};
use okb_core::vector::{IndexRef, IndexSpec, SearchType as CoreSearchType, VectorStore};
use okb_core::{Error, Result};
use serde::{Deserialize, Serialize};
use utoipa::ToSchema;
use utoipa_axum::router::OpenApiRouter;
use utoipa_axum::routes;
use uuid::Uuid;

use crate::AppState;
use crate::error::{ApiError, ErrorBody};

pub const TAG: &str = "knowledge-bases";

/// Embedded once at creation to confirm the model returns vectors of the
/// declared size before the vector table is created.
const DIMENSION_PROBE: &str = "okb dimension check";

pub fn router() -> OpenApiRouter<AppState> {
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
    pub index_name: String,
    pub field_mapping: FieldMapping,
}

#[derive(Debug, Serialize, ToSchema)]
#[serde(rename_all = "camelCase")]
pub struct FieldMapping {
    pub vector_field: String,
    pub text_field: String,
    pub metadata_field: String,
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
        let f = kb.storage.field_mapping;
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
                index_name: kb.storage.index_name,
                field_mapping: FieldMapping {
                    vector_field: f.vector_field,
                    text_field: f.text_field,
                    metadata_field: f.metadata_field,
                },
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
/// Checks that the embedding model returns vectors of the declared size,
/// then creates the knowledge base's table in the vector store.
#[utoipa::path(
    post,
    path = "/knowledge-bases",
    tag = TAG,
    operation_id = "createKnowledgeBase",
    request_body = CreateKnowledgeBaseRequest,
    responses(
        (status = CREATED, description = "The knowledge base is ready", body = KnowledgeBase),
        (status = BAD_REQUEST, description = "Invalid request, or the model returned vectors of another size", body = ErrorBody),
        (status = CONFLICT, description = "The name is taken", body = ErrorBody),
        (status = BAD_GATEWAY, description = "The embedding provider failed", body = ErrorBody),
    )
)]
async fn create_knowledge_base(
    State(state): State<AppState>,
    request: Result<Json<CreateKnowledgeBaseRequest>, JsonRejection>,
) -> Result<(StatusCode, Json<KnowledgeBase>), ApiError> {
    let Json(request) = request?;
    // Creation writes to two databases. Run it in its own task so a client
    // that disconnects part-way cannot cancel it between the steps and leave
    // a half-made knowledge base behind.
    let kb = tokio::spawn(async move { create(&state, request).await })
        .await
        .map_err(|e| Error::Internal(format!("knowledge base creation task failed: {e}")))??;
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
    State(state): State<AppState>,
) -> Result<Json<KnowledgeBaseList>, ApiError> {
    let items = state
        .db
        .list_knowledge_bases()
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
    State(state): State<AppState>,
    id: Result<Path<Uuid>, PathRejection>,
) -> Result<Json<KnowledgeBase>, ApiError> {
    // Something that is not a knowledge base id names no knowledge base.
    let Ok(Path(id)) = id else {
        return Err(Error::NotFound("knowledge base".into()).into());
    };
    let id = KnowledgeBaseId(id);
    let kb = state
        .db
        .get_knowledge_base(id)
        .await?
        .ok_or_else(|| Error::NotFound(format!("knowledge base {id}")))?;
    Ok(Json(kb.into()))
}

// ------------------------------------------------------------------- logic --

async fn create(
    state: &AppState,
    request: CreateKnowledgeBaseRequest,
) -> Result<model::KnowledgeBase> {
    let name = request.name;
    model::KnowledgeBase::validate_name(&name)?;
    let description = request.description.filter(|d| !d.trim().is_empty());
    if let Some(d) = &description {
        model::KnowledgeBase::validate_description(d)?;
    }

    let model_id = request
        .knowledge_base_configuration
        .vector_knowledge_base_configuration
        .embedding_model_id;
    let entry = state
        .config
        .embedding_model(&model_id)
        .ok_or_else(|| Error::InvalidInput(format!("unknown embedding model {model_id:?}")))?;
    let embedder = state.embedding_models.get(&model_id).ok_or_else(|| {
        Error::Unsupported(format!(
            "embedding model {model_id:?} uses a provider this server cannot call yet"
        ))
    })?;

    let store_id = request.storage_configuration.vector_store_id;
    let store = state
        .vector_stores
        .get(&store_id)
        .ok_or_else(|| Error::InvalidInput(format!("unknown vector store {store_id:?}")))?;

    let search_type: CoreSearchType = request
        .default_search_type
        .map_or_else(Default::default, Into::into);
    if search_type == CoreSearchType::Hybrid && !store.capabilities().hybrid_search {
        return Err(Error::InvalidInput(format!(
            "vector store {store_id:?} does not support hybrid search"
        )));
    }

    check_dimensions(embedder.as_ref(), &model_id, entry.dimensions).await?;

    let id = KnowledgeBaseId::new();
    let now = Utc::now();
    let kb = model::KnowledgeBase {
        id,
        name,
        description,
        embedding: EmbeddingSnapshot {
            model_id,
            model: entry.model.clone(),
            dimensions: entry.dimensions,
        },
        storage: model::StorageConfiguration {
            vector_store_id: store_id,
            index_name: model::KnowledgeBase::managed_index_name(id),
            field_mapping: CoreFieldMapping::default(),
            managed: true,
        },
        default_search_type: search_type,
        status: CoreStatus::Creating,
        created_at: now,
        updated_at: now,
    };

    // Record first so the name is reserved, then create the table. If that
    // fails, undo both: nothing half-made stays behind.
    state.db.insert_knowledge_base(&kb).await?;
    let spec = IndexSpec {
        index: IndexRef {
            knowledge_base_id: id,
            index_name: kb.storage.index_name.clone(),
            field_mapping: kb.storage.field_mapping.clone(),
        },
        dimensions: kb.embedding.dimensions,
    };
    if let Err(e) = store.ensure_index(&spec).await {
        undo_create(state, store.as_ref(), &spec.index).await;
        return Err(e);
    }
    let kb = state
        .db
        .set_knowledge_base_status(id, CoreStatus::Active)
        .await?;
    tracing::info!(%id, name = kb.name, "knowledge base created");
    Ok(kb)
}

/// The table may exist even though `ensure_index` failed (the commit went
/// through but its reply was lost), so drop it before removing the record.
/// If it cannot be dropped, keep the record as `FAILED` so the table is not
/// orphaned: deleting the knowledge base later cleans up both.
async fn undo_create(state: &AppState, store: &dyn VectorStore, index: &IndexRef) {
    let id = index.knowledge_base_id;
    let outcome = match store.drop_index(index).await {
        Ok(()) => state.db.delete_knowledge_base_record(id).await,
        Err(e) => {
            tracing::error!(%id, error = %e, "cannot drop the table of a knowledge base that failed to create");
            state
                .db
                .set_knowledge_base_status(id, CoreStatus::Failed)
                .await
                .map(drop)
        }
    };
    if let Err(e) = outcome {
        tracing::error!(%id, error = %e, "cannot clean up a knowledge base that failed to create");
    }
}

async fn check_dimensions(
    embedder: &dyn okb_core::embedding::EmbeddingProvider,
    model_id: &str,
    declared: u32,
) -> Result<()> {
    let vectors = embedder
        .embed(InputType::Document, &[DIMENSION_PROBE.to_owned()])
        .await?;
    let got = vectors.first().map(Vec::len);
    if got == Some(declared as usize) {
        return Ok(());
    }
    let got = got.map_or_else(
        || "no vector".to_owned(),
        |n| format!("vectors of {n} dimensions"),
    );
    Err(Error::InvalidInput(format!(
        "embedding model {model_id:?} returned {got}, but the catalog declares {declared}; \
         ask the admin to fix the model entry in the config file"
    )))
}
