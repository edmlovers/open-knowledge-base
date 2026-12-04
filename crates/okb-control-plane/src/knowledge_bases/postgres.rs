//! [`KnowledgeBaseRepository`] on the app database.

use async_trait::async_trait;
use chrono::{DateTime, Utc};
use okb_core::ids::KnowledgeBaseId;
use okb_core::model::{EmbeddingSnapshot, FieldMapping, KnowledgeBase, StorageConfiguration};
use okb_core::{Error, Result};
use sqlx::postgres::{PgPool, PgRow};
use sqlx::{Row, error::ErrorKind};
use uuid::Uuid;

use crate::postgres::storage_error;
use okb_core::repository::KnowledgeBaseRepository;

/// The `knowledge_bases` table.
#[derive(Clone, Debug)]
pub(crate) struct PgKnowledgeBases {
    pool: PgPool,
}

impl PgKnowledgeBases {
    pub(crate) fn new(pool: PgPool) -> Self {
        Self { pool }
    }
}

#[async_trait]
impl KnowledgeBaseRepository for PgKnowledgeBases {
    async fn insert(&self, kb: &KnowledgeBase) -> Result<()> {
        sqlx::query(
            "INSERT INTO knowledge_bases (
                id, name, description,
                embedding_model_id, embedding_model, embedding_dimensions,
                vector_store_id, index_name,
                primary_key_field, vector_field, text_field, metadata_field,
                default_search_type, status, created_at, updated_at
            ) VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12, $13, $14, $15, $16)",
        )
        .bind(kb.id.0)
        .bind(&kb.name)
        .bind(&kb.description)
        .bind(&kb.embedding.model_id)
        .bind(&kb.embedding.model)
        .bind(dimensions_to_db(kb.embedding.dimensions)?)
        .bind(&kb.storage.vector_store_id)
        .bind(&kb.storage.index_name)
        .bind(&kb.storage.field_mapping.primary_key_field)
        .bind(&kb.storage.field_mapping.vector_field)
        .bind(&kb.storage.field_mapping.text_field)
        .bind(&kb.storage.field_mapping.metadata_field)
        .bind(kb.default_search_type.as_str())
        .bind(kb.status.as_str())
        .bind(kb.created_at)
        .bind(kb.updated_at)
        .execute(&self.pool)
        .await
        .map_err(|e| match e {
            sqlx::Error::Database(db) if db.kind() == ErrorKind::UniqueViolation => {
                if db.constraint() == Some("knowledge_bases_name_key") {
                    Error::Conflict(format!(
                        "a knowledge base named {:?} already exists",
                        kb.name
                    ))
                } else {
                    Error::Conflict(format!(
                        "table {:?} is already used by another knowledge base",
                        kb.storage.index_name
                    ))
                }
            }
            e => storage_error(e),
        })?;
        Ok(())
    }

    async fn list(&self) -> Result<Vec<KnowledgeBase>> {
        sqlx::query("SELECT * FROM knowledge_bases ORDER BY created_at DESC, id DESC")
            .fetch_all(&self.pool)
            .await
            .map_err(storage_error)?
            .iter()
            .map(knowledge_base_from_row)
            .collect()
    }

    async fn get(&self, id: KnowledgeBaseId) -> Result<Option<KnowledgeBase>> {
        sqlx::query("SELECT * FROM knowledge_bases WHERE id = $1")
            .bind(id.0)
            .fetch_optional(&self.pool)
            .await
            .map_err(storage_error)?
            .as_ref()
            .map(knowledge_base_from_row)
            .transpose()
    }
}

fn knowledge_base_from_row(row: &PgRow) -> Result<KnowledgeBase> {
    let get = |e: sqlx::Error| Error::Internal(format!("bad knowledge_bases row: {e}"));
    let dimensions: i32 = row.try_get("embedding_dimensions").map_err(get)?;
    let search_type: String = row.try_get("default_search_type").map_err(get)?;
    let status: String = row.try_get("status").map_err(get)?;
    Ok(KnowledgeBase {
        id: KnowledgeBaseId(row.try_get::<Uuid, _>("id").map_err(get)?),
        name: row.try_get("name").map_err(get)?,
        description: row.try_get("description").map_err(get)?,
        embedding: EmbeddingSnapshot {
            model_id: row.try_get("embedding_model_id").map_err(get)?,
            model: row.try_get("embedding_model").map_err(get)?,
            dimensions: u32::try_from(dimensions)
                .map_err(|_| Error::Internal(format!("bad dimensions {dimensions}")))?,
        },
        storage: StorageConfiguration {
            vector_store_id: row.try_get("vector_store_id").map_err(get)?,
            index_name: row.try_get("index_name").map_err(get)?,
            field_mapping: FieldMapping {
                primary_key_field: row.try_get("primary_key_field").map_err(get)?,
                vector_field: row.try_get("vector_field").map_err(get)?,
                text_field: row.try_get("text_field").map_err(get)?,
                metadata_field: row.try_get("metadata_field").map_err(get)?,
            },
        },
        default_search_type: search_type
            .parse()
            .map_err(|_| Error::Internal(format!("bad default_search_type {search_type:?}")))?,
        status: status.parse()?,
        created_at: row.try_get::<DateTime<Utc>, _>("created_at").map_err(get)?,
        updated_at: row.try_get::<DateTime<Utc>, _>("updated_at").map_err(get)?,
    })
}

fn dimensions_to_db(dimensions: u32) -> Result<i32> {
    i32::try_from(dimensions)
        .map_err(|_| Error::InvalidInput(format!("dimensions {dimensions} out of range")))
}
