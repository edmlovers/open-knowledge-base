//! The app database (Postgres): knowledge base and data source configuration,
//! documents and ingestion jobs. Never chunks (ADR 0002).
//!
//! The schema is managed by the migrations in `migrations/`, applied only by
//! an explicit `okb migrate`. The server checks at startup that every
//! migration has been applied and refuses to start otherwise.

use std::collections::BTreeSet;

use chrono::{DateTime, Utc};
use okb_core::ids::KnowledgeBaseId;
use okb_core::model::{
    EmbeddingSnapshot, FieldMapping, KnowledgeBase, KnowledgeBaseStatus, StorageConfiguration,
};
use okb_core::{Error, Result};
use sqlx::migrate::Migrator;
use sqlx::postgres::{PgPool, PgPoolOptions, PgRow};
use sqlx::{Row, error::ErrorKind};
use uuid::Uuid;

static MIGRATOR: Migrator = sqlx::migrate!();

/// A handle to the app database. Cheap to clone.
#[derive(Clone, Debug)]
pub struct AppDb {
    pool: PgPool,
}

impl AppDb {
    pub fn new(pool: PgPool) -> Self {
        Self { pool }
    }

    /// Connects now, failing if the database cannot be reached.
    pub async fn connect(url: &str) -> Result<Self> {
        let pool = PgPoolOptions::new()
            .max_connections(10)
            .connect(url)
            .await
            .map_err(storage_error)?;
        Ok(Self::new(pool))
    }

    /// Connects on first use.
    pub fn connect_lazy(url: &str) -> Result<Self> {
        let pool = PgPoolOptions::new()
            .max_connections(10)
            .connect_lazy(url)
            .map_err(storage_error)?;
        Ok(Self::new(pool))
    }

    pub fn pool(&self) -> &PgPool {
        &self.pool
    }

    /// Applies the pending migrations. Returns how many were applied.
    pub async fn migrate(&self) -> Result<usize> {
        let before = self.applied_migrations().await.unwrap_or_default();
        MIGRATOR.run(&self.pool).await.map_err(|e| Error::Storage {
            message: format!("migration failed: {e}"),
            retryable: false,
        })?;
        Ok(MIGRATOR
            .iter()
            .filter(|m| !before.contains(&m.version))
            .count())
    }

    /// Fails unless every migration of this build has been applied.
    pub async fn check_migrations(&self) -> Result<()> {
        let applied = self.applied_migrations().await?;
        let pending: Vec<_> = MIGRATOR
            .iter()
            .filter(|m| !applied.contains(&m.version))
            .map(|m| m.description.to_string())
            .collect();
        if pending.is_empty() {
            Ok(())
        } else {
            Err(Error::Config(format!(
                "the app database has {} pending migration(s) ({}); run `okb migrate`",
                pending.len(),
                pending.join(", ")
            )))
        }
    }

    async fn applied_migrations(&self) -> Result<BTreeSet<i64>> {
        let rows: Vec<i64> =
            sqlx::query_scalar("SELECT version FROM _sqlx_migrations WHERE success")
                .fetch_all(&self.pool)
                .await
                .map_err(|e| match e {
                    sqlx::Error::Database(db) if db.code().as_deref() == Some("42P01") => {
                        Error::Config(
                            "the app database has not been migrated; run `okb migrate`".into(),
                        )
                    }
                    e => storage_error(e),
                })?;
        Ok(rows.into_iter().collect())
    }

    /// Fails with [`Error::Conflict`] if the name is taken.
    pub async fn insert_knowledge_base(&self, kb: &KnowledgeBase) -> Result<()> {
        sqlx::query(
            "INSERT INTO knowledge_bases (
                id, name, description,
                embedding_model_id, embedding_model, embedding_dimensions,
                vector_store_id, index_name, vector_field, text_field, metadata_field,
                managed_index, default_search_type, status, created_at, updated_at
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
        .bind(&kb.storage.field_mapping.vector_field)
        .bind(&kb.storage.field_mapping.text_field)
        .bind(&kb.storage.field_mapping.metadata_field)
        .bind(kb.storage.managed)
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
                        "index {:?} is already used by another knowledge base",
                        kb.storage.index_name
                    ))
                }
            }
            e => storage_error(e),
        })?;
        Ok(())
    }

    /// Returns the updated knowledge base.
    pub async fn set_knowledge_base_status(
        &self,
        id: KnowledgeBaseId,
        status: KnowledgeBaseStatus,
    ) -> Result<KnowledgeBase> {
        let row = sqlx::query(
            "UPDATE knowledge_bases SET status = $2, updated_at = now()
             WHERE id = $1 RETURNING *",
        )
        .bind(id.0)
        .bind(status.as_str())
        .fetch_optional(&self.pool)
        .await
        .map_err(storage_error)?
        .ok_or_else(|| Error::NotFound(format!("knowledge base {id}")))?;
        knowledge_base_from_row(&row)
    }

    /// Removes the record only. Used to undo a creation that failed part-way.
    pub async fn delete_knowledge_base_record(&self, id: KnowledgeBaseId) -> Result<()> {
        sqlx::query("DELETE FROM knowledge_bases WHERE id = $1")
            .bind(id.0)
            .execute(&self.pool)
            .await
            .map_err(storage_error)?;
        Ok(())
    }

    /// Newest first.
    pub async fn list_knowledge_bases(&self) -> Result<Vec<KnowledgeBase>> {
        sqlx::query("SELECT * FROM knowledge_bases ORDER BY created_at DESC, id DESC")
            .fetch_all(&self.pool)
            .await
            .map_err(storage_error)?
            .iter()
            .map(knowledge_base_from_row)
            .collect()
    }

    pub async fn get_knowledge_base(&self, id: KnowledgeBaseId) -> Result<Option<KnowledgeBase>> {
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
                vector_field: row.try_get("vector_field").map_err(get)?,
                text_field: row.try_get("text_field").map_err(get)?,
                metadata_field: row.try_get("metadata_field").map_err(get)?,
            },
            managed: row.try_get("managed_index").map_err(get)?,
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

fn storage_error(e: sqlx::Error) -> Error {
    let retryable = matches!(
        e,
        sqlx::Error::Io(_) | sqlx::Error::PoolTimedOut | sqlx::Error::PoolClosed
    );
    Error::Storage {
        message: format!("app database: {e}"),
        retryable,
    }
}
