//! The app database (Postgres): the control plane's state. Never chunks
//! (ADR 0002). Each feature's repository lives next to the feature.
//!
//! The schema is managed by the migrations in `migrations/`, applied only by
//! an explicit `okb migrate`. The server checks at startup that every
//! migration has been applied and refuses to start otherwise.

use std::collections::BTreeMap;
use std::sync::Arc;

use okb_core::{Error, Result};
use sqlx::migrate::Migrator;
use sqlx::postgres::{PgPool, PgPoolOptions};

use crate::knowledge_bases::KnowledgeBaseRepository;
use crate::knowledge_bases::postgres::PgKnowledgeBases;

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

    /// Knowledge bases, stored in this database.
    pub fn knowledge_bases(&self) -> Arc<dyn KnowledgeBaseRepository> {
        Arc::new(PgKnowledgeBases::new(self.pool.clone()))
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
            .filter(|m| !before.contains_key(&m.version))
            .count())
    }

    /// Fails unless the database schema is exactly what this build expects:
    /// every migration applied, unchanged, and none this build does not know
    /// (a newer `okb migrate` followed by a rollback of the binary).
    pub async fn check_migrations(&self) -> Result<()> {
        let applied = self.applied_migrations().await?;
        let pending: Vec<_> = MIGRATOR
            .iter()
            .filter(|m| !applied.contains_key(&m.version))
            .map(|m| m.description.to_string())
            .collect();
        if !pending.is_empty() {
            return Err(Error::Config(format!(
                "the app database has {} pending migration(s) ({}); run `okb migrate`",
                pending.len(),
                pending.join(", ")
            )));
        }
        for (version, checksum) in &applied {
            match MIGRATOR.iter().find(|m| m.version == *version) {
                None => {
                    return Err(Error::Config(format!(
                        "the app database has migration {version}, which this okb does not know; \
                         it was migrated by a newer version"
                    )));
                }
                Some(m) if m.checksum.as_ref() != checksum.as_slice() => {
                    return Err(Error::Config(format!(
                        "migration {version} ({}) differs from the one applied to the app database",
                        m.description
                    )));
                }
                Some(_) => {}
            }
        }
        Ok(())
    }

    /// Successfully applied migrations: version to checksum.
    async fn applied_migrations(&self) -> Result<BTreeMap<i64, Vec<u8>>> {
        let rows: Vec<(i64, Vec<u8>)> =
            sqlx::query_as("SELECT version, checksum FROM _sqlx_migrations WHERE success")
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
}

pub(crate) fn storage_error(e: sqlx::Error) -> Error {
    let retryable = matches!(
        e,
        sqlx::Error::Io(_) | sqlx::Error::PoolTimedOut | sqlx::Error::PoolClosed
    );
    Error::Storage {
        message: format!("app database: {e}"),
        retryable,
    }
}
