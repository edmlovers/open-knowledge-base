//! `VectorStore` on pgvector.
//!
//! One table per knowledge base, HNSW index on the vector column, a
//! `tsvector` column for the keyword side of hybrid search (fused with RRF),
//! and metadata in `jsonb` for filter translation.

use async_trait::async_trait;
use okb_core::filter::FilterOp;
use okb_core::ids::DataSourceId;
use okb_core::vector::{
    ChunkRecord, DeleteSelector, IndexRef, IndexSpec, ScoredChunk, StoredDocumentVersion,
    VectorQuery, VectorStore, VectorStoreCapabilities,
};
use okb_core::{Error, Result};
use sqlx::postgres::{PgPool, PgPoolOptions};

/// pgvector's limit for an HNSW index on a `vector` column.
pub const MAX_HNSW_DIMENSIONS: u32 = 2000;

/// Serializes `ensure_index` across processes: `CREATE EXTENSION` and
/// `CREATE TABLE IF NOT EXISTS` race when run concurrently.
const DDL_LOCK_KEY: i64 = 0x6f6b_625f_6464_6c00; // "okb_ddl\0"

/// Columns every table has, besides the mapped vector, text and metadata ones.
const FIXED_COLUMNS: [&str; 6] = [
    "id",
    "document_id",
    "data_source_id",
    "document_version",
    "source_uri",
    "text_search",
];

/// What the pgvector adapter supports: hybrid search and every filter operator.
pub fn capabilities() -> VectorStoreCapabilities {
    VectorStoreCapabilities {
        hybrid_search: true,
        filter_ops: FilterOp::ALL.into_iter().collect(),
    }
}

pub struct PgVectorStore {
    pool: PgPool,
    capabilities: VectorStoreCapabilities,
}

impl PgVectorStore {
    pub fn new(pool: PgPool) -> Self {
        Self {
            pool,
            capabilities: capabilities(),
        }
    }

    /// Connects on first use, so the server starts while the store is down.
    pub fn connect_lazy(url: &str) -> Result<Self> {
        let pool = PgPoolOptions::new()
            .max_connections(10)
            .connect_lazy(url)
            .map_err(storage_error)?;
        Ok(Self::new(pool))
    }
}

#[async_trait]
impl VectorStore for PgVectorStore {
    fn capabilities(&self) -> &VectorStoreCapabilities {
        &self.capabilities
    }

    async fn ensure_index(&self, spec: &IndexSpec) -> Result<()> {
        let table = &spec.index.index_name;
        let fields = &spec.index.field_mapping;
        check_names(&spec.index)?;
        let dims = spec.dimensions;
        if dims == 0 || dims > MAX_HNSW_DIMENSIONS {
            return Err(Error::Unsupported(format!(
                "pgvector can index 1 to {MAX_HNSW_DIMENSIONS} dimensions with HNSW; the model has {dims}"
            )));
        }

        let mut tx = self.pool.begin().await.map_err(storage_error)?;
        sqlx::query("SELECT pg_advisory_xact_lock($1)")
            .bind(DDL_LOCK_KEY)
            .execute(&mut *tx)
            .await
            .map_err(storage_error)?;
        sqlx::query("CREATE EXTENSION IF NOT EXISTS vector")
            .execute(&mut *tx)
            .await
            .map_err(storage_error)?;

        let existing: Vec<(String, String)> = sqlx::query_as(
            "SELECT attname::text, format_type(atttypid, atttypmod)
             FROM pg_attribute
             WHERE attrelid = to_regclass($1) AND attnum > 0 AND NOT attisdropped",
        )
        .bind(table)
        .fetch_all(&mut *tx)
        .await
        .map_err(storage_error)?;
        if !existing.is_empty() {
            check_existing_table(table, fields, dims, &existing)?;
        }

        let (vector, text, metadata) = (
            quote(&fields.vector_field),
            quote(&fields.text_field),
            quote(&fields.metadata_field),
        );
        let t = quote(table);
        let statements = [
            format!(
                "CREATE TABLE IF NOT EXISTS {t} (
                    id text PRIMARY KEY,
                    document_id uuid NOT NULL,
                    data_source_id uuid NOT NULL,
                    document_version text NOT NULL,
                    source_uri text NOT NULL,
                    {text} text NOT NULL,
                    {vector} vector({dims}) NOT NULL,
                    {metadata} jsonb NOT NULL DEFAULT '{{}}',
                    text_search tsvector GENERATED ALWAYS AS (to_tsvector('simple', {text})) STORED
                )"
            ),
            format!(
                "CREATE INDEX IF NOT EXISTS {} ON {t} USING hnsw ({vector} vector_cosine_ops)",
                quote(&format!("{table}_vector_idx"))
            ),
            format!(
                "CREATE INDEX IF NOT EXISTS {} ON {t} USING gin (text_search)",
                quote(&format!("{table}_text_idx"))
            ),
            format!(
                "CREATE INDEX IF NOT EXISTS {} ON {t} (data_source_id, document_id)",
                quote(&format!("{table}_document_idx"))
            ),
        ];
        for sql in statements {
            sqlx::query(&sql)
                .execute(&mut *tx)
                .await
                .map_err(storage_error)?;
        }
        tx.commit().await.map_err(storage_error)
    }

    async fn drop_index(&self, index: &IndexRef) -> Result<()> {
        check_identifier(&index.index_name)?;
        sqlx::query(&format!(
            "DROP TABLE IF EXISTS {}",
            quote(&index.index_name)
        ))
        .execute(&self.pool)
        .await
        .map_err(storage_error)?;
        Ok(())
    }

    // Writing and reading chunks arrive with ingestion and Retrieve.

    async fn upsert(&self, _index: &IndexRef, _chunks: &[ChunkRecord]) -> Result<()> {
        Err(not_yet("writing chunks"))
    }

    async fn delete(&self, _index: &IndexRef, _selector: &DeleteSelector) -> Result<u64> {
        Err(not_yet("deleting chunks"))
    }

    async fn query(&self, _index: &IndexRef, _query: &VectorQuery) -> Result<Vec<ScoredChunk>> {
        Err(not_yet("querying chunks"))
    }

    async fn document_versions(
        &self,
        _index: &IndexRef,
        _data_source_id: DataSourceId,
    ) -> Result<Vec<StoredDocumentVersion>> {
        Err(not_yet("listing document versions"))
    }
}

fn not_yet(what: &str) -> Error {
    Error::Unsupported(format!(
        "{what} is not implemented by the pgvector store yet"
    ))
}

/// A table created earlier (by okb or by the user) must match the spec.
fn check_existing_table(
    table: &str,
    fields: &okb_core::model::FieldMapping,
    dims: u32,
    columns: &[(String, String)],
) -> Result<()> {
    let type_of = |name: &str| {
        columns
            .iter()
            .find(|(n, _)| n == name)
            .map(|(_, t)| t.as_str())
    };
    let expected_vector = format!("vector({dims})");
    match type_of(&fields.vector_field) {
        Some(t) if t == expected_vector => {}
        Some(t) => {
            return Err(Error::Conflict(format!(
                "table {table} exists with column {} of type {t}, expected {expected_vector}",
                fields.vector_field
            )));
        }
        None => {
            return Err(Error::Conflict(format!(
                "table {table} exists without vector column {}",
                fields.vector_field
            )));
        }
    }
    for (column, expected) in [
        (fields.text_field.as_str(), "text"),
        (fields.metadata_field.as_str(), "jsonb"),
    ] {
        if type_of(column) != Some(expected) {
            return Err(Error::Conflict(format!(
                "table {table} exists without a {expected} column {column}"
            )));
        }
    }
    Ok(())
}

/// Table and column names are interpolated into SQL, so they are restricted
/// to plain lowercase identifiers (and quoted as well).
fn check_names(index: &IndexRef) -> Result<()> {
    check_identifier(&index.index_name)?;
    // Derived index names add up to 13 bytes; Postgres truncates at 63.
    if index.index_name.len() > 50 {
        return Err(Error::InvalidInput(format!(
            "table name {:?} is longer than 50 characters",
            index.index_name
        )));
    }
    let f = &index.field_mapping;
    let mapped = [&f.vector_field, &f.text_field, &f.metadata_field];
    for name in mapped {
        check_identifier(name)?;
        if FIXED_COLUMNS.contains(&name.as_str()) {
            return Err(Error::InvalidInput(format!(
                "field name {name:?} is reserved by okb"
            )));
        }
    }
    if f.vector_field == f.text_field
        || f.vector_field == f.metadata_field
        || f.text_field == f.metadata_field
    {
        return Err(Error::InvalidInput(
            "vector, text and metadata fields must be different columns".into(),
        ));
    }
    Ok(())
}

fn check_identifier(name: &str) -> Result<()> {
    let mut chars = name.chars();
    let valid = matches!(chars.next(), Some('a'..='z' | '_'))
        && chars.all(|c| matches!(c, 'a'..='z' | '0'..='9' | '_'))
        && name.len() <= 63;
    if valid {
        Ok(())
    } else {
        Err(Error::InvalidInput(format!(
            "{name:?} is not a valid name: use lowercase letters, digits and _, starting with a letter or _"
        )))
    }
}

fn quote(identifier: &str) -> String {
    format!("\"{}\"", identifier.replace('"', "\"\""))
}

fn storage_error(e: sqlx::Error) -> Error {
    let retryable = matches!(
        e,
        sqlx::Error::Io(_) | sqlx::Error::PoolTimedOut | sqlx::Error::PoolClosed
    );
    Error::Storage {
        message: format!("vector store: {e}"),
        retryable,
    }
}
