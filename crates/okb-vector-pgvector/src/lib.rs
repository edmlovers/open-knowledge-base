//! `VectorStore` on pgvector.
//!
//! Each knowledge base uses one table that the user creates beforehand, as
//! with Bedrock's own vector stores. okb never creates or drops tables from
//! the server; [`create_table_sql`] produces the recommended schema for the
//! `okb vector-table sql` command, which prints it or applies it.
//!
//! A table has the four mapped columns (primary key, vector, text, metadata)
//! plus fixed-name bookkeeping columns, an HNSW (or IVFFlat) index on the
//! vector and a `tsvector` column for the keyword side of hybrid search.

use async_trait::async_trait;
use okb_core::filter::FilterOp;
use okb_core::ids::DataSourceId;
use okb_core::model::FieldMapping;
use okb_core::vector::{
    ChunkRecord, DeleteSelector, IndexRef, IndexSpec, ScoredChunk, StoredDocumentVersion,
    VectorQuery, VectorStore, VectorStoreCapabilities,
};
use okb_core::{Error, Result};
use sqlx::postgres::{PgPool, PgPoolOptions};

/// pgvector's limit for an HNSW or IVFFlat index on a `vector` column.
pub const MAX_INDEXED_DIMENSIONS: u32 = 2000;

/// Columns every table has besides the mapped ones, with their types.
/// Ingestion and `Retrieve` rely on them.
pub const SYSTEM_COLUMNS: [(&str, &str); 5] = [
    ("document_id", "uuid"),
    ("data_source_id", "uuid"),
    ("document_version", "text"),
    ("source_uri", "text"),
    ("text_search", "tsvector"),
];

/// Types accepted for the primary key: okb's chunk ids are 32 hex digits,
/// which Postgres also reads as a `uuid` (the type Bedrock's tables use).
const PRIMARY_KEY_TYPES: [&str; 3] = ["text", "character varying", "uuid"];

/// What the pgvector adapter supports: hybrid search and every filter operator.
pub fn capabilities() -> VectorStoreCapabilities {
    VectorStoreCapabilities {
        hybrid_search: true,
        filter_ops: FilterOp::ALL.into_iter().collect(),
    }
}

/// The recommended table for a knowledge base, as SQL statements to run in
/// order (in one transaction).
pub fn create_table_sql(
    table: &str,
    fields: &FieldMapping,
    dimensions: u32,
) -> Result<Vec<String>> {
    check_names(table, fields)?;
    check_dimensions(dimensions)?;
    let t = quote_table(table);
    let (id, vector, text, metadata) = (
        quote(&fields.primary_key_field),
        quote(&fields.vector_field),
        quote(&fields.text_field),
        quote(&fields.metadata_field),
    );
    // Index names live in the table's schema and must be unique there.
    let base = table.rsplit('.').next().unwrap_or(table);
    let index = |suffix: &str| quote(&truncate_identifier(&format!("{base}_{suffix}")));
    Ok(vec![
        "CREATE EXTENSION IF NOT EXISTS vector".to_owned(),
        format!(
            "CREATE TABLE {t} (\n    \
                {id} text PRIMARY KEY,\n    \
                document_id uuid NOT NULL,\n    \
                data_source_id uuid NOT NULL,\n    \
                document_version text NOT NULL,\n    \
                source_uri text NOT NULL,\n    \
                {text} text NOT NULL,\n    \
                {vector} vector({dimensions}) NOT NULL,\n    \
                {metadata} jsonb NOT NULL DEFAULT '{{}}',\n    \
                text_search tsvector GENERATED ALWAYS AS (to_tsvector('simple', {text})) STORED\n\
            )"
        ),
        format!(
            "CREATE INDEX {} ON {t} USING hnsw ({vector} vector_cosine_ops)",
            index("vector_idx")
        ),
        format!(
            "CREATE INDEX {} ON {t} USING gin (text_search)",
            index("text_idx")
        ),
        format!(
            "CREATE INDEX {} ON {t} (data_source_id, document_id)",
            index("document_idx")
        ),
    ])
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

    /// Runs [`create_table_sql`] in one transaction. For the CLI's `--apply`;
    /// the server never calls it.
    pub async fn create_table(&self, spec: &IndexSpec) -> Result<()> {
        let statements = create_table_sql(
            &spec.index.index_name,
            &spec.index.field_mapping,
            spec.dimensions,
        )?;
        let mut tx = self.pool.begin().await.map_err(storage_error)?;
        for sql in statements {
            sqlx::query(&sql)
                .execute(&mut *tx)
                .await
                .map_err(storage_error)?;
        }
        tx.commit().await.map_err(storage_error)
    }
}

#[async_trait]
impl VectorStore for PgVectorStore {
    fn capabilities(&self) -> &VectorStoreCapabilities {
        &self.capabilities
    }

    async fn check_index(&self, spec: &IndexSpec) -> Result<()> {
        let table = spec.index.index_name.as_str();
        let fields = &spec.index.field_mapping;
        check_names(table, fields)?;
        check_dimensions(spec.dimensions)?;

        let columns: Vec<(String, String)> = sqlx::query_as(
            "SELECT attname::text, format_type(atttypid, atttypmod)
             FROM pg_attribute
             WHERE attrelid = to_regclass($1) AND attnum > 0 AND NOT attisdropped",
        )
        .bind(table)
        .fetch_all(&self.pool)
        .await
        .map_err(storage_error)?;
        if columns.is_empty() {
            return Err(Error::InvalidInput(format!(
                "table {table} does not exist in the vector store; create it first, for \
                 example with `okb vector-table sql --table {table} --dimensions {}`",
                spec.dimensions
            )));
        }
        check_columns(table, fields, spec.dimensions, &columns)?;

        let primary_key: Option<String> = sqlx::query_scalar(
            "SELECT a.attname::text
             FROM pg_index i
             JOIN pg_attribute a ON a.attrelid = i.indrelid AND a.attnum = i.indkey[0]
             WHERE i.indrelid = to_regclass($1) AND i.indisprimary AND i.indnatts = 1",
        )
        .bind(table)
        .fetch_optional(&self.pool)
        .await
        .map_err(storage_error)?;
        if primary_key.as_deref() != Some(fields.primary_key_field.as_str()) {
            return Err(Error::InvalidInput(format!(
                "table {table}: column {} must be the table's primary key, on its own",
                fields.primary_key_field
            )));
        }

        // Without an approximate index every search scans the whole table.
        let vector_indexed: bool = sqlx::query_scalar(
            "SELECT EXISTS (
                SELECT 1 FROM pg_index i
                JOIN pg_class c ON c.oid = i.indexrelid
                JOIN pg_am am ON am.oid = c.relam
                JOIN pg_attribute a ON a.attrelid = i.indrelid AND a.attnum = i.indkey[0]
                WHERE i.indrelid = to_regclass($1) AND a.attname = $2
                  AND am.amname IN ('hnsw', 'ivfflat'))",
        )
        .bind(table)
        .bind(&fields.vector_field)
        .fetch_one(&self.pool)
        .await
        .map_err(storage_error)?;
        if !vector_indexed {
            return Err(Error::InvalidInput(format!(
                "table {table} has no HNSW or IVFFlat index on {}; create one, for example \
                 CREATE INDEX ON {table} USING hnsw ({} vector_cosine_ops)",
                fields.vector_field, fields.vector_field
            )));
        }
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

/// Every column okb uses must exist with the right type.
fn check_columns(
    table: &str,
    fields: &FieldMapping,
    dims: u32,
    columns: &[(String, String)],
) -> Result<()> {
    let type_of = |name: &str| {
        columns
            .iter()
            .find(|(n, _)| n == name)
            .map(|(_, t)| t.as_str())
    };
    let vector_type = format!("vector({dims})");
    let mut expected: Vec<(&str, Vec<&str>)> = vec![
        (
            fields.primary_key_field.as_str(),
            PRIMARY_KEY_TYPES.to_vec(),
        ),
        (fields.vector_field.as_str(), vec![vector_type.as_str()]),
        (fields.text_field.as_str(), vec!["text"]),
        (fields.metadata_field.as_str(), vec!["jsonb"]),
    ];
    expected.extend(SYSTEM_COLUMNS.iter().map(|(n, t)| (*n, vec![*t])));

    for (column, types) in expected {
        match type_of(column) {
            Some(t) if types.contains(&t) => {}
            Some(t) => {
                return Err(Error::InvalidInput(format!(
                    "table {table}: column {column} is {t}, expected {}",
                    types.join(" or ")
                )));
            }
            None => {
                return Err(Error::InvalidInput(format!(
                    "table {table} has no column {column} ({})",
                    types.join(" or ")
                )));
            }
        }
    }
    Ok(())
}

fn check_dimensions(dims: u32) -> Result<()> {
    if dims == 0 || dims > MAX_INDEXED_DIMENSIONS {
        return Err(Error::Unsupported(format!(
            "pgvector can index 1 to {MAX_INDEXED_DIMENSIONS} dimensions; the model has {dims}"
        )));
    }
    Ok(())
}

/// Table and column names are interpolated into SQL, so they are restricted
/// to plain lowercase identifiers (and quoted as well). A table may be
/// qualified with its schema: `schema.table`.
fn check_names(table: &str, fields: &FieldMapping) -> Result<()> {
    let parts: Vec<&str> = table.split('.').collect();
    if parts.len() > 2 {
        return Err(Error::InvalidInput(format!(
            "table {table:?}: use `table` or `schema.table`"
        )));
    }
    for part in parts {
        check_identifier(part)?;
    }

    let mapped = [
        &fields.primary_key_field,
        &fields.vector_field,
        &fields.text_field,
        &fields.metadata_field,
    ];
    for (i, name) in mapped.iter().enumerate() {
        check_identifier(name)?;
        if SYSTEM_COLUMNS.iter().any(|(c, _)| c == name) {
            return Err(Error::InvalidInput(format!(
                "field name {name:?} is reserved by okb"
            )));
        }
        if mapped[..i].contains(name) {
            return Err(Error::InvalidInput(format!(
                "field {name:?} is mapped twice; each field needs its own column"
            )));
        }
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
            "{name:?} is not a valid name: use lowercase letters, digits and _, \
             starting with a letter or _, up to 63 characters"
        )))
    }
}

/// Postgres cuts identifiers at 63 bytes; do it ourselves so the printed SQL
/// says what is created. Names are ASCII, checked by [`check_identifier`].
fn truncate_identifier(name: &str) -> String {
    name.chars().take(63).collect()
}

fn quote(identifier: &str) -> String {
    format!("\"{}\"", identifier.replace('"', "\"\""))
}

fn quote_table(table: &str) -> String {
    table.split('.').map(quote).collect::<Vec<_>>().join(".")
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn create_table_sql_uses_the_mapping_and_size() {
        let fields = FieldMapping {
            primary_key_field: "chunk_id".into(),
            vector_field: "vec".into(),
            text_field: "body".into(),
            metadata_field: "meta".into(),
        };
        let sql = create_table_sql("kb.docs", &fields, 768)
            .expect("sql")
            .join(";\n");
        for part in [
            "CREATE TABLE \"kb\".\"docs\"",
            "\"chunk_id\" text PRIMARY KEY",
            "\"vec\" vector(768) NOT NULL",
            "\"meta\" jsonb",
            "to_tsvector('simple', \"body\")",
            "CREATE INDEX \"docs_vector_idx\" ON \"kb\".\"docs\" USING hnsw (\"vec\" vector_cosine_ops)",
        ] {
            assert!(sql.contains(part), "missing {part:?} in\n{sql}");
        }
    }

    #[test]
    fn rejects_unsafe_or_clashing_names() {
        let ok = FieldMapping::default();
        for table in ["Docs", "docs-1", "a.b.c", "x\"; DROP TABLE y; --", ""] {
            assert!(create_table_sql(table, &ok, 8).is_err(), "{table}");
        }
        let reserved = FieldMapping {
            text_field: "source_uri".into(),
            ..FieldMapping::default()
        };
        assert!(create_table_sql("docs", &reserved, 8).is_err());
        let twice = FieldMapping {
            text_field: "embedding".into(),
            ..FieldMapping::default()
        };
        assert!(create_table_sql("docs", &twice, 8).is_err());
        assert!(create_table_sql("docs", &ok, 3072).is_err());
    }
}
