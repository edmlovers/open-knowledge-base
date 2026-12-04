//! `okb vector-table`: helps users create the table a knowledge base uses.
//!
//! okb never creates tables from the server, as with Bedrock's own vector
//! stores. This prints the recommended schema for review, or applies it.

use anyhow::{Context, bail};
use clap::{Args, Subcommand};
use okb_core::config::{AppConfig, VectorStoreConfig};
use okb_core::ids::KnowledgeBaseId;
use okb_core::model::FieldMapping;
use okb_core::vector::{IndexRef, IndexSpec, VectorStore};
use okb_vector_pgvector::PgVectorStore;

#[derive(Subcommand)]
pub enum VectorTableCommand {
    /// Print the SQL that creates a knowledge base table, or run it.
    Sql(SqlArgs),
}

#[derive(Args)]
pub struct SqlArgs {
    /// Table to create, as `table` or `schema.table`.
    #[arg(long)]
    table: String,

    /// Size the vector column for this catalog embedding model.
    #[arg(
        long,
        conflicts_with = "dimensions",
        required_unless_present = "dimensions"
    )]
    embedding_model: Option<String>,

    /// Size the vector column explicitly.
    #[arg(long)]
    dimensions: Option<u32>,

    /// Vector store from the config. May be left out when there is only one.
    #[arg(long)]
    store: Option<String>,

    /// Create the table now instead of printing the SQL. Runs in one
    /// transaction and checks the result as the server will.
    #[arg(long)]
    apply: bool,

    #[arg(long, default_value = "id")]
    primary_key_field: String,
    #[arg(long, default_value = "embedding")]
    vector_field: String,
    #[arg(long, default_value = "text")]
    text_field: String,
    #[arg(long, default_value = "metadata")]
    metadata_field: String,
}

pub async fn run(config: &AppConfig, command: VectorTableCommand) -> anyhow::Result<()> {
    let VectorTableCommand::Sql(args) = command;

    let dimensions = match (&args.embedding_model, args.dimensions) {
        (Some(id), _) => {
            config
                .embedding_model(id)
                .with_context(|| format!("unknown embedding model {id:?}"))?
                .dimensions
        }
        (None, Some(d)) => d,
        (None, None) => bail!("give --embedding-model or --dimensions"),
    };

    let (store_id, store) = match &args.store {
        Some(id) => (
            id.as_str(),
            config
                .vector_stores
                .get(id)
                .with_context(|| format!("unknown vector store {id:?}"))?,
        ),
        None => {
            let mut stores = config.vector_stores.iter();
            match (stores.next(), stores.next()) {
                (Some((id, store)), None) => (id.as_str(), store),
                (None, _) => bail!("the config declares no vector store"),
                _ => bail!("the config declares several vector stores; choose one with --store"),
            }
        }
    };
    let VectorStoreConfig::Pgvector { url_env, .. } = store;

    let spec = IndexSpec {
        index: IndexRef {
            knowledge_base_id: KnowledgeBaseId::new(),
            index_name: args.table.clone(),
            field_mapping: FieldMapping {
                primary_key_field: args.primary_key_field,
                vector_field: args.vector_field,
                text_field: args.text_field,
                metadata_field: args.metadata_field,
            },
        },
        dimensions,
    };

    if !args.apply {
        let statements = okb_vector_pgvector::create_table_sql(
            &spec.index.index_name,
            &spec.index.field_mapping,
            dimensions,
        )?;
        println!(
            "-- Knowledge base table for vector store {store_id:?} ({dimensions} dimensions)."
        );
        println!("-- Review, then run it, or run this command again with --apply.");
        println!("BEGIN;\n");
        for sql in statements {
            println!("{sql};\n");
        }
        println!("COMMIT;");
        return Ok(());
    }

    let url = std::env::var(url_env)
        .ok()
        .filter(|u| !u.is_empty())
        .with_context(|| {
            format!("environment variable {url_env} is not set (vector store {store_id:?})")
        })?;
    let store = PgVectorStore::connect_lazy(&url)?;
    store
        .create_table(&spec)
        .await
        .with_context(|| format!("creating table {}", args.table))?;
    store.check_index(&spec).await?;
    println!(
        "created table {} in vector store {store_id:?} ({dimensions} dimensions); \
         use it as the table name when you create the knowledge base",
        args.table
    );
    Ok(())
}
