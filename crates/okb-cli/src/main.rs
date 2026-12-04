mod vector_table;

use std::path::PathBuf;

use anyhow::Context;
use clap::{Parser, Subcommand};
use okb_app_db::AppDb;
use okb_core::config::AppConfig;
use okb_server::AppState;
use tracing_subscriber::EnvFilter;

#[derive(Parser)]
#[command(name = "okb", version, about = "Open-source knowledge base server")]
struct Cli {
    /// Path to the configuration file.
    #[arg(
        long,
        short,
        env = "OKB_CONFIG",
        default_value = "okb.toml",
        global = true
    )]
    config: PathBuf,

    /// Log as JSON instead of human-readable text.
    #[arg(long, env = "OKB_LOG_JSON", global = true)]
    log_json: bool,

    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Run the HTTP server. The app database must be migrated first.
    Serve,
    /// Apply pending app database migrations and exit.
    Migrate,
    /// Validate the configuration file and exit.
    CheckConfig,
    /// Create the table a knowledge base stores its chunks in.
    #[command(subcommand)]
    VectorTable(vector_table::VectorTableCommand),
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    // A `.env` file in the working directory is optional; real environment
    // variables take precedence over it. Parent directories are not searched,
    // so an unrelated `.env` higher up is never picked up.
    let dotenv = dotenvy::from_path(".env");
    let cli = Cli::parse();
    init_tracing(cli.log_json);

    if let Err(e) = dotenv {
        if !e.not_found() {
            return Err(e).context("reading .env");
        }
    }

    let config = AppConfig::load(&cli.config)
        .with_context(|| format!("loading {}", cli.config.display()))?;

    match cli.command {
        Command::CheckConfig => {
            println!(
                "{}: ok ({} embedding models, {} rerank models, {} vector stores)",
                cli.config.display(),
                config.embedding_models.len(),
                config.rerank_models.len(),
                config.vector_stores.len(),
            );
            Ok(())
        }
        Command::Migrate => {
            let env = |name: &str| std::env::var(name).ok();
            let url = okb_server::app_db_url(&config, &env)?;
            let db = AppDb::connect(&url)
                .await
                .context("connecting to the app database")?;
            let applied = db.migrate().await?;
            println!("app database: {applied} migration(s) applied, schema is up to date");
            Ok(())
        }
        Command::VectorTable(command) => vector_table::run(&config, command).await,
        Command::Serve => {
            let state = AppState::from_env(config).await?;
            okb_server::serve(state).await.context("server failed")
        }
    }
}

fn init_tracing(json: bool) {
    let filter =
        EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info,sqlx=warn"));
    let builder = tracing_subscriber::fmt().with_env_filter(filter);
    if json {
        builder.json().init();
    } else {
        builder.init();
    }
}
