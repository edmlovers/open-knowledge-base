use std::path::PathBuf;

use anyhow::Context;
use clap::{Parser, Subcommand};
use okb_core::config::AppConfig;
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
    /// Run the HTTP server.
    Serve,
    /// Validate the configuration file and exit.
    CheckConfig,
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let cli = Cli::parse();
    init_tracing(cli.log_json);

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
        Command::Serve => okb_server::serve(config).await.context("server failed"),
    }
}

fn init_tracing(json: bool) {
    let filter = EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info"));
    let builder = tracing_subscriber::fmt().with_env_filter(filter);
    if json {
        builder.json().init();
    } else {
        builder.init();
    }
}
