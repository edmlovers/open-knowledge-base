//! Provider adapters.
//!
//! - `openai_compatible`: [`EmbeddingProvider`] over `/embeddings`, applying
//!   the catalog's `query_prefix` / `document_prefix`.
//! - Planned: `cohere` native embeddings (with `input_type`) and Cohere-style
//!   `/rerank` (Cohere, Jina, Voyage, TEI).

pub mod openai_compatible;

use std::collections::BTreeMap;
use std::sync::Arc;

use okb_core::config::{AppConfig, ProviderConfig};
use okb_core::embedding::EmbeddingProvider;
use okb_core::{Error, Result};

use crate::openai_compatible::{
    ApiKey, DEFAULT_BATCH_SIZE, OpenAiCompatibleEmbedder, OpenAiCompatibleOptions,
};

/// Embedding models by catalog id.
pub type EmbeddingModels = BTreeMap<String, Arc<dyn EmbeddingProvider>>;

/// Builds one [`EmbeddingProvider`] per `[[embedding_models]]` entry whose
/// provider kind is supported by this build. `env` reads environment
/// variables (secrets are never in the config file).
///
/// Entries of an unsupported kind are left out; using them fails with
/// [`Error::Unsupported`] at the call site.
pub fn embedding_models(
    config: &AppConfig,
    env: &dyn Fn(&str) -> Option<String>,
) -> Result<EmbeddingModels> {
    let mut models = EmbeddingModels::new();
    for entry in &config.embedding_models {
        let provider = config.providers.get(&entry.provider).ok_or_else(|| {
            Error::Config(format!(
                "embedding model {:?} references unknown provider {:?}",
                entry.id, entry.provider
            ))
        })?;
        match provider {
            ProviderConfig::OpenaiCompatible {
                base_url,
                api_key_env,
            } => {
                let embedder = OpenAiCompatibleEmbedder::new(OpenAiCompatibleOptions {
                    base_url: base_url.clone(),
                    api_key: api_key(api_key_env.as_deref(), env),
                    model: entry.model.clone(),
                    query_prefix: entry.query_prefix.clone(),
                    document_prefix: entry.document_prefix.clone(),
                    batch_size: DEFAULT_BATCH_SIZE,
                })?;
                models.insert(entry.id.clone(), Arc::new(embedder));
            }
            ProviderConfig::Cohere { .. } => {
                tracing::warn!(
                    model = entry.id,
                    "Cohere embeddings are not supported yet; this model cannot be used"
                );
            }
        }
    }
    Ok(models)
}

fn api_key(env_name: Option<&str>, env: &dyn Fn(&str) -> Option<String>) -> ApiKey {
    match env_name {
        None => ApiKey::None,
        Some(name) => match env(name).filter(|v| !v.is_empty()) {
            Some(value) => ApiKey::Value(value),
            None => ApiKey::Missing {
                env: name.to_owned(),
            },
        },
    }
}
