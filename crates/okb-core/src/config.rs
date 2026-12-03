//! The server configuration file (TOML).
//!
//! The file is where the admin declares **which options exist**: providers,
//! the embedding/rerank model catalog and vector store connections. Users pick
//! from this catalog in the UI when they create a knowledge base.
//!
//! Secrets are never written in the file: only the name of the environment
//! variable that holds them (`*_env`).

use std::collections::{BTreeMap, BTreeSet};
use std::net::SocketAddr;
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::{Error, Result};

/// The only config format version this build understands.
pub const CONFIG_VERSION: u32 = 1;

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AppConfig {
    pub version: u32,
    #[serde(default)]
    pub server: ServerConfig,
    pub app_db: AppDbConfig,
    #[serde(default)]
    pub providers: BTreeMap<String, ProviderConfig>,
    #[serde(default)]
    pub embedding_models: Vec<EmbeddingModelConfig>,
    #[serde(default)]
    pub rerank_models: Vec<RerankModelConfig>,
    #[serde(default)]
    pub vector_stores: BTreeMap<String, VectorStoreConfig>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ServerConfig {
    #[serde(default = "default_bind")]
    pub bind: SocketAddr,
}

impl Default for ServerConfig {
    fn default() -> Self {
        Self {
            bind: default_bind(),
        }
    }
}

fn default_bind() -> SocketAddr {
    SocketAddr::from(([127, 0, 0, 1], 8080))
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AppDbConfig {
    /// Environment variable holding the Postgres URL of the app database.
    pub url_env: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum ProviderConfig {
    /// Any server speaking the OpenAI `/v1/embeddings` API
    /// (OpenAI, Ollama, vLLM, LM Studio, TEI, ...).
    OpenaiCompatible {
        base_url: String,
        #[serde(default)]
        api_key_env: Option<String>,
    },
    /// Cohere's native API (embeddings with `input_type`, `/rerank`).
    Cohere {
        #[serde(default)]
        base_url: Option<String>,
        api_key_env: String,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EmbeddingModelConfig {
    /// Stable id that knowledge bases reference. Never reuse an id for a
    /// different model.
    pub id: String,
    pub provider: String,
    pub model: String,
    pub dimensions: u32,
    #[serde(default)]
    pub display_name: Option<String>,
    /// Prepended to queries for models that need it (nomic, e5, bge, ...).
    #[serde(default)]
    pub query_prefix: Option<String>,
    /// Prepended to documents for models that need it.
    #[serde(default)]
    pub document_prefix: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RerankModelConfig {
    pub id: String,
    pub provider: String,
    pub model: String,
    #[serde(default)]
    pub display_name: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum VectorStoreConfig {
    Pgvector {
        /// Environment variable holding the Postgres URL of the vector database.
        url_env: String,
        #[serde(default)]
        display_name: Option<String>,
    },
}

impl AppConfig {
    pub fn from_toml_str(s: &str) -> Result<Self> {
        let config: AppConfig =
            toml::from_str(s).map_err(|e| Error::Config(e.message().to_string()))?;
        config.validate()?;
        Ok(config)
    }

    pub fn load(path: &Path) -> Result<Self> {
        let s = std::fs::read_to_string(path)
            .map_err(|e| Error::Config(format!("cannot read {}: {e}", path.display())))?;
        Self::from_toml_str(&s)
    }

    /// Checks the file on its own. Checks against stored knowledge bases
    /// (immutable model entries) happen at server startup.
    pub fn validate(&self) -> Result<()> {
        if self.version != CONFIG_VERSION {
            return Err(Error::Config(format!(
                "unsupported config version {}; this build expects {CONFIG_VERSION}",
                self.version
            )));
        }

        let mut ids = BTreeSet::new();
        for m in &self.embedding_models {
            if !ids.insert(m.id.as_str()) {
                return Err(Error::Config(format!(
                    "duplicate embedding model id {:?}",
                    m.id
                )));
            }
            self.require_provider(&m.provider, "embedding model", &m.id)?;
            if m.dimensions == 0 {
                return Err(Error::Config(format!(
                    "embedding model {:?}: dimensions must be > 0",
                    m.id
                )));
            }
        }

        let mut ids = BTreeSet::new();
        for m in &self.rerank_models {
            if !ids.insert(m.id.as_str()) {
                return Err(Error::Config(format!(
                    "duplicate rerank model id {:?}",
                    m.id
                )));
            }
            self.require_provider(&m.provider, "rerank model", &m.id)?;
        }

        Ok(())
    }

    pub fn embedding_model(&self, id: &str) -> Option<&EmbeddingModelConfig> {
        self.embedding_models.iter().find(|m| m.id == id)
    }

    pub fn rerank_model(&self, id: &str) -> Option<&RerankModelConfig> {
        self.rerank_models.iter().find(|m| m.id == id)
    }

    fn require_provider(&self, provider: &str, what: &str, id: &str) -> Result<()> {
        if self.providers.contains_key(provider) {
            Ok(())
        } else {
            Err(Error::Config(format!(
                "{what} {id:?} references unknown provider {provider:?}"
            )))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const EXAMPLE: &str = include_str!("../../../okb.example.toml");

    #[test]
    fn example_config_is_valid() {
        let config = AppConfig::from_toml_str(EXAMPLE).expect("example config must parse");
        assert!(config.embedding_model("openai-small").is_some());
    }

    #[test]
    fn rejects_unknown_fields() {
        let err = AppConfig::from_toml_str(
            r#"
            version = 1
            surprise = true
            [app_db]
            url_env = "APP_DATABASE_URL"
            "#,
        )
        .unwrap_err();
        assert!(matches!(err, Error::Config(_)), "{err}");
    }

    #[test]
    fn rejects_unknown_provider_reference() {
        let err = AppConfig::from_toml_str(
            r#"
            version = 1
            [app_db]
            url_env = "APP_DATABASE_URL"
            [[embedding_models]]
            id = "m"
            provider = "missing"
            model = "x"
            dimensions = 8
            "#,
        )
        .unwrap_err();
        assert!(err.to_string().contains("unknown provider"), "{err}");
    }
}
