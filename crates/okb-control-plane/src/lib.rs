//! The okb control plane: knowledge bases (later data sources and ingestion
//! jobs), the model catalog, their REST API and the app database.
//!
//! Our own API, described by OpenAPI (ADR 0001). The Bedrock-compatible data
//! plane lives elsewhere.
//!
//! # Layout
//!
//! One module per feature, each split by layer:
//!
//! ```text
//! <feature>/service.rs     use cases: the rules, written against ports only
//! <feature>/repository.rs  the port the service stores through
//! <feature>/postgres.rs    the port implemented on the app database
//! <feature>/http.rs        REST handlers and their JSON shapes
//! ```
//!
//! Dependencies point inwards: `http` and `postgres` call the service and
//! the port, never each other, and the service knows neither HTTP nor SQL.
//! Domain types and the adapter ports (embedding providers, vector stores)
//! come from `okb-core`. `tests/architecture.rs` enforces the rule.
//!
//! Nothing here builds adapters from the config: the process that runs the
//! control plane (`okb-server`) does, and hands them in.

pub mod catalog;
pub mod clock;
pub mod http;
pub mod knowledge_bases;
pub mod postgres;

use std::sync::Arc;

use crate::catalog::Catalog;
use crate::clock::Clock;
use crate::knowledge_bases::{KnowledgeBaseRepository, KnowledgeBases};

pub use crate::http::{openapi, router};
pub use crate::postgres::AppDb;

/// Every control-plane use case, wired to its adapters. Cheap to clone; the
/// HTTP handlers share one.
#[derive(Clone)]
pub struct ControlPlane {
    pub catalog: Arc<Catalog>,
    pub knowledge_bases: KnowledgeBases,
}

impl ControlPlane {
    pub fn new(
        catalog: Catalog,
        knowledge_bases: Arc<dyn KnowledgeBaseRepository>,
        clock: Arc<dyn Clock>,
    ) -> Self {
        let catalog = Arc::new(catalog);
        Self {
            knowledge_bases: KnowledgeBases::new(catalog.clone(), knowledge_bases, clock),
            catalog,
        }
    }
}
