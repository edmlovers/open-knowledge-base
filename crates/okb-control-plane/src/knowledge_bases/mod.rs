//! Knowledge bases: create, list, get.
//!
//! As with Bedrock's own vector stores, the user creates the table first
//! (`okb vector-table sql` prints the recommended schema) and names it at
//! creation. The embedding model and the storage are fixed from then on.

pub(crate) mod http;
pub(crate) mod postgres;
mod service;

pub use okb_core::repository::KnowledgeBaseRepository;
pub use service::{CreateKnowledgeBase, KnowledgeBases};
