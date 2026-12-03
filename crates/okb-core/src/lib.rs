//! Core domain types and extension traits for okb.
//!
//! Everything that adapters plug into lives here: providers
//! ([`embedding::EmbeddingProvider`], [`rerank::RerankProvider`]), vector stores
//! ([`vector::VectorStore`]), data sources ([`source::DocumentSource`]),
//! parsers ([`parse::Parser`]) and chunkers ([`chunk::Chunker`]).
//! This crate has no I/O of its own.

pub mod chunk;
pub mod config;
pub mod embedding;
pub mod error;
pub mod filter;
pub mod ids;
pub mod model;
pub mod parse;
pub mod rerank;
pub mod source;
pub mod vector;

pub use error::{Error, Result};
