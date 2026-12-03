//! Provider adapters.
//!
//! Planned for v1:
//! - `openai_compatible`: implements `EmbeddingProvider` over `/v1/embeddings`,
//!   applying the catalog's `query_prefix` / `document_prefix`.
//! - `cohere`: native embeddings (with `input_type`) and `/rerank`.
//! - Cohere-style `/rerank`: Cohere, Jina, Voyage, TEI.
