//! `VectorStore` on pgvector.
//!
//! One table per knowledge base, HNSW index on the vector column, a
//! `tsvector` column for the keyword side of hybrid search (fused with RRF),
//! and metadata in `jsonb` for filter translation.
