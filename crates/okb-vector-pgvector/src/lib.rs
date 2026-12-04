//! `VectorStore` on pgvector.
//!
//! One table per knowledge base, HNSW index on the vector column, a
//! `tsvector` column for the keyword side of hybrid search (fused with RRF),
//! and metadata in `jsonb` for filter translation.

use okb_core::filter::FilterOp;
use okb_core::vector::VectorStoreCapabilities;

/// What the pgvector adapter supports: hybrid search and every filter operator.
pub fn capabilities() -> VectorStoreCapabilities {
    VectorStoreCapabilities {
        hybrid_search: true,
        filter_ops: FilterOp::ALL.into_iter().collect(),
    }
}
