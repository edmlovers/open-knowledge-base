"""`VectorStore` on pgvector.

One table per knowledge base, HNSW index on the vector column, a `tsvector`
column for the keyword side of hybrid search (fused with RRF), and metadata
in `jsonb` for filter translation.
"""

from okb.core.filter import FilterOp
from okb.core.vector import VectorStoreCapabilities

CAPABILITIES = VectorStoreCapabilities(hybrid_search=True, filter_ops=frozenset(FilterOp))
"""What the pgvector adapter supports: hybrid search and every filter operator."""
