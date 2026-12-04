"""Core domain types and extension interfaces for okb.

Everything that adapters plug into lives here: providers
(`embedding.EmbeddingProvider`, `rerank.RerankProvider`), vector stores
(`vector.VectorStore`), data sources (`source.DocumentSource`), parsers
(`parse.Parser`) and chunkers (`chunk.Chunker`).
This package has no I/O of its own, apart from reading the config file.
"""

from okb.core.errors import OkbError

__all__ = ["OkbError"]
