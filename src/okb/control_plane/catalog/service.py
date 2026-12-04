"""Builds the catalog a user picks from when creating a knowledge base or a
data source.

The option types are separate from the config types on purpose: they carry
only what a user needs to pick an option, never provider names, URLs, model
names or environment variable names.
"""

from collections.abc import Mapping
from dataclasses import dataclass

from okb.config import AppConfig
from okb.core.errors import ConfigError
from okb.core.vector import VectorStoreCapabilities


@dataclass(frozen=True, slots=True)
class EmbeddingModelOption:
    id: str
    display_name: str
    dimensions: int


@dataclass(frozen=True, slots=True)
class RerankModelOption:
    id: str
    display_name: str


@dataclass(frozen=True, slots=True)
class S3ConnectionOption:
    id: str
    display_name: str


@dataclass(frozen=True, slots=True)
class VectorStoreOption:
    id: str
    display_name: str
    kind: str
    capabilities: VectorStoreCapabilities


class CatalogService:
    """Read-only view of the config catalog.

    `capabilities_by_kind` maps a vector store kind (`"pgvector"`) to what its
    adapter supports. It is injected by the composition root so this module
    never depends on an adapter.
    """

    def __init__(
        self,
        config: AppConfig,
        capabilities_by_kind: Mapping[str, VectorStoreCapabilities],
    ) -> None:
        missing = {s.kind for s in config.vector_stores.values()} - capabilities_by_kind.keys()
        if missing:
            raise ConfigError(f"no adapter for vector store kind(s): {', '.join(sorted(missing))}")
        self._config = config
        self._capabilities_by_kind = dict(capabilities_by_kind)

    def embedding_models(self) -> list[EmbeddingModelOption]:
        return [
            EmbeddingModelOption(
                id=m.id, display_name=m.display_name or m.id, dimensions=m.dimensions
            )
            for m in self._config.embedding_models
        ]

    def rerank_models(self) -> list[RerankModelOption]:
        return [
            RerankModelOption(id=m.id, display_name=m.display_name or m.id)
            for m in self._config.rerank_models
        ]

    def vector_stores(self) -> list[VectorStoreOption]:
        return [
            VectorStoreOption(
                id=store_id,
                display_name=store.display_name or store_id,
                kind=store.kind,
                capabilities=self._capabilities_by_kind[store.kind],
            )
            for store_id, store in self._config.vector_stores.items()
        ]

    def s3_connections(self) -> list[S3ConnectionOption]:
        return [
            S3ConnectionOption(id=connection_id, display_name=c.display_name or connection_id)
            for connection_id, c in self._config.s3_connections.items()
        ]
