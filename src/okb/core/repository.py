"""Ports for the app database: where control-plane entities are kept.

The control plane writes through them; the data plane (`Retrieve`, ingestion)
reads knowledge base configuration through them too, so they live here rather
than in the control plane.
"""

from typing import Protocol

from okb.core.ids import DataSourceId, KnowledgeBaseId
from okb.core.model import DataSource, KnowledgeBase


class KnowledgeBaseRepository(Protocol):
    """Where knowledge bases are kept."""

    async def insert(self, kb: KnowledgeBase) -> None:
        """Fails with `ConflictError` if the name is taken, or if another
        knowledge base uses the same table in the same store."""
        ...

    async def list(self) -> list[KnowledgeBase]:
        """Newest first."""
        ...

    async def get(self, kb_id: KnowledgeBaseId) -> KnowledgeBase | None: ...


class DataSourceRepository(Protocol):
    """Where data sources are kept, each under its knowledge base."""

    async def insert(self, data_source: DataSource) -> None:
        """Fails with `ConflictError` if the knowledge base already has a data
        source of that name, and `NotFoundError` if the knowledge base is gone."""
        ...

    async def list(self, kb_id: KnowledgeBaseId) -> list[DataSource]:
        """Oldest first."""
        ...

    async def get(self, kb_id: KnowledgeBaseId, ds_id: DataSourceId) -> DataSource | None: ...

    async def update(self, data_source: DataSource) -> bool:
        """Replaces everything but the ids and `created_at`. Returns whether the
        data source still existed. Fails with `ConflictError` if the new name is
        taken."""
        ...

    async def delete(self, kb_id: KnowledgeBaseId, ds_id: DataSourceId) -> bool:
        """Returns whether it existed."""
        ...
