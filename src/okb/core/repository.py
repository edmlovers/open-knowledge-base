"""Ports for the app database: where control-plane entities are kept.

The control plane writes through them; the data plane (`Retrieve`, ingestion)
reads knowledge base configuration through them too, so they live here rather
than in the control plane.
"""

from typing import Protocol

from okb.core.ids import KnowledgeBaseId
from okb.core.model import KnowledgeBase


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
