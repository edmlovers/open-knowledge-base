"""The document use cases, written against ports only."""

from dataclasses import dataclass

from okb.core.errors import NotFoundError
from okb.core.ids import DataSourceId, KnowledgeBaseId
from okb.core.model import Document
from okb.core.repository import (
    DataSourceRepository,
    DocumentRepository,
    KnowledgeBaseRepository,
)


@dataclass(frozen=True, slots=True)
class DocumentPage:
    items: list[Document]
    next_uri: str | None
    """Where the next page starts after; `None` on the last page."""


class DocumentService:
    def __init__(
        self,
        *,
        knowledge_bases: KnowledgeBaseRepository,
        data_sources: DataSourceRepository,
        repository: DocumentRepository,
    ) -> None:
        self._knowledge_bases = knowledge_bases
        self._data_sources = data_sources
        self._repository = repository

    async def list(
        self, kb_id: KnowledgeBaseId, ds_id: DataSourceId, *, limit: int, after_uri: str | None
    ) -> DocumentPage:
        """A data source's documents by URI, `limit` at a time."""
        if await self._knowledge_bases.get(kb_id) is None:
            raise NotFoundError(f"knowledge base {kb_id}")
        if await self._data_sources.get(kb_id, ds_id) is None:
            raise NotFoundError(f"data source {ds_id}")
        # One more than asked says whether there is a next page.
        items = await self._repository.list(kb_id, ds_id, limit=limit + 1, after_uri=after_uri)
        if len(items) > limit:
            items = items[:limit]
            return DocumentPage(items, items[-1].uri)
        return DocumentPage(items, None)
