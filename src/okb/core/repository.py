"""Ports for the app database: where control-plane entities are kept.

The control plane writes through them; the data plane (`Retrieve`, ingestion)
reads knowledge base configuration through them too, so they live here rather
than in the control plane.
"""

from datetime import datetime
from typing import Protocol

from okb.core.ids import DataSourceId, DocumentId, IngestionJobId, KnowledgeBaseId
from okb.core.model import (
    DataSource,
    Document,
    DocumentStatus,
    IngestionJob,
    KnowledgeBase,
)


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


class IngestionJobRepository(Protocol):
    """Where ingestion jobs are kept, each under its data source."""

    async def insert(self, job: IngestionJob) -> None:
        """Fails with `ConflictError` if a job of the data source is still
        running, and `NotFoundError` if the data source is gone."""
        ...

    async def list_running(self) -> list[IngestionJob]:
        """Every job not ended yet, of every data source."""
        ...

    async def list(
        self, kb_id: KnowledgeBaseId, ds_id: DataSourceId, *, limit: int
    ) -> list[IngestionJob]:
        """Newest first."""
        ...

    async def get(
        self, kb_id: KnowledgeBaseId, ds_id: DataSourceId, job_id: IngestionJobId
    ) -> IngestionJob | None: ...

    async def update(self, job: IngestionJob) -> bool:
        """Saves the status, statistics and failure reasons. Returns whether the
        job still existed."""
        ...


class DocumentRepository(Protocol):
    """Where the documents found by syncs are tracked, each under its data source."""

    async def track(
        self, kb_id: KnowledgeBaseId, ds_id: DataSourceId, uri: str, now: datetime
    ) -> Document:
        """The document at `uri`, recorded as `STARTING` if it is new. Fails with
        `NotFoundError` if the data source is gone."""
        ...

    async def set_status(
        self, doc_id: DocumentId, status: DocumentStatus, reason: str | None, now: datetime
    ) -> None:
        """Changes the status only: the indexed version stays."""
        ...

    async def mark_indexed(
        self, doc_id: DocumentId, source_version: str, config_hash: str, now: datetime
    ) -> None:
        """Records the version now in the vector store, as `INDEXED`."""
        ...

    async def list(
        self,
        kb_id: KnowledgeBaseId,
        ds_id: DataSourceId,
        *,
        limit: int,
        after_uri: str | None,
    ) -> list[Document]:
        """By URI, starting after `after_uri`."""
        ...
