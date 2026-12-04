"""Ports for the app database: where control-plane entities are kept.

The control plane writes through them; the data plane (`Retrieve`, ingestion)
reads knowledge base configuration through them too, so they live here rather
than in the control plane.
"""

from collections.abc import Collection, Sequence
from datetime import datetime
from typing import Protocol

from okb.core.ids import DataSourceId, DocumentId, IngestionJobId, KnowledgeBaseId
from okb.core.model import (
    DataSource,
    DataSourceStatus,
    Document,
    DocumentOutcome,
    IngestionJob,
    IngestionJobStatistics,
    IngestionJobStatus,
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
        source of that name or one whose location overlaps (same bucket, one
        prefix starting with the other), and `NotFoundError` if the knowledge
        base is gone."""
        ...

    async def list_deleting(self) -> list[DataSource]:
        """Every data source being deleted, of every knowledge base."""
        ...

    async def list(self, kb_id: KnowledgeBaseId) -> list[DataSource]:
        """Oldest first."""
        ...

    async def get(self, kb_id: KnowledgeBaseId, ds_id: DataSourceId) -> DataSource | None: ...

    async def update(self, data_source: DataSource) -> bool:
        """Replaces everything but the ids and `created_at`. Returns whether the
        data source still existed. Fails with `ConflictError` if the new name is
        taken or the new location overlaps another data source's."""
        ...

    async def begin_delete(
        self, kb_id: KnowledgeBaseId, ds_id: DataSourceId, now: datetime
    ) -> tuple[DataSource, bool]:
        """Marks it `DELETING`, atomically with the check that no sync of it
        runs: a sync cannot start in between. Returns it, and whether it was not
        `DELETING` already. Fails with `NotFoundError` if it is gone, and
        `ConflictError` if a sync of it runs."""
        ...

    async def set_status(
        self, ds_id: DataSourceId, status: DataSourceStatus, now: datetime
    ) -> None: ...

    async def delete(self, kb_id: KnowledgeBaseId, ds_id: DataSourceId) -> bool:
        """Removes the record with its jobs and documents. Returns whether it
        existed."""
        ...


class IngestionJobRepository(Protocol):
    """Where ingestion jobs are kept, each under its data source."""

    async def insert(self, job: IngestionJob) -> None:
        """Fails with `ConflictError` if a job of the data source is still
        running or the data source is being deleted, and `NotFoundError` if the
        data source is gone."""
        ...

    async def list_running(self) -> list[IngestionJob]:
        """Every job not ended yet, of every data source."""
        ...

    async def running(self, ds_id: DataSourceId) -> IngestionJob | None:
        """The data source's job not ended yet, if any."""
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

    async def transition(
        self,
        job_id: IngestionJobId,
        from_: Collection[IngestionJobStatus],
        to: IngestionJobStatus,
        now: datetime,
    ) -> bool:
        """Changes the status only if it is one of `from_`, atomically. Returns
        whether it changed."""
        ...


class DocumentRepository(Protocol):
    """Where the documents found by syncs are tracked, each under its data source."""

    async def track_many(
        self,
        kb_id: KnowledgeBaseId,
        ds_id: DataSourceId,
        uris: Sequence[str],
        job_id: IngestionJobId,
        now: datetime,
    ) -> list[Document]:
        """Records that job `job_id` found the documents at `uris` (new ones as
        `STARTING`) and returns them, otherwise as they were, in any order.
        Fails with `NotFoundError` if the data source is gone."""
        ...

    async def start(self, doc_id: DocumentId, now: datetime) -> None:
        """Marks it `IN_PROGRESS`; the indexed version stays."""
        ...

    async def mark_unchanged(self, doc_ids: Sequence[DocumentId], now: datetime) -> None:
        """Their chunks are current: the outcome is `UNCHANGED`, nothing else changes."""
        ...

    async def mark_indexed(
        self,
        doc_id: DocumentId,
        source_version: str,
        config_hash: str,
        outcome: DocumentOutcome,
        now: datetime,
    ) -> None:
        """Records the version now in the vector store, as `INDEXED`."""
        ...

    async def mark_failed(self, doc_id: DocumentId, reason: str, now: datetime) -> None:
        """`FAILED`, saying why; the indexed version, if any, stays."""
        ...

    async def settle(self, job_id: IngestionJobId, reason: str, now: datetime) -> int:
        """Fails the documents job `job_id` left unfinished. Returns how many."""
        ...

    async def statistics(self, job_id: IngestionJobId) -> IngestionJobStatistics:
        """What job `job_id` did with the documents it found."""
        ...

    async def unseen(
        self, ds_id: DataSourceId, job_id: IngestionJobId, *, limit: int
    ) -> list[Document]:
        """Documents of the data source that job `job_id` did not find."""
        ...

    async def pending(
        self, job_id: IngestionJobId, *, after: DocumentId | None, limit: int
    ) -> list[Document]:
        """Documents job `job_id` found and has not settled yet (no outcome):
        those to index. By id, starting after `after`."""
        ...

    async def get_many(self, ds_id: DataSourceId, doc_ids: Sequence[DocumentId]) -> list[Document]:
        """Those of `doc_ids` that are documents of the data source."""
        ...

    async def delete(self, doc_id: DocumentId) -> None: ...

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
