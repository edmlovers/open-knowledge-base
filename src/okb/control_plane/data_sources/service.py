"""The data source use cases, written against ports only."""

import logging
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any, Protocol

from pydantic import BaseModel

from okb.core.errors import ConflictError, InvalidInputError, NotFoundError
from okb.core.ids import DataSourceId, KnowledgeBaseId, new_data_source_id
from okb.core.ingestion import IngestionRunner
from okb.core.model import (
    DataDeletionPolicy,
    DataSource,
    DataSourceConfiguration,
    DataSourceName,
    DataSourceStatus,
    Description,
    IngestionJob,
    KnowledgeBaseStatus,
    VectorIngestionConfiguration,
)
from okb.core.repository import DataSourceRepository, KnowledgeBaseRepository
from okb.core.source import SourceAccess

log = logging.getLogger(__name__)


class RunningJobs(Protocol):
    """The part of `IngestionJobRepository` the data sources need."""

    async def running(self, ds_id: DataSourceId) -> IngestionJob | None: ...


class DataSourceSettings(BaseModel, frozen=True, extra="forbid"):
    """Everything a user sets on a data source, on creation and on every update.
    An invalid name, bucket or chunking configuration cannot be built.

    `vector_ingestion` is fixed when the data source is created (as in
    Bedrock): an update may repeat it or leave it out, not change it."""

    name: DataSourceName
    configuration: DataSourceConfiguration
    description: Description = None
    vector_ingestion: VectorIngestionConfiguration | None = None
    """`None`: the default on creation, unchanged on update."""
    data_deletion_policy: DataDeletionPolicy = DataDeletionPolicy.DELETE


def _utc_now() -> datetime:
    return datetime.now(UTC)


class DataSourceService:
    def __init__(
        self,
        *,
        knowledge_bases: KnowledgeBaseRepository,
        repository: DataSourceRepository,
        jobs: RunningJobs,
        runner: IngestionRunner,
        source_access: SourceAccess,
        clock: Callable[[], datetime] = _utc_now,
    ) -> None:
        self._knowledge_bases = knowledge_bases
        self._repository = repository
        self._jobs = jobs
        self._runner = runner
        self._source_access = source_access
        self._clock = clock

    async def create(self, kb_id: KnowledgeBaseId, settings: DataSourceSettings) -> DataSource:
        """Checks that the server can list the configured location, then stores
        the data source, already `AVAILABLE`. Nothing is synced yet."""
        await self._writable_knowledge_base(kb_id)
        await self._source_access.check(settings.configuration)
        now = self._clock()
        ds = DataSource(
            id=new_data_source_id(),
            knowledge_base_id=kb_id,
            status=DataSourceStatus.AVAILABLE,
            created_at=now,
            updated_at=now,
            **_fields(settings),
            vector_ingestion=settings.vector_ingestion or VectorIngestionConfiguration(),
        )
        await self._repository.insert(ds)
        log.info("data source %s created in knowledge base %s: name=%s", ds.id, kb_id, ds.name)
        return ds

    async def list(self, kb_id: KnowledgeBaseId) -> list[DataSource]:
        """Oldest first."""
        await self._knowledge_base(kb_id)
        return await self._repository.list(kb_id)

    async def get(self, kb_id: KnowledgeBaseId, ds_id: DataSourceId) -> DataSource:
        await self._knowledge_base(kb_id)
        return await self._existing(kb_id, ds_id)

    async def update(
        self, kb_id: KnowledgeBaseId, ds_id: DataSourceId, settings: DataSourceSettings
    ) -> DataSource:
        """Replaces every setting but the parsing and chunking configuration,
        which cannot change: documents are indexed with it once, and changing
        it means a new data source. The new settings apply from the next sync.

        The location is checked again only when it changed.
        """
        await self._writable_knowledge_base(kb_id)
        current = await self._existing(kb_id, ds_id)
        # A data source whose deletion failed can change, so that a policy of
        # `RETAIN` lets the next deletion skip what failed (as in Bedrock).
        if current.status is DataSourceStatus.DELETING:
            raise ConflictError(f"data source {ds_id} is being deleted")
        if settings.vector_ingestion not in (None, current.vector_ingestion):
            raise InvalidInputError(
                "the parsing and chunking configuration of a data source cannot change; "
                "create a new data source with the new configuration, then delete this one"
            )
        if settings.configuration != current.configuration:
            if await self._jobs.running(ds_id) is not None:
                # The sync lists one location and would fetch from the other.
                raise ConflictError(
                    f"data source {ds_id} is being synced; stop the sync before moving it"
                )
            await self._source_access.check(settings.configuration)
        updated = current.model_copy(update={**_fields(settings), "updated_at": self._clock()})
        if not await self._repository.update(updated):
            raise NotFoundError(f"data source {ds_id}")
        log.info("data source %s updated", ds_id)
        return updated

    async def delete(self, kb_id: KnowledgeBaseId, ds_id: DataSourceId) -> DataSource:
        """Marks it `DELETING` and deletes it in the background: its chunks
        (unless its `dataDeletionPolicy` is `RETAIN`), then the record with its
        jobs and documents. Deleting one being deleted changes nothing; one
        left `DELETE_UNSUCCESSFUL` is deleted again.

        Refused while a sync of it runs, atomically: a sync cannot start in
        between either."""
        await self._knowledge_base(kb_id)
        ds, started = await self._repository.begin_delete(kb_id, ds_id, self._clock())
        if started:
            try:
                await self._runner.delete_data_source(ds)
            except BaseException:
                await self._repository.set_status(
                    ds_id, DataSourceStatus.DELETE_UNSUCCESSFUL, self._clock()
                )
                raise
            log.info("data source %s of knowledge base %s: deleting", ds_id, kb_id)
        return ds

    async def _knowledge_base(self, kb_id: KnowledgeBaseId) -> KnowledgeBaseStatus:
        kb = await self._knowledge_bases.get(kb_id)
        if kb is None:
            raise NotFoundError(f"knowledge base {kb_id}")
        return kb.status

    async def _writable_knowledge_base(self, kb_id: KnowledgeBaseId) -> None:
        status = await self._knowledge_base(kb_id)
        if status is not KnowledgeBaseStatus.ACTIVE:
            raise ConflictError(
                f"knowledge base {kb_id} is {status.value.lower()}; "
                "data sources can change only while it is active"
            )

    async def _existing(self, kb_id: KnowledgeBaseId, ds_id: DataSourceId) -> DataSource:
        ds = await self._repository.get(kb_id, ds_id)
        if ds is None:
            raise NotFoundError(f"data source {ds_id}")
        return ds


def _fields(settings: DataSourceSettings) -> dict[str, Any]:
    """The settings as `DataSource` fields, which share their names, but for
    `vector_ingestion`, which only creation sets."""
    return {k: v for k, v in settings if k != "vector_ingestion"}
