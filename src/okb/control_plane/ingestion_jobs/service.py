"""The ingestion job use cases, written against ports only."""

import logging
from collections.abc import Callable
from datetime import UTC, datetime

from okb.core.errors import ConflictError, NotFoundError
from okb.core.ids import DataSourceId, IngestionJobId, KnowledgeBaseId, new_ingestion_job_id
from okb.core.ingestion import IngestionRunner
from okb.core.model import (
    DataSourceStatus,
    IngestionJob,
    IngestionJobStatus,
    KnowledgeBaseStatus,
)
from okb.core.repository import (
    DataSourceRepository,
    DocumentRepository,
    IngestionJobRepository,
    KnowledgeBaseRepository,
)

log = logging.getLogger(__name__)

MAX_LISTED_JOBS = 100

RUNNING = frozenset({IngestionJobStatus.STARTING, IngestionJobStatus.IN_PROGRESS})
"""Jobs that can be stopped."""


def _utc_now() -> datetime:
    return datetime.now(UTC)


class IngestionJobService:
    def __init__(
        self,
        *,
        knowledge_bases: KnowledgeBaseRepository,
        data_sources: DataSourceRepository,
        repository: IngestionJobRepository,
        documents: DocumentRepository,
        runner: IngestionRunner,
        clock: Callable[[], datetime] = _utc_now,
    ) -> None:
        self._knowledge_bases = knowledge_bases
        self._data_sources = data_sources
        self._repository = repository
        self._documents = documents
        self._runner = runner
        self._clock = clock

    async def start(self, kb_id: KnowledgeBaseId, ds_id: DataSourceId) -> IngestionJob:
        """Stores a `STARTING` job and runs it in the background. One job runs
        per data source at a time."""
        kb = await self._knowledge_bases.get(kb_id)
        if kb is None:
            raise NotFoundError(f"knowledge base {kb_id}")
        if kb.status is not KnowledgeBaseStatus.ACTIVE:
            raise ConflictError(
                f"knowledge base {kb_id} is {kb.status.value.lower()}; "
                "data sources can be synced only while it is active"
            )
        ds = await self._data_sources.get(kb_id, ds_id)
        if ds is None:
            raise NotFoundError(f"data source {ds_id}")
        if ds.status is not DataSourceStatus.AVAILABLE:
            raise ConflictError(f"data source {ds_id} is being deleted")
        now = self._clock()
        job = IngestionJob(
            id=new_ingestion_job_id(),
            knowledge_base_id=kb_id,
            data_source_id=ds_id,
            status=IngestionJobStatus.STARTING,
            started_at=now,
            updated_at=now,
        )
        await self._repository.insert(job)
        try:
            await self._runner.start(job)
        except BaseException:
            # Left starting, the job would block every later sync.
            failed = job.model_copy(
                update={
                    "status": IngestionJobStatus.FAILED,
                    "failure_reasons": ["the job could not be queued"],
                    "updated_at": self._clock(),
                }
            )
            await self._repository.update(failed)
            raise
        log.info("ingestion job %s started for data source %s", job.id, ds_id)
        return job

    async def list(
        self, kb_id: KnowledgeBaseId, ds_id: DataSourceId, *, limit: int = MAX_LISTED_JOBS
    ) -> list[IngestionJob]:
        """Newest first."""
        await self._data_source(kb_id, ds_id)
        return [await self._live(j) for j in await self._repository.list(kb_id, ds_id, limit=limit)]

    async def get(
        self, kb_id: KnowledgeBaseId, ds_id: DataSourceId, job_id: IngestionJobId
    ) -> IngestionJob:
        await self._data_source(kb_id, ds_id)
        job = await self._repository.get(kb_id, ds_id, job_id)
        if job is None:
            raise NotFoundError(f"ingestion job {job_id}")
        return await self._live(job)

    async def stop(
        self, kb_id: KnowledgeBaseId, ds_id: DataSourceId, job_id: IngestionJobId
    ) -> IngestionJob:
        """Asks a running job to stop: it starts no new work, finishes the
        documents in progress, then ends as `STOPPED`. Stopping a job that is
        stopping already does nothing more."""
        job = await self.get(kb_id, ds_id, job_id)
        if job.status is IngestionJobStatus.STOPPING:
            return job
        stopping = job.status in RUNNING and await self._repository.transition(
            job_id, RUNNING, IngestionJobStatus.STOPPING, self._clock()
        )
        if not stopping:
            job = await self.get(kb_id, ds_id, job_id)  # it may have ended meanwhile
            if job.status is IngestionJobStatus.STOPPING:
                return job
            raise ConflictError(
                f"ingestion job {job_id} is {job.status.value.lower()}; "
                "only a running job can be stopped"
            )
        await self._runner.stop(job)
        log.info("ingestion job %s stopping", job_id)
        return await self.get(kb_id, ds_id, job_id)

    async def _live(self, job: IngestionJob) -> IngestionJob:
        """A running job's statistics are counted from its documents as it goes;
        an ended job's were saved when it ended."""
        if job.status not in {*RUNNING, IngestionJobStatus.STOPPING}:
            return job
        return job.model_copy(update={"statistics": await self._documents.statistics(job.id)})

    async def _data_source(self, kb_id: KnowledgeBaseId, ds_id: DataSourceId) -> None:
        if await self._knowledge_bases.get(kb_id) is None:
            raise NotFoundError(f"knowledge base {kb_id}")
        if await self._data_sources.get(kb_id, ds_id) is None:
            raise NotFoundError(f"data source {ds_id}")
