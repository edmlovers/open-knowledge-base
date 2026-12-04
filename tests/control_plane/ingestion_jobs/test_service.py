"""The rules of starting a sync, with every port faked."""

from collections.abc import Collection
from datetime import datetime

import pytest

from okb.control_plane.ingestion_jobs.service import RUNNING as STOPPABLE
from okb.control_plane.ingestion_jobs.service import IngestionJobService
from okb.core.errors import ConflictError, NotFoundError, StorageError
from okb.core.ids import DataSourceId, IngestionJobId, KnowledgeBaseId, new_data_source_id
from okb.core.model import (
    DataSource,
    DataSourceConfiguration,
    DataSourceStatus,
    IngestionJob,
    IngestionJobStatistics,
    IngestionJobStatus,
    KnowledgeBaseStatus,
    VectorIngestionConfiguration,
)
from tests.control_plane.data_sources.test_service import (
    NOON,
    Clock,
    KnowledgeBases,
    Repository,
    knowledge_base,
)

RUNNING = {*STOPPABLE, IngestionJobStatus.STOPPING}

KB = knowledge_base()
CREATING_KB = knowledge_base(KnowledgeBaseStatus.CREATING)


def data_source(kb_id: KnowledgeBaseId, status: DataSourceStatus) -> DataSource:
    return DataSource(
        id=new_data_source_id(),
        knowledge_base_id=kb_id,
        name="docs",
        status=status,
        configuration=DataSourceConfiguration.model_validate(
            {"s3Configuration": {"connectionId": "c", "bucketName": "docs"}}
        ),
        vector_ingestion=VectorIngestionConfiguration(),
        created_at=NOON,
        updated_at=NOON,
    )


class Jobs:
    def __init__(self) -> None:
        self.items: dict[IngestionJobId, IngestionJob] = {}

    async def insert(self, job: IngestionJob) -> None:
        if await self.running(job.data_source_id) is not None:
            raise ConflictError("already being synced")
        self.items[job.id] = job

    async def running(self, ds_id: DataSourceId) -> IngestionJob | None:
        return next(
            (j for j in self.items.values() if j.data_source_id == ds_id and j.status in RUNNING),
            None,
        )

    async def transition(
        self,
        job_id: IngestionJobId,
        from_: Collection[IngestionJobStatus],
        to: IngestionJobStatus,
        now: datetime,
    ) -> bool:
        job = self.items[job_id]
        if job.status not in from_:
            return False
        self.items[job_id] = job.model_copy(update={"status": to, "updated_at": now})
        return True

    async def list_running(self) -> list[IngestionJob]:
        raise NotImplementedError

    async def list(
        self, kb_id: KnowledgeBaseId, ds_id: DataSourceId, *, limit: int
    ) -> list[IngestionJob]:
        return [
            j
            for j in self.items.values()
            if (j.knowledge_base_id, j.data_source_id) == (kb_id, ds_id)
        ][:limit]

    async def get(
        self, kb_id: KnowledgeBaseId, ds_id: DataSourceId, job_id: IngestionJobId
    ) -> IngestionJob | None:
        job = self.items.get(job_id)
        if job is None or (job.knowledge_base_id, job.data_source_id) != (kb_id, ds_id):
            return None
        return job

    async def update(self, job: IngestionJob) -> bool:
        self.items[job.id] = job
        return True


class Runner:
    def __init__(self) -> None:
        self.started: list[IngestionJob] = []
        self.stopped: list[IngestionJobId] = []
        self.fail = False

    async def stop(self, job: IngestionJob) -> None:
        self.stopped.append(job.id)

    async def start(self, job: IngestionJob) -> None:
        if self.fail:
            raise StorageError("app database: down", retryable=True)
        self.started.append(job)

    async def delete_data_source(self, ds: DataSource) -> None:
        raise NotImplementedError


AVAILABLE = data_source(KB.id, DataSourceStatus.AVAILABLE)
DELETING = data_source(KB.id, DataSourceStatus.DELETING)
ON_CREATING_KB = data_source(CREATING_KB.id, DataSourceStatus.AVAILABLE)


@pytest.fixture
def jobs() -> Jobs:
    return Jobs()


@pytest.fixture
def runner() -> Runner:
    return Runner()


class Documents:
    """Counts every running job as having scanned 3 documents."""

    async def statistics(self, job_id: IngestionJobId) -> IngestionJobStatistics:  # noqa: ARG002 (any job)
        return IngestionJobStatistics(number_of_documents_scanned=3)


@pytest.fixture
def service(jobs: Jobs, runner: Runner) -> IngestionJobService:
    data_sources = Repository()
    for ds in (AVAILABLE, DELETING, ON_CREATING_KB):
        data_sources.items[ds.id] = ds
    return IngestionJobService(
        knowledge_bases=KnowledgeBases(KB, CREATING_KB),
        data_sources=data_sources,
        repository=jobs,
        documents=Documents(),  # type: ignore[arg-type]  # only statistics is called
        runner=runner,
        clock=Clock(),
    )


async def test_starts_a_job_in_the_background(service: IngestionJobService, runner: Runner) -> None:
    job = await service.start(KB.id, AVAILABLE.id)
    assert (job.status, job.started_at) == (IngestionJobStatus.STARTING, NOON)
    assert runner.started == [job]
    # While it runs, its statistics are counted from its documents.
    live = job.model_copy(
        update={"statistics": IngestionJobStatistics(number_of_documents_scanned=3)}
    )
    assert await service.list(KB.id, AVAILABLE.id) == [live]
    assert await service.get(KB.id, AVAILABLE.id, job.id) == live


async def test_stops_a_running_job(
    service: IngestionJobService, jobs: Jobs, runner: Runner
) -> None:
    job = await service.start(KB.id, AVAILABLE.id)
    stopping = await service.stop(KB.id, AVAILABLE.id, job.id)
    assert stopping.status is IngestionJobStatus.STOPPING
    assert runner.stopped == [job.id]
    assert (await service.stop(KB.id, AVAILABLE.id, job.id)).status is IngestionJobStatus.STOPPING
    assert runner.stopped == [job.id]  # once
    jobs.items[job.id] = jobs.items[job.id].model_copy(
        update={"status": IngestionJobStatus.STOPPED}
    )
    with pytest.raises(ConflictError, match="is stopped; only a running job can be stopped"):
        await service.stop(KB.id, AVAILABLE.id, job.id)
    # An ended job keeps the statistics it saved.
    assert (await service.get(KB.id, AVAILABLE.id, job.id)).statistics == IngestionJobStatistics()


async def test_a_job_that_ends_while_being_stopped_cannot_be_stopped(
    service: IngestionJobService, jobs: Jobs
) -> None:
    job = await service.start(KB.id, AVAILABLE.id)

    async def ended(*_: object) -> bool:
        jobs.items[job.id] = job.model_copy(update={"status": IngestionJobStatus.COMPLETE})
        return False

    jobs.transition = ended  # type: ignore[method-assign,assignment]
    with pytest.raises(ConflictError, match="is complete"):
        await service.stop(KB.id, AVAILABLE.id, job.id)


async def test_one_job_at_a_time(service: IngestionJobService) -> None:
    await service.start(KB.id, AVAILABLE.id)
    with pytest.raises(ConflictError, match="already being synced"):
        await service.start(KB.id, AVAILABLE.id)


async def test_refuses_what_cannot_be_synced(service: IngestionJobService) -> None:
    with pytest.raises(ConflictError, match="is being deleted"):
        await service.start(KB.id, DELETING.id)
    with pytest.raises(ConflictError, match="is creating"):
        await service.start(CREATING_KB.id, ON_CREATING_KB.id)
    with pytest.raises(NotFoundError):
        await service.start(KB.id, ON_CREATING_KB.id)
    with pytest.raises(NotFoundError):
        await service.start(knowledge_base().id, AVAILABLE.id)
    with pytest.raises(NotFoundError):
        await service.list(knowledge_base().id, AVAILABLE.id)
    with pytest.raises(NotFoundError):
        await service.list(KB.id, new_data_source_id())
    with pytest.raises(NotFoundError):
        await service.get(KB.id, AVAILABLE.id, IngestionJobId(new_data_source_id()))


async def test_a_job_that_cannot_be_queued_fails_and_frees_the_data_source(
    service: IngestionJobService, jobs: Jobs, runner: Runner
) -> None:
    runner.fail = True
    with pytest.raises(StorageError):
        await service.start(KB.id, AVAILABLE.id)
    [failed] = jobs.items.values()
    assert failed.status is IngestionJobStatus.FAILED
    assert failed.failure_reasons == ["the job could not be queued"]
    runner.fail = False
    await service.start(KB.id, AVAILABLE.id)
