"""The rules of starting a sync, with every port faked."""

import pytest

from okb.control_plane.ingestion_jobs.service import IngestionJobService
from okb.core.errors import ConflictError, NotFoundError, StorageError
from okb.core.ids import DataSourceId, IngestionJobId, KnowledgeBaseId, new_data_source_id
from okb.core.model import (
    DataSource,
    DataSourceConfiguration,
    DataSourceStatus,
    IngestionJob,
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
        if any(
            j.data_source_id == job.data_source_id and j.status is IngestionJobStatus.STARTING
            for j in self.items.values()
        ):
            raise ConflictError("already being synced")
        self.items[job.id] = job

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
        self.fail = False

    async def start(self, job: IngestionJob) -> None:
        if self.fail:
            raise StorageError("app database: down", retryable=True)
        self.started.append(job)


AVAILABLE = data_source(KB.id, DataSourceStatus.AVAILABLE)
DELETING = data_source(KB.id, DataSourceStatus.DELETING)
ON_CREATING_KB = data_source(CREATING_KB.id, DataSourceStatus.AVAILABLE)


@pytest.fixture
def jobs() -> Jobs:
    return Jobs()


@pytest.fixture
def runner() -> Runner:
    return Runner()


@pytest.fixture
def service(jobs: Jobs, runner: Runner) -> IngestionJobService:
    data_sources = Repository()
    for ds in (AVAILABLE, DELETING, ON_CREATING_KB):
        data_sources.items[ds.id] = ds
    return IngestionJobService(
        knowledge_bases=KnowledgeBases(KB, CREATING_KB),
        data_sources=data_sources,
        repository=jobs,
        runner=runner,
        clock=Clock(),
    )


async def test_starts_a_job_in_the_background(service: IngestionJobService, runner: Runner) -> None:
    job = await service.start(KB.id, AVAILABLE.id)
    assert (job.status, job.started_at) == (IngestionJobStatus.STARTING, NOON)
    assert runner.started == [job]
    assert await service.list(KB.id, AVAILABLE.id) == [job]
    assert await service.get(KB.id, AVAILABLE.id, job.id) == job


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
