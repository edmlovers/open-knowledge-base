"""The rules, with every port faked: no database, no network."""

from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from pydantic import ValidationError

from okb.control_plane.data_sources.service import DataSourceService, DataSourceSettings
from okb.core.errors import ConflictError, InvalidInputError, NotFoundError
from okb.core.ids import (
    DataSourceId,
    IngestionJobId,
    KnowledgeBaseId,
    new_data_source_id,
    new_knowledge_base_id,
)
from okb.core.model import (
    DataDeletionPolicy,
    DataSource,
    DataSourceConfiguration,
    DataSourceStatus,
    EmbeddingSnapshot,
    IngestionJob,
    IngestionJobStatus,
    KnowledgeBase,
    KnowledgeBaseStatus,
    StorageConfiguration,
    VectorIngestionConfiguration,
)

NOON = datetime(2026, 12, 4, 12, tzinfo=UTC)


def knowledge_base(status: KnowledgeBaseStatus = KnowledgeBaseStatus.ACTIVE) -> KnowledgeBase:
    return KnowledgeBase(
        id=new_knowledge_base_id(),
        name="kb",
        embedding=EmbeddingSnapshot(model_id="m", model="m", dimensions=8),
        storage=StorageConfiguration(vector_store_id="main", index_name="public.docs"),
        status=status,
        created_at=NOON,
        updated_at=NOON,
    )


class KnowledgeBases:
    def __init__(self, *kbs: KnowledgeBase) -> None:
        self.items = list(kbs)

    async def insert(self, kb: KnowledgeBase) -> None:
        raise NotImplementedError

    async def list(self) -> list[KnowledgeBase]:
        raise NotImplementedError

    async def get(self, kb_id: KnowledgeBaseId) -> KnowledgeBase | None:
        return next((k for k in self.items if k.id == kb_id), None)


class RunningJobs:
    """The data sources being synced."""

    def __init__(self) -> None:
        self.jobs: dict[DataSourceId, IngestionJob] = {}

    async def running(self, ds_id: DataSourceId) -> IngestionJob | None:
        return self.jobs.get(ds_id)


class Repository:
    def __init__(self, running: RunningJobs | None = None) -> None:
        self.items: dict[DataSourceId, DataSource] = {}
        self._running = running or RunningJobs()

    def _check_name(self, ds: DataSource) -> None:
        if any(
            d.knowledge_base_id == ds.knowledge_base_id and d.name == ds.name and d.id != ds.id
            for d in self.items.values()
        ):
            raise ConflictError("name taken")

    async def insert(self, ds: DataSource) -> None:
        self._check_name(ds)
        self.items[ds.id] = ds

    async def list_deleting(self) -> list[DataSource]:
        raise NotImplementedError

    async def list(self, kb_id: KnowledgeBaseId) -> list[DataSource]:
        return [d for d in self.items.values() if d.knowledge_base_id == kb_id]

    async def get(self, kb_id: KnowledgeBaseId, ds_id: DataSourceId) -> DataSource | None:
        ds = self.items.get(ds_id)
        return ds if ds is not None and ds.knowledge_base_id == kb_id else None

    async def update(self, ds: DataSource) -> bool:
        if ds.id not in self.items:
            return False
        self._check_name(ds)
        self.items[ds.id] = ds
        return True

    async def begin_delete(
        self, kb_id: KnowledgeBaseId, ds_id: DataSourceId, now: datetime
    ) -> tuple[DataSource, bool]:
        ds = await self.get(kb_id, ds_id)
        if ds is None:
            raise NotFoundError(f"data source {ds_id}")
        if ds.status is DataSourceStatus.DELETING:
            return ds, False
        if await self._running.running(ds_id) is not None:
            raise ConflictError(f"data source {ds_id} is being synced; stop the sync first")
        self.items[ds_id] = ds.model_copy(
            update={"status": DataSourceStatus.DELETING, "updated_at": now}
        )
        return self.items[ds_id], True

    async def set_status(
        self, ds_id: DataSourceId, status: DataSourceStatus, now: datetime
    ) -> None:
        self.items[ds_id] = self.items[ds_id].model_copy(
            update={"status": status, "updated_at": now}
        )

    async def delete(self, kb_id: KnowledgeBaseId, ds_id: DataSourceId) -> bool:
        if await self.get(kb_id, ds_id) is None:
            return False
        del self.items[ds_id]
        return True


class Deleter:
    """The runner's deletions, done at once unless `fail`."""

    def __init__(self, repository: Repository) -> None:
        self.repository = repository
        self.deleted: list[DataSourceId] = []
        self.fail = False

    async def start(self, job: IngestionJob) -> None:
        raise NotImplementedError

    async def stop(self, job: IngestionJob) -> None:
        raise NotImplementedError

    async def delete_data_source(self, ds: DataSource) -> None:
        if self.fail:
            raise RuntimeError("cannot queue")
        self.deleted.append(ds.id)
        await self.repository.delete(ds.knowledge_base_id, ds.id)


class Access:
    """Accepts any bucket but `forbidden`; records what it checked."""

    def __init__(self) -> None:
        self.checked: list[str] = []

    async def check(self, configuration: DataSourceConfiguration) -> None:
        bucket = configuration.s3_configuration.bucket_name
        self.checked.append(bucket)
        if bucket == "forbidden":
            raise InvalidInputError("may not list it")


class Clock:
    def __init__(self) -> None:
        self.now = NOON

    def __call__(self) -> datetime:
        return self.now


KB = knowledge_base()
DELETING_KB = knowledge_base(KnowledgeBaseStatus.DELETING)


@pytest.fixture
def running() -> RunningJobs:
    return RunningJobs()


@pytest.fixture
def repository(running: RunningJobs) -> Repository:
    return Repository(running)


@pytest.fixture
def deleter(repository: Repository) -> Deleter:
    return Deleter(repository)


@pytest.fixture
def access() -> Access:
    return Access()


@pytest.fixture
def clock() -> Clock:
    return Clock()


@pytest.fixture
def service(
    repository: Repository, running: RunningJobs, deleter: Deleter, access: Access, clock: Clock
) -> DataSourceService:
    return DataSourceService(
        knowledge_bases=KnowledgeBases(KB, DELETING_KB),
        repository=repository,
        jobs=running,
        runner=deleter,
        source_access=access,
        clock=clock,
    )


def settings(bucket: str = "docs", **change: Any) -> DataSourceSettings:
    return DataSourceSettings.model_validate(
        {
            "name": "s3-docs",
            "configuration": DataSourceConfiguration.model_validate(
                {"s3Configuration": {"connectionId": "aws", "bucketName": bucket}}
            ),
        }
        | change
    )


async def test_creates_an_available_data_source_with_bedrock_defaults(
    service: DataSourceService, repository: Repository, access: Access
) -> None:
    ds = await service.create(KB.id, settings())
    assert ds.status is DataSourceStatus.AVAILABLE
    assert ds.knowledge_base_id == KB.id
    assert ds.data_deletion_policy is DataDeletionPolicy.DELETE
    assert ds.vector_ingestion.model_dump(mode="json", by_alias=True) == {
        "chunkingConfiguration": {
            "chunkingStrategy": "FIXED_SIZE",
            "fixedSizeChunkingConfiguration": {"maxTokens": 300, "overlapPercentage": 20},
        },
        "parsingConfiguration": {"parsingStrategy": "NATIVE"},
    }
    assert (ds.created_at, ds.updated_at) == (NOON, NOON)
    assert access.checked == ["docs"]
    assert list(repository.items.values()) == [ds]
    assert await service.get(KB.id, ds.id) == ds
    assert await service.list(KB.id) == [ds]


async def test_an_unreachable_bucket_is_not_stored(
    service: DataSourceService, repository: Repository
) -> None:
    with pytest.raises(InvalidInputError, match="may not list it"):
        await service.create(KB.id, settings("forbidden"))
    assert repository.items == {}


@pytest.mark.parametrize("kb_id", [new_knowledge_base_id(), DELETING_KB.id])
async def test_needs_an_active_knowledge_base(
    service: DataSourceService, kb_id: KnowledgeBaseId
) -> None:
    error = NotFoundError if kb_id != DELETING_KB.id else ConflictError
    with pytest.raises(error, match="knowledge base"):
        await service.create(kb_id, settings())


async def test_updates_replace_every_setting_but_parsing_and_chunking(
    service: DataSourceService, access: Access, clock: Clock
) -> None:
    none = VectorIngestionConfiguration.model_validate(
        {"chunkingConfiguration": {"chunkingStrategy": "NONE"}}
    )
    ds = await service.create(KB.id, settings(description="old", vector_ingestion=none))
    clock.now = NOON + timedelta(minutes=5)
    updated = await service.update(
        KB.id, ds.id, settings(name="renamed", data_deletion_policy=DataDeletionPolicy.RETAIN)
    )
    assert (updated.id, updated.created_at, updated.updated_at) == (
        ds.id,
        NOON,
        clock.now,
    )
    assert (updated.name, updated.description) == ("renamed", None)
    assert updated.vector_ingestion == none  # left out: unchanged
    assert updated.data_deletion_policy is DataDeletionPolicy.RETAIN
    assert access.checked == ["docs"]  # the location did not change
    assert await service.get(KB.id, ds.id) == updated

    assert await service.update(KB.id, ds.id, settings(vector_ingestion=none)) is not None
    with pytest.raises(InvalidInputError, match="cannot change"):
        await service.update(
            KB.id, ds.id, settings(vector_ingestion=VectorIngestionConfiguration())
        )
    assert (await service.get(KB.id, ds.id)).vector_ingestion == none


async def test_a_changed_location_is_checked_again(
    service: DataSourceService, access: Access
) -> None:
    ds = await service.create(KB.id, settings())
    with pytest.raises(InvalidInputError):
        await service.update(KB.id, ds.id, settings("forbidden"))
    assert (await service.get(KB.id, ds.id)).configuration == ds.configuration
    await service.update(KB.id, ds.id, settings("other"))
    assert access.checked == ["docs", "forbidden", "other"]


async def test_names_are_unique_within_a_knowledge_base(service: DataSourceService) -> None:
    await service.create(KB.id, settings())
    other = await service.create(KB.id, settings(name="other"))
    with pytest.raises(ConflictError):
        await service.create(KB.id, settings())
    with pytest.raises(ConflictError):
        await service.update(KB.id, other.id, settings())


async def test_deletes_in_the_background(service: DataSourceService, deleter: Deleter) -> None:
    ds = await service.create(KB.id, settings())
    deleting = await service.delete(KB.id, ds.id)
    assert deleting.status is DataSourceStatus.DELETING
    assert deleter.deleted == [ds.id]
    assert await service.list(KB.id) == []
    with pytest.raises(NotFoundError):
        await service.delete(KB.id, ds.id)


async def test_a_deletion_runs_once_and_can_be_retried(
    service: DataSourceService, deleter: Deleter, repository: Repository
) -> None:
    ds = await service.create(KB.id, settings())
    deleter.fail = True
    with pytest.raises(RuntimeError):
        await service.delete(KB.id, ds.id)
    assert repository.items[ds.id].status is DataSourceStatus.DELETE_UNSUCCESSFUL

    repository.items[ds.id] = ds.model_copy(update={"status": DataSourceStatus.DELETING})
    assert (await service.delete(KB.id, ds.id)).status is DataSourceStatus.DELETING
    assert deleter.deleted == []  # already being deleted: not started again

    repository.items[ds.id] = ds.model_copy(update={"status": DataSourceStatus.DELETE_UNSUCCESSFUL})
    deleter.fail = False
    await service.delete(KB.id, ds.id)
    assert deleter.deleted == [ds.id]


async def test_a_failed_deletion_can_retain_the_chunks_and_retry(
    service: DataSourceService, deleter: Deleter, repository: Repository
) -> None:
    ds = await service.create(KB.id, settings())
    repository.items[ds.id] = ds.model_copy(update={"status": DataSourceStatus.DELETE_UNSUCCESSFUL})
    retained = await service.update(
        KB.id, ds.id, settings(data_deletion_policy=DataDeletionPolicy.RETAIN)
    )
    assert retained.data_deletion_policy is DataDeletionPolicy.RETAIN
    assert retained.status is DataSourceStatus.DELETE_UNSUCCESSFUL
    await service.delete(KB.id, ds.id)
    assert deleter.deleted == [ds.id]


async def test_a_data_source_being_synced_cannot_move(
    service: DataSourceService, running: RunningJobs
) -> None:
    ds = await service.create(KB.id, settings())
    running.jobs[ds.id] = IngestionJob(
        id=IngestionJobId(new_data_source_id()),
        knowledge_base_id=KB.id,
        data_source_id=ds.id,
        status=IngestionJobStatus.IN_PROGRESS,
        started_at=NOON,
        updated_at=NOON,
    )
    with pytest.raises(ConflictError, match="stop the sync before moving it"):
        await service.update(KB.id, ds.id, settings("other"))
    renamed = await service.update(KB.id, ds.id, settings(name="renamed"))
    assert renamed.name == "renamed"


async def test_a_data_source_being_synced_cannot_be_deleted(
    service: DataSourceService, running: RunningJobs
) -> None:
    ds = await service.create(KB.id, settings())
    running.jobs[ds.id] = IngestionJob(
        id=IngestionJobId(new_data_source_id()),
        knowledge_base_id=KB.id,
        data_source_id=ds.id,
        status=IngestionJobStatus.IN_PROGRESS,
        started_at=NOON,
        updated_at=NOON,
    )
    with pytest.raises(ConflictError, match="stop the sync first"):
        await service.delete(KB.id, ds.id)
    del running.jobs[ds.id]
    await service.delete(KB.id, ds.id)


async def test_a_data_source_belongs_to_its_knowledge_base(
    service: DataSourceService, repository: Repository
) -> None:
    ds = await service.create(KB.id, settings())
    other_kb = knowledge_base()
    service._knowledge_bases.items.append(other_kb)  # type: ignore[attr-defined]
    for call in (
        service.get(other_kb.id, ds.id),
        service.update(other_kb.id, ds.id, settings()),
        service.delete(other_kb.id, ds.id),
    ):
        with pytest.raises(NotFoundError, match="data source"):
            await call
    with pytest.raises(NotFoundError, match="data source"):
        await service.get(KB.id, new_data_source_id())
    assert list(repository.items) == [ds.id]


async def test_a_data_source_being_deleted_cannot_change(
    service: DataSourceService, repository: Repository
) -> None:
    ds = await service.create(KB.id, settings())
    repository.items[ds.id] = ds.model_copy(update={"status": DataSourceStatus.DELETING})
    with pytest.raises(ConflictError, match="being deleted"):
        await service.update(KB.id, ds.id, settings())


async def test_an_update_racing_a_delete_is_not_found(
    service: DataSourceService, repository: Repository
) -> None:
    ds = await service.create(KB.id, settings())

    async def gone(_ds: DataSource) -> bool:
        return False

    repository.update = gone  # type: ignore[method-assign,assignment]
    with pytest.raises(NotFoundError):
        await service.update(KB.id, ds.id, settings())


@pytest.mark.parametrize(
    "s3",
    [
        {"connectionId": "aws", "bucketName": ""},
        {"connectionId": "aws", "bucketName": "Upper_Case"},
        {"connectionId": "aws", "bucketName": "docs", "inclusionPrefixes": [""]},
        {"connectionId": "aws", "bucketName": "docs", "inclusionPrefixes": ["a/", "b/"]},
        {"connectionId": "aws", "bucketName": "docs", "endpointUrl": "http://s3.local:9000"},
        {"bucketName": "docs"},
        {"connectionId": "aws", "bucket": "docs"},
    ],
)
def test_an_invalid_location_cannot_be_built(s3: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        DataSourceConfiguration.model_validate({"s3Configuration": s3})


@pytest.mark.parametrize(
    "chunking",
    [
        {"chunkingStrategy": "FIXED_SIZE", "fixedSizeChunkingConfiguration": {"maxTokens": 0}},
        {
            "chunkingStrategy": "FIXED_SIZE",
            "fixedSizeChunkingConfiguration": {"overlapPercentage": 100},
        },
        {"chunkingStrategy": "SEMANTIC"},
    ],
)
def test_an_invalid_chunking_configuration_cannot_be_built(chunking: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        VectorIngestionConfiguration.model_validate({"chunkingConfiguration": chunking})


def test_a_blank_description_is_left_out() -> None:
    assert settings(description="  ").description is None
