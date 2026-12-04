"""`IngestionJobRepository` on the app database."""

from collections.abc import Collection
from datetime import UTC, datetime
from typing import Any

import psycopg
from psycopg.types.json import Jsonb
from psycopg_pool import AsyncConnectionPool

from okb.control_plane.app_db import connection, fetch_all
from okb.core.errors import ConflictError, InternalError, NotFoundError
from okb.core.ids import DataSourceId, IngestionJobId, KnowledgeBaseId
from okb.core.model import (
    DataSourceStatus,
    IngestionJob,
    IngestionJobStatistics,
    IngestionJobStatus,
)

RUNNING = (IngestionJobStatus.STARTING, IngestionJobStatus.IN_PROGRESS, IngestionJobStatus.STOPPING)
"""As the index `ingestion_jobs_one_running` has them."""

_COLUMNS = (
    "id, knowledge_base_id, data_source_id, status, statistics, failure_reasons,"
    " started_at, updated_at"
)


class PgIngestionJobs:
    """The `ingestion_jobs` table."""

    def __init__(self, pool: AsyncConnectionPool) -> None:
        self._pool = pool

    async def insert(self, job: IngestionJob) -> None:
        async with connection(self._pool) as conn:
            # Shared lock: a deletion (`begin_delete`) cannot mark the data
            # source DELETING until this job is stored, and then sees it.
            cursor = await conn.execute(
                "SELECT status FROM data_sources WHERE id = %s FOR SHARE", (job.data_source_id,)
            )
            row = await cursor.fetchone()
            if row is None:
                raise NotFoundError(f"data source {job.data_source_id}")
            if row[0] != DataSourceStatus.AVAILABLE.value:
                raise ConflictError(f"data source {job.data_source_id} is being deleted")
            try:
                await conn.execute(
                    f"INSERT INTO ingestion_jobs ({_COLUMNS})"  # noqa: S608 (constant columns)
                    " VALUES (%s, %s, %s, %s, %s, %s, %s, %s)",
                    (
                        job.id,
                        job.knowledge_base_id,
                        job.data_source_id,
                        job.status.value,
                        *_json_columns(job),
                        job.started_at,
                        job.updated_at,
                    ),
                )
            except psycopg.errors.UniqueViolation:
                raise ConflictError(
                    f"data source {job.data_source_id} is already being synced"
                ) from None
            except psycopg.errors.ForeignKeyViolation:
                raise NotFoundError(f"data source {job.data_source_id}") from None

    async def list_running(self) -> list[IngestionJob]:
        rows = await fetch_all(
            self._pool,
            f"SELECT {_COLUMNS} FROM ingestion_jobs"  # noqa: S608 (constant columns)
            " WHERE status = ANY(%s) ORDER BY started_at",
            ([s.value for s in RUNNING],),
        )
        return [_from_row(row) for row in rows]

    async def running(self, ds_id: DataSourceId) -> IngestionJob | None:
        rows = await fetch_all(
            self._pool,
            f"SELECT {_COLUMNS} FROM ingestion_jobs"  # noqa: S608 (constant columns)
            " WHERE data_source_id = %s AND status = ANY(%s)",
            (ds_id, [s.value for s in RUNNING]),
        )
        return _from_row(rows[0]) if rows else None

    async def list(
        self, kb_id: KnowledgeBaseId, ds_id: DataSourceId, *, limit: int
    ) -> list[IngestionJob]:
        rows = await fetch_all(
            self._pool,
            f"SELECT {_COLUMNS} FROM ingestion_jobs"  # noqa: S608 (constant columns)
            " WHERE knowledge_base_id = %s AND data_source_id = %s"
            " ORDER BY started_at DESC, id DESC LIMIT %s",
            (kb_id, ds_id, limit),
        )
        return [_from_row(row) for row in rows]

    async def get(
        self, kb_id: KnowledgeBaseId, ds_id: DataSourceId, job_id: IngestionJobId
    ) -> IngestionJob | None:
        rows = await fetch_all(
            self._pool,
            f"SELECT {_COLUMNS} FROM ingestion_jobs"  # noqa: S608 (constant columns)
            " WHERE knowledge_base_id = %s AND data_source_id = %s AND id = %s",
            (kb_id, ds_id, job_id),
        )
        return _from_row(rows[0]) if rows else None

    async def update(self, job: IngestionJob) -> bool:
        async with connection(self._pool) as conn:
            cursor = await conn.execute(
                "UPDATE ingestion_jobs SET status = %s, statistics = %s, failure_reasons = %s,"
                " updated_at = %s WHERE id = %s",
                (job.status.value, *_json_columns(job), job.updated_at, job.id),
            )
            return cursor.rowcount > 0

    async def transition(
        self,
        job_id: IngestionJobId,
        from_: Collection[IngestionJobStatus],
        to: IngestionJobStatus,
        now: datetime,
    ) -> bool:
        async with connection(self._pool) as conn:
            cursor = await conn.execute(
                "UPDATE ingestion_jobs SET status = %s, updated_at = %s"
                " WHERE id = %s AND status = ANY(%s)",
                (to.value, now, job_id, [s.value for s in from_]),
            )
            return cursor.rowcount > 0


def _json_columns(job: IngestionJob) -> tuple[Jsonb, Jsonb]:
    return (
        Jsonb(job.statistics.model_dump(mode="json", by_alias=True)),
        Jsonb(job.failure_reasons),
    )


def _from_row(row: dict[str, Any]) -> IngestionJob:
    try:
        return IngestionJob(
            id=IngestionJobId(row["id"]),
            knowledge_base_id=KnowledgeBaseId(row["knowledge_base_id"]),
            data_source_id=DataSourceId(row["data_source_id"]),
            status=IngestionJobStatus(row["status"]),
            statistics=IngestionJobStatistics.model_validate(row["statistics"]),
            failure_reasons=row["failure_reasons"],
            started_at=row["started_at"].astimezone(UTC),
            updated_at=row["updated_at"].astimezone(UTC),
        )
    except (KeyError, ValueError) as e:  # ValidationError is a ValueError
        raise InternalError(f"bad ingestion_jobs row: {e}") from e
