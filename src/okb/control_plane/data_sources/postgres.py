"""`DataSourceRepository` on the app database."""

from datetime import UTC, datetime
from typing import Any

import psycopg
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb
from psycopg_pool import AsyncConnectionPool

from okb.control_plane.app_db import connection, fetch_all
from okb.core.errors import ConflictError, InternalError, NotFoundError
from okb.core.ids import DataSourceId, KnowledgeBaseId
from okb.core.model import (
    DataDeletionPolicy,
    DataSource,
    DataSourceConfiguration,
    DataSourceStatus,
    VectorIngestionConfiguration,
)

_COLUMNS = (
    "id, knowledge_base_id, name, description, status,"
    " data_source_configuration, vector_ingestion_configuration, data_deletion_policy,"
    " created_at, updated_at"
)

_SYNCING = ("STARTING", "IN_PROGRESS", "STOPPING")
"""Ingestion job statuses of a sync not ended yet."""

_PREFIX = "coalesce(data_source_configuration #>> '{s3Configuration,inclusionPrefixes,0}', '')"

_OVERLAPPING = f"""
SELECT name, {_PREFIX} FROM data_sources
WHERE knowledge_base_id = %(kb)s AND id <> %(id)s
  AND data_source_configuration #>> '{{s3Configuration,connectionId}}' = %(connection)s
  AND data_source_configuration #>> '{{s3Configuration,bucketName}}' = %(bucket)s
  AND (starts_with({_PREFIX}, %(prefix)s) OR starts_with(%(prefix)s, {_PREFIX}))
ORDER BY created_at
LIMIT 1
"""  # noqa: S608 (constant expressions)
"""Another data source of the knowledge base whose keys overlap: one prefix
starts with the other (S3 prefixes are plain string prefixes, so `docs` covers
`docs-old/` too, and the whole bucket covers every prefix)."""


class PgDataSources:
    """The `data_sources` table."""

    def __init__(self, pool: AsyncConnectionPool) -> None:
        self._pool = pool

    async def insert(self, data_source: DataSource) -> None:
        ds = data_source
        await self._write(
            ds,
            f"INSERT INTO data_sources ({_COLUMNS})"  # noqa: S608 (constant columns)
            " VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)",
            (
                ds.id,
                ds.knowledge_base_id,
                ds.name,
                ds.description,
                ds.status.value,
                *_json_columns(ds),
                ds.data_deletion_policy.value,
                ds.created_at,
                ds.updated_at,
            ),
        )

    async def list_deleting(self) -> list[DataSource]:
        rows = await fetch_all(
            self._pool,
            f"SELECT {_COLUMNS} FROM data_sources"  # noqa: S608 (constant columns)
            " WHERE status = %s ORDER BY updated_at",
            (DataSourceStatus.DELETING.value,),
        )
        return [_from_row(row) for row in rows]

    async def list(self, kb_id: KnowledgeBaseId) -> list[DataSource]:
        rows = await fetch_all(
            self._pool,
            f"SELECT {_COLUMNS} FROM data_sources"  # noqa: S608 (constant columns)
            " WHERE knowledge_base_id = %s ORDER BY created_at, id",
            (kb_id,),
        )
        return [_from_row(row) for row in rows]

    async def get(self, kb_id: KnowledgeBaseId, ds_id: DataSourceId) -> DataSource | None:
        rows = await fetch_all(
            self._pool,
            f"SELECT {_COLUMNS} FROM data_sources"  # noqa: S608 (constant columns)
            " WHERE knowledge_base_id = %s AND id = %s",
            (kb_id, ds_id),
        )
        return _from_row(rows[0]) if rows else None

    async def update(self, data_source: DataSource) -> bool:
        ds = data_source
        return await self._write(
            ds,
            "UPDATE data_sources SET name = %s, description = %s, status = %s,"
            " data_source_configuration = %s, vector_ingestion_configuration = %s,"
            " data_deletion_policy = %s, updated_at = %s"
            " WHERE knowledge_base_id = %s AND id = %s",
            (
                ds.name,
                ds.description,
                ds.status.value,
                *_json_columns(ds),
                ds.data_deletion_policy.value,
                ds.updated_at,
                ds.knowledge_base_id,
                ds.id,
            ),
        )

    async def begin_delete(
        self, kb_id: KnowledgeBaseId, ds_id: DataSourceId, now: datetime
    ) -> tuple[DataSource, bool]:
        async with connection(self._pool) as conn:
            # Exclusive lock: a sync being stored (`PgIngestionJobs.insert`)
            # finishes first and is seen below; one stored later sees DELETING.
            cursor = conn.cursor(row_factory=dict_row)
            await cursor.execute(
                f"SELECT {_COLUMNS} FROM data_sources"  # noqa: S608 (constant columns)
                " WHERE knowledge_base_id = %s AND id = %s FOR UPDATE",
                (kb_id, ds_id),
            )
            row = await cursor.fetchone()
            if row is None:
                raise NotFoundError(f"data source {ds_id}")
            current = _from_row(row)
            if current.status is DataSourceStatus.DELETING:
                return current, False
            await cursor.execute(
                "SELECT 1 FROM ingestion_jobs WHERE data_source_id = %s AND status = ANY(%s)",
                (ds_id, list(_SYNCING)),
            )
            if await cursor.fetchone():
                raise ConflictError(f"data source {ds_id} is being synced; stop the sync first")
            await cursor.execute(
                "UPDATE data_sources SET status = %s, updated_at = %s WHERE id = %s",
                (DataSourceStatus.DELETING.value, now, ds_id),
            )
        return current.model_copy(
            update={"status": DataSourceStatus.DELETING, "updated_at": now}
        ), True

    async def set_status(
        self, ds_id: DataSourceId, status: DataSourceStatus, now: datetime
    ) -> None:
        async with connection(self._pool) as conn:
            await conn.execute(
                "UPDATE data_sources SET status = %s, updated_at = %s WHERE id = %s",
                (status.value, now, ds_id),
            )

    async def delete(self, kb_id: KnowledgeBaseId, ds_id: DataSourceId) -> bool:
        async with connection(self._pool) as conn:
            cursor = await conn.execute(
                "DELETE FROM data_sources WHERE knowledge_base_id = %s AND id = %s",
                (kb_id, ds_id),
            )
            return cursor.rowcount > 0

    async def _write(self, ds: DataSource, query: str, params: tuple[Any, ...]) -> bool:
        """Runs an insert or update; returns whether it touched a row. Refuses a
        location that overlaps another data source's of the knowledge base."""
        async with connection(self._pool) as conn:
            # One writer per knowledge base, so two overlapping data sources
            # cannot be written at once.
            await conn.execute(
                "SELECT 1 FROM knowledge_bases WHERE id = %s FOR UPDATE", (ds.knowledge_base_id,)
            )
            s3 = ds.configuration.s3_configuration
            cursor = await conn.execute(
                _OVERLAPPING,
                {
                    "kb": ds.knowledge_base_id,
                    "id": ds.id,
                    "connection": s3.connection_id,
                    "bucket": s3.bucket_name,
                    "prefix": s3.prefix,
                },
            )
            if row := await cursor.fetchone():
                name, prefix = row
                raise ConflictError(
                    f"data source {name!r} already covers s3://{s3.bucket_name}/{prefix},"
                    f" which overlaps s3://{s3.bucket_name}/{s3.prefix}"
                )
            try:
                cursor = await conn.execute(query, params)
            except psycopg.errors.UniqueViolation:
                raise ConflictError(
                    f"the knowledge base already has a data source named {ds.name!r}"
                ) from None
            except psycopg.errors.ForeignKeyViolation:
                raise NotFoundError(f"knowledge base {ds.knowledge_base_id}") from None
            return cursor.rowcount > 0


def _json_columns(ds: DataSource) -> tuple[Jsonb, Jsonb]:
    """The configuration, stored in the API's own JSON shape."""
    return (
        Jsonb(ds.configuration.model_dump(mode="json", by_alias=True)),
        Jsonb(ds.vector_ingestion.model_dump(mode="json", by_alias=True)),
    )


def _from_row(row: dict[str, Any]) -> DataSource:
    try:
        return DataSource(
            id=DataSourceId(row["id"]),
            knowledge_base_id=KnowledgeBaseId(row["knowledge_base_id"]),
            name=row["name"],
            description=row["description"],
            status=DataSourceStatus(row["status"]),
            configuration=DataSourceConfiguration.model_validate(row["data_source_configuration"]),
            vector_ingestion=VectorIngestionConfiguration.model_validate(
                row["vector_ingestion_configuration"]
            ),
            data_deletion_policy=DataDeletionPolicy(row["data_deletion_policy"]),
            # The session time zone is the database's; the API speaks UTC.
            created_at=row["created_at"].astimezone(UTC),
            updated_at=row["updated_at"].astimezone(UTC),
        )
    except (KeyError, ValueError) as e:  # ValidationError is a ValueError
        raise InternalError(f"bad data_sources row: {e}") from e
