"""`DataSourceRepository` on the app database."""

import builtins
from datetime import UTC
from typing import Any

import psycopg
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb
from psycopg_pool import AsyncConnectionPool

from okb.control_plane.app_db import storage_error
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

type _Row = dict[str, Any]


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

    async def list(self, kb_id: KnowledgeBaseId) -> list[DataSource]:
        rows = await self._fetch(
            f"SELECT {_COLUMNS} FROM data_sources"  # noqa: S608 (constant columns)
            " WHERE knowledge_base_id = %s ORDER BY created_at, id",
            (kb_id,),
        )
        return [_from_row(row) for row in rows]

    async def get(self, kb_id: KnowledgeBaseId, ds_id: DataSourceId) -> DataSource | None:
        rows = await self._fetch(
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

    async def delete(self, kb_id: KnowledgeBaseId, ds_id: DataSourceId) -> bool:
        try:
            async with self._pool.connection() as conn:
                cursor = await conn.execute(
                    "DELETE FROM data_sources WHERE knowledge_base_id = %s AND id = %s",
                    (kb_id, ds_id),
                )
                return cursor.rowcount > 0
        except psycopg.Error as e:
            raise storage_error(e) from e

    async def _write(self, ds: DataSource, query: str, params: tuple[Any, ...]) -> bool:
        """Runs an insert or update; returns whether it touched a row."""
        try:
            async with self._pool.connection() as conn:
                cursor = await conn.execute(query, params)
                return cursor.rowcount > 0
        except psycopg.errors.UniqueViolation:
            raise ConflictError(
                f"the knowledge base already has a data source named {ds.name!r}"
            ) from None
        except psycopg.errors.ForeignKeyViolation:
            raise NotFoundError(f"knowledge base {ds.knowledge_base_id}") from None
        except psycopg.Error as e:
            raise storage_error(e) from e

    async def _fetch(self, query: str, params: tuple[Any, ...]) -> builtins.list[_Row]:
        try:
            async with self._pool.connection() as conn:
                cursor = conn.cursor(row_factory=dict_row)
                await cursor.execute(query, params)
                return await cursor.fetchall()
        except psycopg.Error as e:
            raise storage_error(e) from e


def _json_columns(ds: DataSource) -> tuple[Jsonb, Jsonb]:
    """The configuration, stored in the API's own JSON shape."""
    return (
        Jsonb(ds.configuration.model_dump(mode="json", by_alias=True)),
        Jsonb(ds.vector_ingestion.model_dump(mode="json", by_alias=True)),
    )


def _from_row(row: _Row) -> DataSource:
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
