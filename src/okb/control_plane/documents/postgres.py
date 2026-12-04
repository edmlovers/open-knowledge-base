"""`DocumentRepository` on the app database."""

from datetime import UTC, datetime
from typing import Any

import psycopg
from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool

from okb.control_plane.app_db import connection, fetch_all
from okb.core.errors import InternalError, NotFoundError
from okb.core.ids import DataSourceId, DocumentId, KnowledgeBaseId, new_document_id
from okb.core.model import Document, DocumentStatus

_COLUMNS = (
    "id, knowledge_base_id, data_source_id, uri, source_version, config_hash, status,"
    " status_reason, updated_at"
)


class PgDocuments:
    """The `documents` table."""

    def __init__(self, pool: AsyncConnectionPool) -> None:
        self._pool = pool

    async def track(
        self, kb_id: KnowledgeBaseId, ds_id: DataSourceId, uri: str, now: datetime
    ) -> Document:
        # The no-op update makes RETURNING give the existing row too.
        query = (
            f"INSERT INTO documents ({_COLUMNS})"  # noqa: S608 (constant columns)
            " VALUES (%s, %s, %s, %s, NULL, NULL, %s, NULL, %s)"
            " ON CONFLICT (data_source_id, uri) DO UPDATE SET uri = EXCLUDED.uri"
            f" RETURNING {_COLUMNS}"
        )
        params = (new_document_id(), kb_id, ds_id, uri, DocumentStatus.STARTING.value, now)
        async with connection(self._pool) as conn:
            cursor = conn.cursor(row_factory=dict_row)
            try:
                await cursor.execute(query, params)
            except psycopg.errors.ForeignKeyViolation:
                raise NotFoundError(f"data source {ds_id}") from None
            row = await cursor.fetchone()
        if row is None:  # RETURNING always gives the row
            raise InternalError("tracking a document returned nothing")
        return _from_row(row)

    async def set_status(
        self, doc_id: DocumentId, status: DocumentStatus, reason: str | None, now: datetime
    ) -> None:
        async with connection(self._pool) as conn:
            await conn.execute(
                "UPDATE documents SET status = %s, status_reason = %s, updated_at = %s"
                " WHERE id = %s",
                (status.value, reason, now, doc_id),
            )

    async def mark_indexed(
        self, doc_id: DocumentId, source_version: str, config_hash: str, now: datetime
    ) -> None:
        async with connection(self._pool) as conn:
            await conn.execute(
                "UPDATE documents SET source_version = %s, config_hash = %s, status = %s,"
                " status_reason = NULL, updated_at = %s WHERE id = %s",
                (source_version, config_hash, DocumentStatus.INDEXED.value, now, doc_id),
            )

    async def list(
        self,
        kb_id: KnowledgeBaseId,
        ds_id: DataSourceId,
        *,
        limit: int,
        after_uri: str | None,
    ) -> list[Document]:
        rows = await fetch_all(
            self._pool,
            f"SELECT {_COLUMNS} FROM documents"  # noqa: S608 (constant columns)
            " WHERE knowledge_base_id = %s AND data_source_id = %s"
            " AND (%s::text IS NULL OR uri > %s) ORDER BY uri LIMIT %s",
            (kb_id, ds_id, after_uri, after_uri, limit),
        )
        return [_from_row(row) for row in rows]


def _from_row(row: dict[str, Any]) -> Document:
    try:
        return Document(
            id=DocumentId(row["id"]),
            knowledge_base_id=KnowledgeBaseId(row["knowledge_base_id"]),
            data_source_id=DataSourceId(row["data_source_id"]),
            uri=row["uri"],
            source_version=row["source_version"],
            config_hash=row["config_hash"],
            status=DocumentStatus(row["status"]),
            status_reason=row["status_reason"],
            updated_at=row["updated_at"].astimezone(UTC),
        )
    except (KeyError, ValueError) as e:  # ValidationError is a ValueError
        raise InternalError(f"bad documents row: {e}") from e
