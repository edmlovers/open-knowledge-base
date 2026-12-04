"""`DocumentRepository` on the app database."""

from collections.abc import Sequence
from datetime import UTC, datetime
from typing import Any

import psycopg
from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool

from okb.control_plane.app_db import connection, fetch_all
from okb.core.errors import InternalError, NotFoundError
from okb.core.ids import (
    DataSourceId,
    DocumentId,
    IngestionJobId,
    KnowledgeBaseId,
    new_document_id,
)
from okb.core.model import Document, DocumentOutcome, DocumentStatus, IngestionJobStatistics

_COLUMNS = (
    "id, knowledge_base_id, data_source_id, uri, source_version, config_hash, status,"
    " status_reason, last_job_id, last_outcome, updated_at"
)

_UNFINISHED = [DocumentStatus.STARTING.value, DocumentStatus.IN_PROGRESS.value]


class PgDocuments:
    """The `documents` table."""

    def __init__(self, pool: AsyncConnectionPool) -> None:
        self._pool = pool

    async def track_many(
        self,
        kb_id: KnowledgeBaseId,
        ds_id: DataSourceId,
        uris: Sequence[str],
        job_id: IngestionJobId,
        now: datetime,
    ) -> list[Document]:
        if not uris:
            return []
        # The update on conflict makes RETURNING give the existing rows too.
        query = (
            f"INSERT INTO documents ({_COLUMNS})"  # noqa: S608 (constant columns)
            " SELECT id, %s, %s, uri, NULL, NULL, %s, NULL, %s, NULL, %s"
            " FROM unnest(%s::uuid[], %s::text[]) AS t (id, uri)"
            " ON CONFLICT (data_source_id, uri) DO UPDATE"
            " SET last_job_id = EXCLUDED.last_job_id, last_outcome = NULL"
            f" RETURNING {_COLUMNS}"
        )
        params = (
            kb_id,
            ds_id,
            DocumentStatus.STARTING.value,
            job_id,
            now,
            [new_document_id() for _ in uris],
            list(uris),
        )
        async with connection(self._pool) as conn:
            cursor = conn.cursor(row_factory=dict_row)
            try:
                await cursor.execute(query, params)
            except psycopg.errors.ForeignKeyViolation:
                raise NotFoundError(f"data source {ds_id}") from None
            rows = await cursor.fetchall()
        return [_from_row(row) for row in rows]

    async def start(self, doc_id: DocumentId, now: datetime) -> None:
        await self._set(
            doc_id, "status = %s, status_reason = NULL", (DocumentStatus.IN_PROGRESS.value,), now
        )

    async def mark_unchanged(self, doc_ids: Sequence[DocumentId], now: datetime) -> None:
        if not doc_ids:
            return
        async with connection(self._pool) as conn:
            await conn.execute(
                "UPDATE documents SET last_outcome = %s, updated_at = %s WHERE id = ANY(%s)",
                (DocumentOutcome.UNCHANGED.value, now, list(doc_ids)),
            )

    async def mark_indexed(
        self,
        doc_id: DocumentId,
        source_version: str,
        config_hash: str,
        outcome: DocumentOutcome,
        now: datetime,
    ) -> None:
        await self._set(
            doc_id,
            "source_version = %s, config_hash = %s, status = %s, status_reason = NULL,"
            " last_outcome = %s",
            (source_version, config_hash, DocumentStatus.INDEXED.value, outcome.value),
            now,
        )

    async def mark_failed(self, doc_id: DocumentId, reason: str, now: datetime) -> None:
        await self._set(
            doc_id,
            "status = %s, status_reason = %s, last_outcome = %s",
            (DocumentStatus.FAILED.value, reason, DocumentOutcome.FAILED.value),
            now,
        )

    async def _set(
        self, doc_id: DocumentId, assignments: str, params: tuple[Any, ...], now: datetime
    ) -> None:
        async with connection(self._pool) as conn:
            await conn.execute(
                f"UPDATE documents SET {assignments}, updated_at = %s WHERE id = %s",  # noqa: S608 (constant assignments)
                (*params, now, doc_id),
            )

    async def settle(self, job_id: IngestionJobId, reason: str, now: datetime) -> int:
        async with connection(self._pool) as conn:
            cursor = await conn.execute(
                "UPDATE documents SET status = %s, status_reason = %s, last_outcome = %s,"
                " updated_at = %s WHERE last_job_id = %s AND status = ANY(%s)",
                (
                    DocumentStatus.FAILED.value,
                    reason,
                    DocumentOutcome.FAILED.value,
                    now,
                    job_id,
                    _UNFINISHED,
                ),
            )
            return cursor.rowcount

    async def statistics(self, job_id: IngestionJobId) -> IngestionJobStatistics:
        rows = await fetch_all(
            self._pool,
            "SELECT last_outcome, count(*) AS n FROM documents"
            " WHERE last_job_id = %s AND last_outcome IS NOT NULL GROUP BY last_outcome",
            (job_id,),
        )
        counts = {DocumentOutcome(row["last_outcome"]): int(row["n"]) for row in rows}
        return IngestionJobStatistics(
            number_of_documents_scanned=sum(counts.values()),
            number_of_new_documents_indexed=counts.get(DocumentOutcome.NEW, 0),
            number_of_modified_documents_indexed=counts.get(DocumentOutcome.MODIFIED, 0),
            number_of_documents_failed=counts.get(DocumentOutcome.FAILED, 0),
        )

    async def unseen(
        self, ds_id: DataSourceId, job_id: IngestionJobId, *, limit: int
    ) -> list[Document]:
        rows = await fetch_all(
            self._pool,
            f"SELECT {_COLUMNS} FROM documents"  # noqa: S608 (constant columns)
            " WHERE data_source_id = %s AND last_job_id IS DISTINCT FROM %s"
            " ORDER BY uri LIMIT %s",
            (ds_id, job_id, limit),
        )
        return [_from_row(row) for row in rows]

    async def pending(
        self, job_id: IngestionJobId, *, after: DocumentId | None, limit: int
    ) -> list[Document]:
        rows = await fetch_all(
            self._pool,
            f"SELECT {_COLUMNS} FROM documents"  # noqa: S608 (constant columns)
            " WHERE last_job_id = %s AND last_outcome IS NULL"
            " AND (%s::uuid IS NULL OR id > %s) ORDER BY id LIMIT %s",
            (job_id, after, after, limit),
        )
        return [_from_row(row) for row in rows]

    async def get_many(self, ds_id: DataSourceId, doc_ids: Sequence[DocumentId]) -> list[Document]:
        rows = await fetch_all(
            self._pool,
            f"SELECT {_COLUMNS} FROM documents"  # noqa: S608 (constant columns)
            " WHERE data_source_id = %s AND id = ANY(%s)",
            (ds_id, list(doc_ids)),
        )
        return [_from_row(row) for row in rows]

    async def delete(self, doc_id: DocumentId) -> None:
        async with connection(self._pool) as conn:
            await conn.execute("DELETE FROM documents WHERE id = %s", (doc_id,))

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
            last_job_id=row["last_job_id"],
            last_outcome=row["last_outcome"],
            updated_at=row["updated_at"].astimezone(UTC),
        )
    except (KeyError, ValueError) as e:  # ValidationError is a ValueError
        raise InternalError(f"bad documents row: {e}") from e
