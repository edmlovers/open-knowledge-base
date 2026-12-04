"""`KnowledgeBaseRepository` on the app database."""

import builtins
from datetime import UTC
from typing import Any

import psycopg
from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool

from okb.control_plane.app_db import storage_error
from okb.core.errors import ConflictError, InternalError
from okb.core.ids import KnowledgeBaseId
from okb.core.model import (
    EmbeddingSnapshot,
    FieldMapping,
    KnowledgeBase,
    KnowledgeBaseStatus,
    SearchType,
    StorageConfiguration,
)

_COLUMNS = (
    "id, name, description,"
    " embedding_model_id, embedding_model, embedding_dimensions,"
    " vector_store_id, index_name,"
    " primary_key_field, vector_field, text_field, metadata_field,"
    " default_search_type, status, created_at, updated_at"
)


type _Row = dict[str, Any]


class PgKnowledgeBases:
    """The `knowledge_bases` table."""

    def __init__(self, pool: AsyncConnectionPool) -> None:
        self._pool = pool

    async def insert(self, kb: KnowledgeBase) -> None:
        fields = kb.storage.field_mapping
        try:
            async with self._pool.connection() as conn:
                await conn.execute(
                    f"INSERT INTO knowledge_bases ({_COLUMNS})"  # noqa: S608 (constant columns)
                    " VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)",
                    (
                        kb.id,
                        kb.name,
                        kb.description,
                        kb.embedding.model_id,
                        kb.embedding.model,
                        kb.embedding.dimensions,
                        kb.storage.vector_store_id,
                        kb.storage.index_name,
                        fields.primary_key_field,
                        fields.vector_field,
                        fields.text_field,
                        fields.metadata_field,
                        kb.default_search_type.value,
                        kb.status.value,
                        kb.created_at,
                        kb.updated_at,
                    ),
                )
        except psycopg.errors.UniqueViolation as e:
            if e.diag.constraint_name == "knowledge_bases_name_key":
                raise ConflictError(f"a knowledge base named {kb.name!r} already exists") from None
            raise ConflictError(
                f"table {kb.storage.index_name!r} is already used by another knowledge base"
            ) from None
        except psycopg.Error as e:
            raise storage_error(e) from e

    async def list(self) -> list[KnowledgeBase]:
        rows = await self._fetch(
            f"SELECT {_COLUMNS} FROM knowledge_bases"  # noqa: S608 (constant columns)
            " ORDER BY created_at DESC, id DESC",
            (),
        )
        return [_from_row(row) for row in rows]

    async def get(self, kb_id: KnowledgeBaseId) -> KnowledgeBase | None:
        rows = await self._fetch(
            f"SELECT {_COLUMNS} FROM knowledge_bases WHERE id = %s",  # noqa: S608
            (kb_id,),
        )
        return _from_row(rows[0]) if rows else None

    async def _fetch(self, query: str, params: tuple[Any, ...]) -> builtins.list[_Row]:
        try:
            async with self._pool.connection() as conn:
                cursor = conn.cursor(row_factory=dict_row)
                await cursor.execute(query, params)
                return await cursor.fetchall()
        except psycopg.Error as e:
            raise storage_error(e) from e


def _from_row(row: _Row) -> KnowledgeBase:
    try:
        return KnowledgeBase(
            id=KnowledgeBaseId(row["id"]),
            name=row["name"],
            description=row["description"],
            embedding=EmbeddingSnapshot(
                model_id=row["embedding_model_id"],
                model=row["embedding_model"],
                dimensions=row["embedding_dimensions"],
            ),
            storage=StorageConfiguration(
                vector_store_id=row["vector_store_id"],
                index_name=row["index_name"],
                field_mapping=FieldMapping(
                    primary_key_field=row["primary_key_field"],
                    vector_field=row["vector_field"],
                    text_field=row["text_field"],
                    metadata_field=row["metadata_field"],
                ),
            ),
            default_search_type=SearchType(row["default_search_type"]),
            status=KnowledgeBaseStatus(row["status"]),
            # The session time zone is the database's; the API speaks UTC.
            created_at=row["created_at"].astimezone(UTC),
            updated_at=row["updated_at"].astimezone(UTC),
        )
    except (KeyError, ValueError) as e:
        raise InternalError(f"bad knowledge_bases row: {e}") from e
