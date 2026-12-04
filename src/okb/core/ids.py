"""Typed identifiers.

Entity ids are UUIDv7 (time-ordered). Chunk ids are deterministic so that
re-running ingestion upserts the same rows instead of duplicating them.
"""

import hashlib
import uuid
from typing import NewType

KnowledgeBaseId = NewType("KnowledgeBaseId", uuid.UUID)
"""A knowledge base."""

DataSourceId = NewType("DataSourceId", uuid.UUID)
"""A data source inside a knowledge base."""

DocumentId = NewType("DocumentId", uuid.UUID)
"""A document tracked from a data source."""

IngestionJobId = NewType("IngestionJobId", uuid.UUID)
"""One sync run of a data source."""

ChunkId = NewType("ChunkId", str)
"""Deterministic chunk id, see `derive_chunk_id`."""


def new_knowledge_base_id() -> KnowledgeBaseId:
    return KnowledgeBaseId(uuid.uuid7())


def new_data_source_id() -> DataSourceId:
    return DataSourceId(uuid.uuid7())


def new_document_id() -> DocumentId:
    return DocumentId(uuid.uuid7())


def new_ingestion_job_id() -> IngestionJobId:
    return IngestionJobId(uuid.uuid7())


def derive_chunk_id(
    kb_id: KnowledgeBaseId,
    doc_id: DocumentId,
    doc_version: str,
    config_hash: str,
    chunk_index: int,
) -> ChunkId:
    """`hash(kb_id, doc_id, doc_version, config_hash, chunk_index)`.

    The same document version, processed with the same config, always yields
    the same ids. The app database and the vector store share no transaction,
    so idempotent writes are what make retrying a failed ingestion safe.
    """
    # 128 bits is plenty and keeps ids short.
    hasher = hashlib.blake2b(digest_size=16)
    # Length-prefix every field so different splits never collide.
    for field in (
        kb_id.bytes,
        doc_id.bytes,
        doc_version.encode(),
        config_hash.encode(),
        chunk_index.to_bytes(4, "little"),
    ):
        hasher.update(len(field).to_bytes(8, "little"))
        hasher.update(field)
    return ChunkId(hasher.hexdigest())
