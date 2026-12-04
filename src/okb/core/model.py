"""Control-plane entities stored in the app database.

Chunks are deliberately absent: they live only in the vector store, which is
a separate database from the app database.
"""

from datetime import datetime
from enum import StrEnum
from typing import Literal

from pydantic import Field

from okb.core.chunk import ChunkingConfiguration, FixedSizeChunkingConfiguration
from okb.core.errors import InvalidInputError
from okb.core.ids import DataSourceId, DocumentId, IngestionJobId, KnowledgeBaseId
from okb.core.parse import ParsingConfiguration
from okb.core.schema import ApiOutput


class SearchType(StrEnum):
    """Bedrock's `overrideSearchType`."""

    SEMANTIC = "SEMANTIC"
    HYBRID = "HYBRID"


class EmbeddingSnapshot(ApiOutput, frozen=True):
    """The embedding model a KB was created with, copied from the config
    catalog. At startup the server compares it with the config and refuses to
    start if the entry changed or disappeared."""

    model_id: str
    model: str
    dimensions: int


class FieldMapping(ApiOutput, frozen=True):
    """Which of the user's columns hold what, as in Bedrock's RDS field mapping.

    Bookkeeping columns okb needs besides these have fixed names.
    """

    primary_key_field: str = "id"
    """Holds the chunk id."""
    vector_field: str = "embedding"
    text_field: str = "text"
    """Holds the chunk text."""
    metadata_field: str = "metadata"
    """Holds the chunk metadata (`jsonb`), which filters run on."""


class StorageConfiguration(ApiOutput, frozen=True):
    vector_store_id: str
    """Name of a `[vector_stores.*]` entry in the config."""
    index_name: str
    """Table / index / collection name in that store, created by the user before
    the KB (okb never creates or drops it). One per KB."""
    field_mapping: FieldMapping = Field(default_factory=FieldMapping)


class KnowledgeBaseStatus(StrEnum):
    CREATING = "CREATING"
    ACTIVE = "ACTIVE"
    DELETING = "DELETING"
    FAILED = "FAILED"


NAME_MAX_LEN = 100
"""Longest knowledge base name, as in Bedrock's `CreateKnowledgeBase`."""

DESCRIPTION_MAX_LEN = 200
"""Longest knowledge base description, as in Bedrock's `CreateKnowledgeBase`."""


def validate_name(name: str) -> None:
    """Checks a name against Bedrock's pattern `([0-9a-zA-Z][_-]?){1,100}`:
    letters and digits, each optionally followed by a single `-` or `_`."""
    groups = 0
    prev_alnum = False
    for c in name:
        if c.isascii() and c.isalnum():
            groups += 1
            prev_alnum = True
        elif c in "-_" and prev_alnum:
            prev_alnum = False
        else:
            raise InvalidInputError(
                "name may contain letters and digits, each optionally followed by a single - or _"
            )
    if not 1 <= groups <= NAME_MAX_LEN:
        raise InvalidInputError(f"name must have 1 to {NAME_MAX_LEN} letters or digits")


def validate_description(description: str) -> None:
    if len(description) > DESCRIPTION_MAX_LEN:
        raise InvalidInputError(f"description must be at most {DESCRIPTION_MAX_LEN} characters")


class KnowledgeBase(ApiOutput, frozen=True):
    id: KnowledgeBaseId
    name: str
    description: str | None = None
    embedding: EmbeddingSnapshot
    """Immutable after creation."""
    storage: StorageConfiguration
    """Immutable after creation."""
    default_search_type: SearchType = SearchType.SEMANTIC
    status: KnowledgeBaseStatus
    created_at: datetime
    updated_at: datetime


class S3Configuration(ApiOutput):
    type: Literal["S3"] = "S3"
    bucket: str
    inclusion_prefixes: list[str] = Field(default_factory=list)
    """Only objects under these prefixes are ingested. Empty = whole bucket."""
    endpoint_url: str | None = None
    """For S3-compatible services (MinIO, R2). `None` = AWS."""
    region: str | None = None


type DataSourceConfiguration = S3Configuration


class DataDeletionPolicy(StrEnum):
    DELETE = "DELETE"
    """Delete the data source's chunks from the vector store."""
    RETAIN = "RETAIN"
    """Keep them."""


class DataSource(ApiOutput):
    id: DataSourceId
    knowledge_base_id: KnowledgeBaseId
    name: str
    description: str | None = None
    source: DataSourceConfiguration
    parsing: ParsingConfiguration = Field(default_factory=ParsingConfiguration)
    chunking: ChunkingConfiguration = Field(default_factory=FixedSizeChunkingConfiguration)
    data_deletion_policy: DataDeletionPolicy = DataDeletionPolicy.DELETE
    created_at: datetime
    updated_at: datetime


class DocumentStatus(StrEnum):
    """Mirrors Bedrock's document statuses."""

    STARTING = "STARTING"
    IN_PROGRESS = "IN_PROGRESS"
    INDEXED = "INDEXED"
    FAILED = "FAILED"
    DELETING = "DELETING"
    NOT_FOUND = "NOT_FOUND"


class Document(ApiOutput):
    id: DocumentId
    knowledge_base_id: KnowledgeBaseId
    data_source_id: DataSourceId
    uri: str
    """e.g. `s3://bucket/key`."""
    source_version: str | None = None
    """Version reported by the source (S3 ETag) of the content last indexed."""
    config_hash: str | None = None
    """Hash of the parsing + chunking config used for the indexed version."""
    status: DocumentStatus
    status_reason: str | None = None
    updated_at: datetime


class IngestionJobStatus(StrEnum):
    STARTING = "STARTING"
    IN_PROGRESS = "IN_PROGRESS"
    COMPLETE = "COMPLETE"
    FAILED = "FAILED"
    STOPPING = "STOPPING"
    STOPPED = "STOPPED"


class IngestionJobStatistics(ApiOutput):
    """Same fields as Bedrock's `IngestionJobStatistics`."""

    number_of_documents_scanned: int = 0
    number_of_metadata_documents_scanned: int = 0
    number_of_new_documents_indexed: int = 0
    number_of_modified_documents_indexed: int = 0
    number_of_metadata_documents_modified: int = 0
    number_of_documents_deleted: int = 0
    number_of_documents_failed: int = 0


class IngestionJob(ApiOutput):
    id: IngestionJobId
    knowledge_base_id: KnowledgeBaseId
    data_source_id: DataSourceId
    status: IngestionJobStatus
    statistics: IngestionJobStatistics = Field(default_factory=IngestionJobStatistics)
    failure_reasons: list[str] = Field(default_factory=list)
    started_at: datetime
    updated_at: datetime
