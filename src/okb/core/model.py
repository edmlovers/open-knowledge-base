"""Control-plane entities stored in the app database.

Chunks are deliberately absent: they live only in the vector store, which is
a separate database from the app database.
"""

import re
from datetime import datetime
from enum import StrEnum
from typing import Annotated

from pydantic import AfterValidator, BeforeValidator, Field, StringConstraints

from okb.core.chunk import ChunkingConfiguration, FixedSizeChunkingConfiguration
from okb.core.ids import DataSourceId, DocumentId, IngestionJobId, KnowledgeBaseId
from okb.core.parse import ParsingConfiguration
from okb.core.schema import ApiModel, ApiOutput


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


def _blank_to_none(value: object) -> object:
    return None if isinstance(value, str) and not value.strip() else value


_NAME_PATTERN = r"^([0-9a-zA-Z][_-]?){1,100}$"

type KnowledgeBaseName = Annotated[
    str,
    StringConstraints(pattern=_NAME_PATTERN),
    Field(
        description="Letters and digits, each optionally followed by a single `-` or `_`; "
        "up to 100 letters and digits. Unique within the instance."
    ),
]
"""As in Bedrock's `CreateKnowledgeBase`."""

type Description = Annotated[
    Annotated[str, StringConstraints(max_length=200)] | None,
    BeforeValidator(_blank_to_none),
    Field(description="Up to 200 characters. A blank description is no description."),
]
"""As in Bedrock's `CreateKnowledgeBase` and `CreateDataSource`."""


class KnowledgeBase(ApiOutput, frozen=True):
    id: KnowledgeBaseId
    name: KnowledgeBaseName
    description: Description = None
    embedding: EmbeddingSnapshot
    """Immutable after creation."""
    storage: StorageConfiguration
    """Immutable after creation."""
    default_search_type: SearchType = SearchType.SEMANTIC
    status: KnowledgeBaseStatus
    created_at: datetime
    updated_at: datetime


_BUCKET_NAME = re.compile(r"[a-z0-9][a-z0-9.-]{1,61}[a-z0-9]")


def _check_bucket_name(value: str) -> str:
    if not value:
        raise ValueError("enter the bucket name")
    if not _BUCKET_NAME.fullmatch(value):
        raise ValueError("use 3 to 63 lowercase letters, digits, `.` and `-`, as S3 requires")
    return value


type BucketName = Annotated[
    str,
    AfterValidator(_check_bucket_name),
    Field(description="3 to 63 lowercase letters, digits, `.` and `-`, as S3 requires."),
]

type S3Prefix = Annotated[str, StringConstraints(min_length=1, max_length=1024)]


class S3Configuration(ApiModel, frozen=True):
    """Where the documents are. The connection, declared by the admin in the
    config file, holds the endpoint and credentials; nothing secret is stored
    with the data source."""

    connection_id: str = Field(
        description="Where the bucket is: an id from `GET /v1/s3-connections`."
    )
    bucket_name: BucketName
    inclusion_prefixes: list[S3Prefix] = Field(
        default_factory=list,
        max_length=1,
        description="At most one: only objects whose keys start with it are ingested. "
        "Empty: the whole bucket. A list, as in Bedrock.",
    )

    @property
    def prefix(self) -> str:
        """The keys the data source covers start with this; `""`: every key."""
        return self.inclusion_prefixes[0] if self.inclusion_prefixes else ""


class DataSourceType(StrEnum):
    S3 = "S3"


class DataSourceConfiguration(ApiModel, frozen=True):
    """Mirrors Bedrock's `dataSourceConfiguration`. v1 knows only S3."""

    type: DataSourceType = DataSourceType.S3
    s3_configuration: S3Configuration


class VectorIngestionConfiguration(ApiModel, frozen=True):
    """Mirrors Bedrock's `vectorIngestionConfiguration`. Changing it makes the
    next sync re-index every document of the data source."""

    chunking_configuration: ChunkingConfiguration = Field(
        default_factory=FixedSizeChunkingConfiguration,
        description="Defaults to fixed-size chunks of 300 tokens with 20% overlap.",
    )
    parsing_configuration: ParsingConfiguration = Field(default_factory=ParsingConfiguration)


class DataDeletionPolicy(StrEnum):
    """What happens to a data source's chunks when it is deleted."""

    DELETE = "DELETE"
    """Delete them from the vector store."""
    RETAIN = "RETAIN"
    """Keep them."""


class DataSourceStatus(StrEnum):
    """Bedrock's data source statuses."""

    AVAILABLE = "AVAILABLE"
    DELETING = "DELETING"
    DELETE_UNSUCCESSFUL = "DELETE_UNSUCCESSFUL"


type DataSourceName = Annotated[
    str,
    StringConstraints(pattern=_NAME_PATTERN),
    Field(
        description="Letters and digits, each optionally followed by a single `-` or `_`; "
        "up to 100 letters and digits. Unique within the knowledge base."
    ),
]
"""As in Bedrock's `CreateDataSource`."""


class DataSource(ApiOutput, frozen=True):
    id: DataSourceId
    knowledge_base_id: KnowledgeBaseId
    name: DataSourceName
    description: Description = None
    status: DataSourceStatus
    configuration: DataSourceConfiguration
    vector_ingestion: VectorIngestionConfiguration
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


class DocumentOutcome(StrEnum):
    """What a sync did with a document; job statistics count these."""

    NEW = "NEW"
    MODIFIED = "MODIFIED"
    UNCHANGED = "UNCHANGED"
    FAILED = "FAILED"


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
    last_job_id: IngestionJobId | None = None
    """The last sync that found the document in the source."""
    last_outcome: DocumentOutcome | None = None
    """What that sync did with it; `None` while it works on it."""
    updated_at: datetime

    def is_current(self, source_version: str, config_hash: str) -> bool:
        """Whether its chunks were made from this content with this configuration."""
        return (
            self.status is DocumentStatus.INDEXED
            and self.source_version == source_version
            and self.config_hash == config_hash
        )

    @property
    def stored_version(self) -> str | None:
        """The `document_version` its chunks carry, if it was ever indexed."""
        if self.source_version is None or self.config_hash is None:
            return None
        return stored_version(self.source_version, self.config_hash)


def stored_version(source_version: str, config_hash: str) -> str:
    """The `document_version` written with each chunk: what the chunks were
    made from. Chunks of any other version of a document are stale."""
    return f"{source_version}:{config_hash}"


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
