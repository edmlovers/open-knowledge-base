"""The vector store abstraction.

Each knowledge base owns one index (table / collection) in one store, shared
by all of its data sources. Chunks carry everything `Retrieve` needs, so the
query path never reads chunk data from the app database.
"""

from dataclasses import dataclass
from typing import Any, Protocol

from okb.core.filter import FilterOp, RetrievalFilter
from okb.core.ids import ChunkId, DataSourceId, DocumentId, KnowledgeBaseId
from okb.core.model import FieldMapping, SearchType

__all__ = ["SearchType"]


@dataclass(frozen=True, slots=True)
class VectorStoreCapabilities:
    """What a store can do. Requests that need more fail with a clear error
    instead of silently degrading."""

    hybrid_search: bool
    filter_ops: frozenset[FilterOp]


@dataclass(frozen=True, slots=True)
class IndexRef:
    """Where a knowledge base's chunks live inside a store."""

    knowledge_base_id: KnowledgeBaseId
    index_name: str
    field_mapping: FieldMapping


@dataclass(frozen=True, slots=True)
class IndexSpec:
    index: IndexRef
    dimensions: int


@dataclass(frozen=True, slots=True)
class ChunkRecord:
    """One chunk as written to the store."""

    id: ChunkId
    document_id: DocumentId
    data_source_id: DataSourceId
    document_version: str
    """Source version + config hash of the document this chunk came from.
    Used to delete the previous version after the new one is committed."""
    source_uri: str
    text: str
    embedding: list[float]
    metadata: dict[str, Any]
    """User metadata (from `.metadata.json`) plus page number etc."""


@dataclass(frozen=True, slots=True)
class VectorQuery:
    embedding: list[float]
    text: str
    """Raw query text, used by the keyword side of hybrid search."""
    search_type: SearchType
    filter: RetrievalFilter | None
    limit: int


@dataclass(frozen=True, slots=True)
class ScoredChunk:
    id: ChunkId
    document_id: DocumentId
    data_source_id: DataSourceId
    source_uri: str
    text: str
    metadata: dict[str, Any]
    score: float


@dataclass(frozen=True, slots=True)
class DeleteDocument:
    """Every chunk of a document whose version is not `keep_version`
    (`None` deletes all of the document's chunks)."""

    document_id: DocumentId
    keep_version: str | None = None


@dataclass(frozen=True, slots=True)
class DeleteDataSource:
    """Every chunk of a data source."""

    data_source_id: DataSourceId


type DeleteSelector = DeleteDocument | DeleteDataSource


@dataclass(frozen=True, slots=True)
class StoredDocumentVersion:
    """A document version present in the store, for reconciliation."""

    document_id: DocumentId
    document_version: str


class VectorStore(Protocol):
    @property
    def capabilities(self) -> VectorStoreCapabilities: ...

    async def check_index(self, spec: IndexSpec) -> str:
        """Checks that the user-created index exists and fits the spec (vector
        size, mapped fields, the columns okb needs, a vector index). okb never
        creates or drops indexes itself: users create them beforehand, as with
        Bedrock's own vector stores.

        Returns the index's canonical name (for pgvector, `schema.table`): two
        spellings of one index give the same name, so it is what a knowledge
        base stores.
        """
        ...

    async def upsert(self, index: IndexRef, chunks: list[ChunkRecord]) -> None:
        """Inserts or replaces chunks by id. Must be idempotent."""
        ...

    async def delete(self, index: IndexRef, selector: DeleteSelector) -> int:
        """Returns the number of chunks deleted."""
        ...

    async def query(self, index: IndexRef, query: VectorQuery) -> list[ScoredChunk]: ...

    async def document_versions(
        self,
        index: IndexRef,
        data_source_id: DataSourceId,
        *,
        after: DocumentId | None = None,
        limit: int = 1000,
    ) -> list[StoredDocumentVersion]:
        """The document versions stored for a data source, by document id,
        starting after `after`: at most `limit` documents, each with all its
        versions."""
        ...
