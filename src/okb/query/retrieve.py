"""Bedrock Agent Runtime's `Retrieve`: embed the query, search the knowledge
base's index, and answer in Bedrock's response shape.

Only the vector store is read for chunks. A knowledge base's configuration
comes from the app database once, then from memory: what `Retrieve` uses of it
(embedding model, store, table, field mapping) never changes after creation.
"""

from collections.abc import Mapping
from enum import StrEnum
from typing import Annotated

from pydantic import Field, JsonValue, StringConstraints

from okb.core.embedding import EmbeddingProvider, InputType
from okb.core.errors import ConfigError, InvalidInputError, NotFoundError, ProviderError
from okb.core.filter import RetrievalFilter, filter_ops
from okb.core.ids import KnowledgeBaseId
from okb.core.model import KnowledgeBase, SearchType
from okb.core.repository import KnowledgeBaseRepository
from okb.core.schema import ApiModel, ApiOutput
from okb.core.vector import (
    IndexRef,
    ScoredChunk,
    VectorQuery,
    VectorStore,
    VectorStoreCapabilities,
)

DEFAULT_NUMBER_OF_RESULTS = 5
MAX_NUMBER_OF_RESULTS = 100
MAX_QUERY_LENGTH = 20_000
"""Bedrock's limits for `numberOfResults` and `retrievalQuery.text`."""

SOURCE_URI_KEY = "x-amz-bedrock-kb-source-uri"
CHUNK_ID_KEY = "x-amz-bedrock-kb-chunk-id"
DATA_SOURCE_ID_KEY = "x-amz-bedrock-kb-data-source-id"
"""System metadata Bedrock adds to every result."""


# ------------------------------------------------------------------ request --


class QueryType(StrEnum):
    TEXT = "TEXT"


class KnowledgeBaseQuery(ApiModel):
    text: Annotated[str, StringConstraints(max_length=MAX_QUERY_LENGTH, pattern=r"\S")]
    """Not blank."""
    type: QueryType = QueryType.TEXT
    """Bedrock also takes images; okb only text."""


class VectorSearchConfiguration(ApiModel):
    number_of_results: int = Field(
        default=DEFAULT_NUMBER_OF_RESULTS, ge=1, le=MAX_NUMBER_OF_RESULTS
    )
    filter: RetrievalFilter | None = None
    """Only chunks whose metadata matches."""
    override_search_type: SearchType | None = Field(
        default=None,
        description="`SEMANTIC` or `HYBRID` (vector and keyword search fused with "
        "Reciprocal Rank Fusion). Defaults to the knowledge base's default search type.",
    )


class RetrievalConfiguration(ApiModel):
    vector_search_configuration: VectorSearchConfiguration = Field(
        default_factory=VectorSearchConfiguration
    )


class RetrieveRequest(ApiModel):
    """The body of Bedrock's `Retrieve`. Fields okb does not support yet are
    rejected rather than ignored."""

    retrieval_query: KnowledgeBaseQuery
    retrieval_configuration: RetrievalConfiguration = Field(default_factory=RetrievalConfiguration)


# ----------------------------------------------------------------- response --


class ContentType(StrEnum):
    TEXT = "TEXT"


class RetrievalResultContent(ApiOutput):
    text: str
    type: ContentType = ContentType.TEXT


class S3Location(ApiOutput):
    uri: str


class LocationType(StrEnum):
    S3 = "S3"


class RetrievalResultLocation(ApiOutput):
    type: LocationType = LocationType.S3
    s3_location: S3Location


class RetrievalResult(ApiOutput):
    content: RetrievalResultContent
    location: RetrievalResultLocation
    metadata: dict[str, JsonValue]
    score: float


class RetrieveResponse(ApiOutput):
    retrieval_results: list[RetrievalResult]


def retrieval_result(chunk: ScoredChunk) -> RetrievalResult:
    return RetrievalResult(
        content=RetrievalResultContent(text=chunk.text),
        location=RetrievalResultLocation(s3_location=S3Location(uri=chunk.source_uri)),
        metadata={
            **chunk.metadata,
            SOURCE_URI_KEY: chunk.source_uri,
            CHUNK_ID_KEY: chunk.id,
            DATA_SOURCE_ID_KEY: str(chunk.data_source_id),
        },
        score=chunk.score,
    )


# ------------------------------------------------------------------ service --


def check_filter(f: RetrievalFilter, capabilities: VectorStoreCapabilities) -> None:
    """Fails with `InvalidInputError` if the store cannot run every operator of
    the filter: a filter is never ignored."""
    missing = sorted(op.value for op in set(filter_ops(f)) - capabilities.filter_ops)
    if missing:
        raise InvalidInputError(
            f"the knowledge base's vector store does not support the filter "
            f"operator{'s' if len(missing) > 1 else ''} {', '.join(missing)}"
        )


class RetrieveService:
    """`embedders` and `vector_stores` hold the adapters by catalog id."""

    def __init__(
        self,
        *,
        knowledge_bases: KnowledgeBaseRepository,
        embedders: Mapping[str, EmbeddingProvider],
        vector_stores: Mapping[str, VectorStore],
    ) -> None:
        self._knowledge_bases = knowledge_bases
        self._embedders = embedders
        self._vector_stores = vector_stores
        self._cache: dict[KnowledgeBaseId, KnowledgeBase] = {}

    async def retrieve(self, kb_id: KnowledgeBaseId, request: RetrieveRequest) -> RetrieveResponse:
        kb = await self._knowledge_base(kb_id)
        embedder = self._embedders.get(kb.embedding.model_id)
        if embedder is None:
            raise ConfigError(
                f"embedding model {kb.embedding.model_id!r} cannot be used by this server"
            )
        store = self._vector_stores.get(kb.storage.vector_store_id)
        if store is None:
            raise ConfigError(f"vector store {kb.storage.vector_store_id!r} is not configured")

        # Checked before the embedding call, which costs money.
        search = request.retrieval_configuration.vector_search_configuration
        search_type = search.override_search_type or kb.default_search_type
        if search_type is SearchType.HYBRID and not store.capabilities.hybrid_search:
            raise InvalidInputError(
                "the knowledge base's vector store does not support hybrid search; "
                "use overrideSearchType SEMANTIC"
            )
        if search.filter is not None:
            check_filter(search.filter, store.capabilities)

        text = request.retrieval_query.text
        [embedding] = await embedder.embed(InputType.QUERY, [text])
        if len(embedding) != kb.embedding.dimensions:
            raise ProviderError(
                f"embedding model {kb.embedding.model_id!r} returned {len(embedding)} "
                f"dimensions, expected {kb.embedding.dimensions}",
                retryable=False,
            )
        chunks = await store.query(
            IndexRef(
                knowledge_base_id=kb.id,
                index_name=kb.storage.index_name,
                field_mapping=kb.storage.field_mapping,
            ),
            VectorQuery(
                embedding=embedding,
                text=text,
                search_type=search_type,
                filter=search.filter,
                limit=search.number_of_results,
            ),
        )
        return RetrieveResponse(retrieval_results=[retrieval_result(c) for c in chunks])

    async def _knowledge_base(self, kb_id: KnowledgeBaseId) -> KnowledgeBase:
        kb = self._cache.get(kb_id)
        if kb is None:
            kb = await self._knowledge_bases.get(kb_id)
            if kb is None:
                raise NotFoundError(f"knowledge base {kb_id} not found")
            self._cache[kb_id] = kb
        return kb
