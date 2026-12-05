from collections.abc import Sequence
from datetime import UTC, datetime
from typing import Any

import pytest

from okb.core.embedding import InputType
from okb.core.errors import ConfigError, InvalidInputError, NotFoundError, ProviderError
from okb.core.filter import FilterOp, retrieval_filter_adapter
from okb.core.ids import (
    ChunkId,
    KnowledgeBaseId,
    new_data_source_id,
    new_document_id,
    new_knowledge_base_id,
)
from okb.core.model import (
    EmbeddingSnapshot,
    KnowledgeBase,
    KnowledgeBaseStatus,
    SearchType,
    StorageConfiguration,
)
from okb.core.vector import IndexRef, ScoredChunk, VectorQuery, VectorStoreCapabilities
from okb.query.retrieve import RetrieveRequest, RetrieveService

NOW = datetime(2026, 12, 5, tzinfo=UTC)

KB = KnowledgeBase(
    id=new_knowledge_base_id(),
    name="kb",
    embedding=EmbeddingSnapshot(model_id="small", model="m", dimensions=2),
    storage=StorageConfiguration(vector_store_id="main", index_name="docs"),
    status=KnowledgeBaseStatus.ACTIVE,
    created_at=NOW,
    updated_at=NOW,
)

DS = new_data_source_id()

CHUNK = ScoredChunk(
    id=ChunkId("ab" * 16),
    document_id=new_document_id(),
    data_source_id=DS,
    source_uri="s3://bucket/docs/a.txt",
    text="hello",
    metadata={"x-amz-bedrock-kb-document-page-number": 3, "team": "search"},
    score=0.75,
)


class Repository:
    def __init__(self, *kbs: KnowledgeBase) -> None:
        self.kbs = {kb.id: kb for kb in kbs}
        self.reads = 0

    async def get(self, kb_id: KnowledgeBaseId) -> KnowledgeBase | None:
        self.reads += 1
        return self.kbs.get(kb_id)


class Embedder:
    def __init__(self, vector: list[float]) -> None:
        self.vector = vector
        self.calls: list[tuple[InputType, list[str]]] = []

    async def embed(self, input_type: InputType, texts: Sequence[str]) -> list[list[float]]:
        self.calls.append((input_type, list(texts)))
        return [self.vector for _ in texts]


class Store:
    def __init__(
        self, filter_ops: frozenset[FilterOp] = frozenset(FilterOp), *, hybrid: bool = True
    ) -> None:
        self.queries: list[tuple[IndexRef, VectorQuery]] = []
        self.capabilities = VectorStoreCapabilities(hybrid_search=hybrid, filter_ops=filter_ops)

    async def query(self, index: IndexRef, query: VectorQuery) -> list[ScoredChunk]:
        self.queries.append((index, query))
        return [CHUNK]


def service(
    repository: Repository, embedder: Embedder, store: Store | None = None
) -> RetrieveService:
    return RetrieveService(
        knowledge_bases=repository,  # type: ignore[arg-type]
        embedders={"small": embedder},
        vector_stores={"main": store or Store()},  # type: ignore[dict-item]
    )


def request(**configuration: Any) -> RetrieveRequest:
    body: dict[str, Any] = {"retrievalQuery": {"text": "what is okb?"}}
    if configuration:
        body["retrievalConfiguration"] = {"vectorSearchConfiguration": configuration}
    return RetrieveRequest.model_validate(body)


async def test_embeds_the_query_and_answers_in_bedrock_shape() -> None:
    embedder, store = Embedder([1.0, 0.0]), Store()

    response = await service(Repository(KB), embedder, store).retrieve(
        KB.id, request(numberOfResults=7)
    )

    assert embedder.calls == [(InputType.QUERY, ["what is okb?"])]
    [(index, query)] = store.queries
    assert index == IndexRef(KB.id, "docs", KB.storage.field_mapping)
    assert query == VectorQuery(
        embedding=[1.0, 0.0],
        text="what is okb?",
        search_type=SearchType.SEMANTIC,
        filter=None,
        limit=7,
    )
    assert response.model_dump(mode="json") == {
        "retrievalResults": [
            {
                "content": {"text": "hello", "type": "TEXT"},
                "location": {"type": "S3", "s3Location": {"uri": "s3://bucket/docs/a.txt"}},
                "metadata": {
                    "x-amz-bedrock-kb-document-page-number": 3,
                    "team": "search",
                    "x-amz-bedrock-kb-source-uri": "s3://bucket/docs/a.txt",
                    "x-amz-bedrock-kb-chunk-id": "ab" * 16,
                    "x-amz-bedrock-kb-data-source-id": str(DS),
                },
                "score": 0.75,
            }
        ]
    }


async def test_asks_for_five_results_by_default() -> None:
    store = Store()
    await service(Repository(KB), Embedder([1.0, 0.0]), store).retrieve(KB.id, request())
    assert store.queries[0][1].limit == 5


@pytest.mark.parametrize(
    ("default", "override", "expected"),
    [
        (SearchType.SEMANTIC, None, SearchType.SEMANTIC),
        (SearchType.HYBRID, None, SearchType.HYBRID),
        (SearchType.SEMANTIC, "HYBRID", SearchType.HYBRID),
        (SearchType.HYBRID, "SEMANTIC", SearchType.SEMANTIC),
    ],
)
async def test_searches_as_the_request_says_or_as_the_knowledge_base_defaults(
    default: SearchType, override: str | None, expected: SearchType
) -> None:
    kb = KB.model_copy(update={"default_search_type": default})
    store = Store()
    configuration = {} if override is None else {"overrideSearchType": override}
    await service(Repository(kb), Embedder([1.0, 0.0]), store).retrieve(
        kb.id, request(**configuration)
    )
    assert store.queries[0][1].search_type is expected


@pytest.mark.parametrize(
    "kb", [KB.model_copy(update={"default_search_type": SearchType.HYBRID}), KB]
)
async def test_hybrid_search_on_a_store_without_it_is_invalid(kb: KnowledgeBase) -> None:
    store, embedder = Store(hybrid=False), Embedder([1.0, 0.0])
    configuration = (
        {} if kb.default_search_type is SearchType.HYBRID else {"overrideSearchType": "HYBRID"}
    )
    with pytest.raises(InvalidInputError, match="does not support hybrid search"):
        await service(Repository(kb), embedder, store).retrieve(kb.id, request(**configuration))
    assert embedder.calls == []
    assert store.queries == []


def test_an_unknown_search_type_is_invalid() -> None:
    with pytest.raises(ValueError, match="overrideSearchType"):
        request(overrideSearchType="KEYWORD")


@pytest.mark.parametrize("number", [0, 101])
def test_number_of_results_is_1_to_100(number: int) -> None:
    with pytest.raises(ValueError, match="numberOfResults"):
        request(numberOfResults=number)


async def test_reads_a_knowledge_base_once() -> None:
    repository = Repository(KB)
    retrieve = service(repository, Embedder([1.0, 0.0]))
    await retrieve.retrieve(KB.id, request())
    await retrieve.retrieve(KB.id, request())
    assert repository.reads == 1


async def test_an_unknown_knowledge_base_is_not_found_every_time() -> None:
    repository = Repository()
    retrieve = service(repository, Embedder([1.0, 0.0]))
    for _ in range(2):
        with pytest.raises(NotFoundError):
            await retrieve.retrieve(KB.id, request())
    assert repository.reads == 2


async def test_a_model_or_store_this_server_lacks_is_a_config_error() -> None:
    for kb in (
        KB.model_copy(update={"embedding": KB.embedding.model_copy(update={"model_id": "x"})}),
        KB.model_copy(update={"storage": KB.storage.model_copy(update={"vector_store_id": "x"})}),
    ):
        with pytest.raises(ConfigError):
            await service(Repository(kb), Embedder([1.0, 0.0])).retrieve(kb.id, request())


async def test_a_vector_of_the_wrong_size_is_a_provider_error() -> None:
    with pytest.raises(ProviderError, match="returned 3 dimensions, expected 2"):
        await service(Repository(KB), Embedder([1.0, 0.0, 0.0])).retrieve(KB.id, request())


@pytest.mark.parametrize("text", ["", "  \n"])
def test_a_blank_query_is_invalid(text: str) -> None:
    with pytest.raises(ValueError, match="text"):
        RetrieveRequest.model_validate({"retrievalQuery": {"text": text}})


FILTER = {
    "andAll": [
        {"equals": {"key": "team", "value": "search"}},
        {
            "orAll": [
                {"startsWith": {"key": "title", "value": "a"}},
                {"listContains": {"key": "tags", "value": "b"}},
            ]
        },
    ]
}


async def test_passes_the_filter_to_the_store() -> None:
    store = Store()
    await service(Repository(KB), Embedder([1.0, 0.0]), store).retrieve(
        KB.id, request(filter=FILTER)
    )
    assert store.queries[0][1].filter == retrieval_filter_adapter.validate_python(FILTER)


async def test_a_filter_the_store_cannot_run_is_invalid() -> None:
    store = Store(frozenset({FilterOp.EQUALS, FilterOp.LIST_CONTAINS}))
    with pytest.raises(InvalidInputError, match="does not support the filter operator startsWith"):
        await service(Repository(KB), Embedder([1.0, 0.0]), store).retrieve(
            KB.id, request(filter=FILTER)
        )
    assert store.queries == []


def test_an_invalid_filter_names_where_it_is() -> None:
    with pytest.raises(ValueError, match=r"filter\.equals\.equals\.value"):
        request(filter={"equals": {"key": "k", "value": {"a": 1}}})
