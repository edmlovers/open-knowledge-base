"""The rules, with every port faked: no database, no network."""

from collections.abc import Sequence
from datetime import UTC, datetime
from typing import Any

import pytest
from pydantic import ValidationError

from okb.config import AppConfig
from okb.control_plane.knowledge_bases.service import CreateKnowledgeBase, KnowledgeBaseService
from okb.core.embedding import InputType
from okb.core.errors import ConflictError, InvalidInputError, NotFoundError, UnsupportedError
from okb.core.ids import KnowledgeBaseId, new_knowledge_base_id
from okb.core.model import KnowledgeBase, KnowledgeBaseStatus, SearchType
from okb.core.vector import IndexSpec, VectorStoreCapabilities

NOON = datetime(2026, 12, 4, 12, tzinfo=UTC)


class Embedder:
    """Always returns vectors of 8 dimensions."""

    def __init__(self) -> None:
        self.calls: list[tuple[InputType, list[str]]] = []

    async def embed(self, input_type: InputType, texts: Sequence[str]) -> list[list[float]]:
        self.calls.append((input_type, list(texts)))
        return [[0.0] * 8 for _ in texts]


class Silent:
    """Returns no vectors at all."""

    async def embed(self, _input_type: InputType, _texts: Sequence[str]) -> list[list[float]]:
        return []


class Store:
    """Accepts the table `docs` only, under its canonical name."""

    def __init__(self, *, hybrid_search: bool) -> None:
        self.capabilities = VectorStoreCapabilities(
            hybrid_search=hybrid_search, filter_ops=frozenset()
        )

    async def check_index(self, spec: IndexSpec) -> str:
        if spec.index.index_name != "docs":
            raise InvalidInputError("no such table")
        return "public.docs"

    async def upsert(self, *_: Any) -> None:
        raise NotImplementedError

    async def delete(self, *_: Any) -> int:
        raise NotImplementedError

    async def query(self, *_: Any) -> list[Any]:
        raise NotImplementedError

    async def document_versions(self, *_: Any) -> list[Any]:
        raise NotImplementedError


class Repository:
    def __init__(self) -> None:
        self.items: list[KnowledgeBase] = []

    async def insert(self, kb: KnowledgeBase) -> None:
        if any(k.name == kb.name for k in self.items):
            raise ConflictError("name taken")
        self.items.append(kb)

    async def list(self) -> list[KnowledgeBase]:
        return self.items[::-1]

    async def get(self, kb_id: KnowledgeBaseId) -> KnowledgeBase | None:
        return next((k for k in self.items if k.id == kb_id), None)


CONFIG = AppConfig.from_dict(
    {
        "version": 1,
        "app_db": {"url_env": "X"},
        "providers": {"p": {"kind": "openai_compatible", "base_url": "http://p"}},
        "embedding_models": [
            {"id": "small", "provider": "p", "model": "m-small", "dimensions": 8},
            {"id": "misdeclared", "provider": "p", "model": "m", "dimensions": 16},
            {"id": "uncallable", "provider": "p", "model": "m", "dimensions": 8},
            {"id": "silent", "provider": "p", "model": "m", "dimensions": 8},
        ],
    }
)


@pytest.fixture
def repository() -> Repository:
    return Repository()


@pytest.fixture
def embedder() -> Embedder:
    return Embedder()


@pytest.fixture
def service(repository: Repository, embedder: Embedder) -> KnowledgeBaseService:
    return KnowledgeBaseService(
        config=CONFIG,
        embedders={"small": embedder, "misdeclared": embedder, "silent": Silent()},
        vector_stores={"main": Store(hybrid_search=True), "plain": Store(hybrid_search=False)},
        repository=repository,
        clock=lambda: NOON,
    )


REQUEST = CreateKnowledgeBase(
    name="docs-kb",
    description="Product docs",
    embedding_model_id="small",
    vector_store_id="main",
    table_name="docs",
)


async def test_creates_an_active_knowledge_base_and_stores_it(
    service: KnowledgeBaseService, repository: Repository, embedder: Embedder
) -> None:
    kb = await service.create(REQUEST)
    assert kb.status is KnowledgeBaseStatus.ACTIVE
    assert kb.default_search_type is SearchType.SEMANTIC
    assert (kb.embedding.model_id, kb.embedding.model, kb.embedding.dimensions) == (
        "small",
        "m-small",
        8,
    )
    assert kb.storage.index_name == "public.docs"
    assert (kb.created_at, kb.updated_at) == (NOON, NOON)
    assert embedder.calls == [(InputType.DOCUMENT, ["okb dimension check"])]
    assert repository.items == [kb]
    assert await service.get(kb.id) == kb
    assert await service.list() == [kb]


def changed(**change: Any) -> CreateKnowledgeBase:
    return CreateKnowledgeBase.model_validate(REQUEST.model_dump() | change)


@pytest.mark.parametrize("change", [{"name": "bad name"}, {"description": "x" * 201}, {"bogus": 1}])
def test_an_invalid_request_cannot_be_built(change: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        changed(**change)


async def test_drops_a_blank_description(service: KnowledgeBaseService) -> None:
    kb = await service.create(changed(description="  "))
    assert kb.description is None


@pytest.mark.parametrize(
    ("change", "expected"),
    [
        ({"embedding_model_id": "nope"}, "unknown embedding model"),
        ({"vector_store_id": "nope"}, "unknown vector store"),
        (
            {"vector_store_id": "plain", "default_search_type": SearchType.HYBRID},
            "hybrid",
        ),
        ({"table_name": "other"}, "no such table"),
        (
            {"embedding_model_id": "misdeclared"},
            "returned vectors of 8 dimensions, but the catalog declares 16",
        ),
        ({"embedding_model_id": "silent"}, "returned no vector"),
    ],
)
async def test_rejects_bad_requests_before_storing_anything(
    service: KnowledgeBaseService,
    repository: Repository,
    change: dict[str, Any],
    expected: str,
) -> None:
    with pytest.raises(InvalidInputError, match=expected):
        await service.create(changed(**change))
    assert repository.items == []


async def test_hybrid_is_accepted_where_supported(service: KnowledgeBaseService) -> None:
    kb = await service.create(changed(default_search_type=SearchType.HYBRID))
    assert kb.default_search_type is SearchType.HYBRID


async def test_rejects_a_model_the_server_cannot_call(service: KnowledgeBaseService) -> None:
    with pytest.raises(UnsupportedError):
        await service.create(changed(embedding_model_id="uncallable"))


async def test_a_missing_knowledge_base_is_not_found(service: KnowledgeBaseService) -> None:
    with pytest.raises(NotFoundError):
        await service.get(new_knowledge_base_id())
