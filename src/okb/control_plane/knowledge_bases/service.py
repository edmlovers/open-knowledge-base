"""The knowledge base use cases, written against ports only."""

import logging
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime

from okb.config import AppConfig
from okb.core.embedding import EmbeddingProvider, InputType
from okb.core.errors import InvalidInputError, NotFoundError, UnsupportedError
from okb.core.ids import KnowledgeBaseId, new_knowledge_base_id
from okb.core.model import (
    EmbeddingSnapshot,
    FieldMapping,
    KnowledgeBase,
    KnowledgeBaseStatus,
    SearchType,
    StorageConfiguration,
    validate_description,
    validate_name,
)
from okb.core.repository import KnowledgeBaseRepository
from okb.core.vector import IndexRef, IndexSpec, VectorStore

log = logging.getLogger(__name__)

DIMENSION_PROBE = "okb dimension check"
"""Embedded once at creation to confirm the model returns vectors of the declared
size."""


@dataclass(frozen=True, slots=True)
class CreateKnowledgeBase:
    name: str
    embedding_model_id: str
    """A catalog id."""
    vector_store_id: str
    """A catalog id."""
    table_name: str
    """A table the user created in that store."""
    description: str | None = None
    field_mapping: FieldMapping = field(default_factory=FieldMapping)
    default_search_type: SearchType = SearchType.SEMANTIC


def _utc_now() -> datetime:
    return datetime.now(UTC)


class KnowledgeBaseService:
    """`embedders` and `vector_stores` hold the adapters by catalog id; an
    embedding model with no adapter is one this build cannot call yet."""

    def __init__(
        self,
        *,
        config: AppConfig,
        embedders: Mapping[str, EmbeddingProvider],
        vector_stores: Mapping[str, VectorStore],
        repository: KnowledgeBaseRepository,
        clock: Callable[[], datetime] = _utc_now,
    ) -> None:
        self._config = config
        self._embedders = embedders
        self._vector_stores = vector_stores
        self._repository = repository
        self._clock = clock

    async def create(self, request: CreateKnowledgeBase) -> KnowledgeBase:
        """Checks the request, the table and the embedding model, then stores the
        knowledge base, already `ACTIVE`.

        Nothing is created in the vector store and the record is the only write,
        so a call abandoned at any point leaves either nothing or a complete
        knowledge base.
        """
        validate_name(request.name)
        description = request.description
        if description is not None and not description.strip():
            description = None
        if description is not None:
            validate_description(description)

        model_id = request.embedding_model_id
        model = self._config.embedding_model(model_id)
        if model is None:
            raise InvalidInputError(f"unknown embedding model {model_id!r}")
        embedder = self._embedders.get(model_id)
        if embedder is None:
            raise UnsupportedError(
                f"embedding model {model_id!r} uses a provider this server cannot call yet"
            )

        store_id = request.vector_store_id
        store = self._vector_stores.get(store_id)
        if store is None:
            raise InvalidInputError(f"unknown vector store {store_id!r}")
        if (
            request.default_search_type is SearchType.HYBRID
            and not store.capabilities.hybrid_search
        ):
            raise InvalidInputError(f"vector store {store_id!r} does not support hybrid search")

        kb_id = new_knowledge_base_id()
        # Store the canonical name, so two spellings of one table collide.
        table = await store.check_index(
            IndexSpec(
                index=IndexRef(
                    knowledge_base_id=kb_id,
                    index_name=request.table_name,
                    field_mapping=request.field_mapping,
                ),
                dimensions=model.dimensions,
            )
        )
        await _check_dimensions(embedder, model_id, model.dimensions)

        now = self._clock()
        kb = KnowledgeBase(
            id=kb_id,
            name=request.name,
            description=description,
            embedding=EmbeddingSnapshot(
                model_id=model_id, model=model.model, dimensions=model.dimensions
            ),
            storage=StorageConfiguration(
                vector_store_id=store_id,
                index_name=table,
                field_mapping=request.field_mapping,
            ),
            default_search_type=request.default_search_type,
            status=KnowledgeBaseStatus.ACTIVE,
            created_at=now,
            updated_at=now,
        )
        await self._repository.insert(kb)
        log.info("knowledge base %s created: name=%s table=%s", kb.id, kb.name, table)
        return kb

    async def list(self) -> list[KnowledgeBase]:
        """Newest first."""
        return await self._repository.list()

    async def get(self, kb_id: KnowledgeBaseId) -> KnowledgeBase:
        kb = await self._repository.get(kb_id)
        if kb is None:
            raise NotFoundError(f"knowledge base {kb_id}")
        return kb


async def _check_dimensions(embedder: EmbeddingProvider, model_id: str, declared: int) -> None:
    vectors = await embedder.embed(InputType.DOCUMENT, [DIMENSION_PROBE])
    got = len(vectors[0]) if vectors else None
    if got == declared:
        return
    what = "no vector" if got is None else f"vectors of {got} dimensions"
    raise InvalidInputError(
        f"embedding model {model_id!r} returned {what}, but the catalog declares {declared}; "
        "ask the admin to fix the model entry in the config file"
    )
