"""The knowledge base use cases, written against ports only."""

import logging
from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping
from datetime import UTC, datetime

from pydantic import BaseModel, Field

from okb.config import AppConfig
from okb.core.embedding import EmbeddingProvider, InputType
from okb.core.errors import ConfigError, InvalidInputError, NotFoundError, UnsupportedError
from okb.core.ids import KnowledgeBaseId, new_knowledge_base_id
from okb.core.model import (
    Description,
    EmbeddingSnapshot,
    FieldMapping,
    KnowledgeBase,
    KnowledgeBaseName,
    KnowledgeBaseStatus,
    SearchType,
    StorageConfiguration,
)
from okb.core.repository import KnowledgeBaseRepository
from okb.core.vector import IndexRef, IndexSpec, VectorStore

log = logging.getLogger(__name__)

DIMENSION_PROBE = "okb dimension check"
"""Embedded once at creation to confirm the model returns vectors of the declared
size."""


class CreateKnowledgeBase(BaseModel, frozen=True, extra="forbid"):
    """A valid request: an invalid name or description cannot be built."""

    name: KnowledgeBaseName
    embedding_model_id: str
    """A catalog id."""
    vector_store_id: str
    """A catalog id."""
    table_name: str
    """A table the user created in that store."""
    description: Description = None
    field_mapping: FieldMapping = Field(default_factory=FieldMapping)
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
            description=request.description,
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

    async def check_embedding_models(self) -> int:
        """`check_embedding_models` on every stored knowledge base. Returns how
        many were checked."""
        kbs = await self._repository.list()
        check_embedding_models(self._config, kbs)
        return len(kbs)


_NAMES_SHOWN = 5
"""How many knowledge base names a changed entry lists before "and N more"."""


def check_embedding_models(config: AppConfig, kbs: Iterable[KnowledgeBase]) -> None:
    """Fails with `ConfigError` if a catalog entry a knowledge base uses changed
    its `model` or `dimensions`, or is gone: the stored vectors would no longer
    match what queries and new documents are embedded with.

    Other fields do not block startup, as the snapshot does not hold them. The
    prefixes and `request_dimensions` still change the vectors; see the README.
    """
    users: defaultdict[EmbeddingSnapshot, list[KnowledgeBase]] = defaultdict(list)
    for kb in kbs:
        users[kb.embedding].append(kb)

    problems = []
    for snapshot, using in sorted(users.items(), key=lambda item: item[0].model_id):
        changes = _changes(config, snapshot)
        if changes:
            problems.append(f"  - {snapshot.model_id!r}, {_used_by(using)}: {changes}")
    if problems:
        raise ConfigError(
            "embedding model entries used by knowledge bases changed in the config file:\n"
            + "\n".join(problems)
            + "\nThe vectors those knowledge bases hold were made with the old model. "
            "Restore each entry as it was; to use another model, add a new entry with a new id "
            "and create a new knowledge base with it."
        )


def _changes(config: AppConfig, snapshot: EmbeddingSnapshot) -> str:
    """What changed in the entry since the snapshot was taken, or `""`."""
    entry = config.embedding_model(snapshot.model_id)
    if entry is None:
        return (
            f"the entry was removed (it had model = {snapshot.model!r}, "
            f"dimensions = {snapshot.dimensions})"
        )
    changes = []
    if entry.model != snapshot.model:
        changes.append(f"model changed from {snapshot.model!r} to {entry.model!r}")
    if entry.dimensions != snapshot.dimensions:
        changes.append(f"dimensions changed from {snapshot.dimensions} to {entry.dimensions}")
    return ", ".join(changes)


def _used_by(kbs: list[KnowledgeBase]) -> str:
    names = sorted(kb.name for kb in kbs)
    shown = ", ".join(names[:_NAMES_SHOWN])
    if len(names) > _NAMES_SHOWN:
        shown += f" and {len(names) - _NAMES_SHOWN} more"
    noun = "knowledge base" if len(names) == 1 else "knowledge bases"
    return f"used by {len(names)} {noun} ({shown})"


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
