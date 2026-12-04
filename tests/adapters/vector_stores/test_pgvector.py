from collections.abc import AsyncIterator

import psycopg
import pytest

from okb.adapters.vector_stores.pgvector import PgVectorStore, create_table_sql
from okb.core.errors import InvalidInputError, StorageError, UnsupportedError
from okb.core.ids import DataSourceId, new_knowledge_base_id
from okb.core.model import FieldMapping
from okb.core.vector import IndexRef, IndexSpec

CUSTOM = FieldMapping(
    primary_key_field="chunk_id", vector_field="vec", text_field="body", metadata_field="meta"
)


def spec(table: str = "docs", fields: FieldMapping | None = None, dimensions: int = 8) -> IndexSpec:
    return IndexSpec(
        index=IndexRef(
            knowledge_base_id=new_knowledge_base_id(),
            index_name=table,
            field_mapping=fields or FieldMapping(),
        ),
        dimensions=dimensions,
    )


@pytest.fixture
async def store(vector_db_url: str) -> AsyncIterator[PgVectorStore]:
    s = PgVectorStore.lazy(vector_db_url, store_id="main")
    await s.open()
    yield s
    await s.close()


def run(url: str, *statements: str) -> None:
    with psycopg.connect(url, autocommit=True) as conn:
        for statement in statements:
            conn.execute(statement)


def test_create_table_sql_uses_the_mapping_and_size() -> None:
    sql = ";\n".join(create_table_sql("kb.docs", CUSTOM, 768))
    for part in [
        'CREATE TABLE "kb"."docs"',
        '"chunk_id" text PRIMARY KEY',
        '"vec" vector(768) NOT NULL',
        '"meta" jsonb',
        "to_tsvector('simple', \"body\")",
        'CREATE INDEX ON "kb"."docs" USING hnsw ("vec" vector_cosine_ops)',
    ]:
        assert part in sql


@pytest.mark.parametrize("table", ["Docs", "docs-1", "a.b.c", 'x"; DROP TABLE y; --', ""])
def test_rejects_unsafe_table_names(table: str) -> None:
    with pytest.raises(InvalidInputError):
        create_table_sql(table, FieldMapping(), 8)


@pytest.mark.parametrize(
    ("fields", "match"),
    [
        (FieldMapping(text_field="source_uri"), "reserved"),
        (FieldMapping(text_field="embedding"), "mapped twice"),
        (FieldMapping(text_field="Body"), "not a valid name"),
    ],
)
def test_rejects_clashing_fields(fields: FieldMapping, match: str) -> None:
    with pytest.raises(InvalidInputError, match=match):
        create_table_sql("docs", fields, 8)


@pytest.mark.parametrize("dimensions", [0, 2001])
def test_rejects_sizes_pgvector_cannot_index(dimensions: int) -> None:
    with pytest.raises(UnsupportedError):
        create_table_sql("docs", FieldMapping(), dimensions)


async def test_accepts_the_table_it_recommends(store: PgVectorStore) -> None:
    await store.create_table(spec("docs"))
    assert await store.check_index(spec("docs")) == "public.docs"
    assert await store.check_index(spec("public.docs")) == "public.docs"


async def test_accepts_a_custom_mapping_in_another_schema(
    store: PgVectorStore, vector_db_url: str
) -> None:
    run(vector_db_url, "CREATE SCHEMA kb")
    await store.create_table(spec("kb.docs", CUSTOM, 16))
    assert await store.check_index(spec("kb.docs", CUSTOM, 16)) == "kb.docs"
    # The same table, checked with the default mapping, does not fit.
    with pytest.raises(InvalidInputError, match="no column id"):
        await store.check_index(spec("kb.docs", dimensions=16))


async def test_a_missing_table_names_the_command_that_creates_it(store: PgVectorStore) -> None:
    with pytest.raises(InvalidInputError) as caught:
        await store.check_index(spec("nope", CUSTOM, 8))
    assert caught.value.message.endswith(
        "`okb vector-table sql --table nope --dimensions 8 --store main"
        " --primary-key-field chunk_id --vector-field vec --text-field body"
        " --metadata-field meta`"
    )


async def test_rejects_another_vector_size(store: PgVectorStore) -> None:
    await store.create_table(spec("docs", dimensions=8))
    with pytest.raises(InvalidInputError, match=r"embedding is vector\(8\), expected vector\(16\)"):
        await store.check_index(spec("docs", dimensions=16))


TABLE = """CREATE TABLE {name} (
    id text {pk},
    document_id uuid, data_source_id uuid, document_version text, source_uri text,
    text text, embedding vector(8), metadata jsonb,
    text_search tsvector {generated}
)"""


@pytest.mark.parametrize(
    ("statements", "match"),
    [
        (
            [
                TABLE.format(
                    name="t",
                    pk="",
                    generated="GENERATED ALWAYS AS (to_tsvector('simple', text)) STORED",
                )
            ],
            "must be the table's primary key",
        ),
        (
            [TABLE.format(name="t", pk="PRIMARY KEY", generated="")],
            "text_search must be generated from text",
        ),
        (
            [
                TABLE.format(
                    name="t",
                    pk="PRIMARY KEY",
                    generated="GENERATED ALWAYS AS (to_tsvector('simple', text)) STORED",
                )
            ],
            "no HNSW or IVFFlat index on embedding",
        ),
        (
            [
                TABLE.format(
                    name="t",
                    pk="PRIMARY KEY",
                    generated="GENERATED ALWAYS AS (to_tsvector('simple', text)) STORED",
                ),
                "CREATE INDEX ON t USING hnsw (embedding vector_l2_ops)",
            ],
            "no HNSW or IVFFlat index on embedding",
        ),
    ],
)
async def test_rejects_tables_okb_cannot_use(
    store: PgVectorStore, vector_db_url: str, statements: list[str], match: str
) -> None:
    run(vector_db_url, "CREATE EXTENSION IF NOT EXISTS vector", *statements)
    with pytest.raises(InvalidInputError, match=match):
        await store.check_index(spec("t"))


async def test_rejects_a_name_that_resolves_to_an_unsafe_schema(vector_db_url: str) -> None:
    """The schema comes from the search_path, which okb's name rules never saw."""
    run(vector_db_url, 'CREATE SCHEMA "Kb"')
    setup = PgVectorStore.lazy(vector_db_url)
    await setup.open()
    await setup.create_table(spec("public.docs"))
    await setup.close()
    run(
        vector_db_url,
        'CREATE TABLE "Kb".docs (LIKE public.docs INCLUDING ALL)',
        f'ALTER DATABASE "{vector_db_url.rsplit("/", 1)[1]}" SET search_path = "Kb", public',
    )
    store = PgVectorStore.lazy(vector_db_url)
    await store.open()
    try:
        with pytest.raises(InvalidInputError, match=r"resolves to 'Kb\.docs'"):
            await store.check_index(spec("docs"))
    finally:
        await store.close()


async def test_reports_an_unreachable_store() -> None:
    s = PgVectorStore.lazy("postgresql://okb@127.0.0.1:1/x", timeout=0.5)
    await s.open()
    try:
        with pytest.raises(StorageError):
            await s.check_index(spec())
        with pytest.raises(StorageError):
            await s.create_table(spec())
    finally:
        await s.close()


async def test_chunk_operations_are_not_there_yet(store: PgVectorStore) -> None:
    ref = spec().index
    with pytest.raises(UnsupportedError):
        await store.upsert(ref, [])
    with pytest.raises(UnsupportedError):
        await store.delete(ref, None)  # type: ignore[arg-type]
    with pytest.raises(UnsupportedError):
        await store.query(ref, None)  # type: ignore[arg-type]
    with pytest.raises(UnsupportedError):
        await store.document_versions(ref, DataSourceId(ref.knowledge_base_id))
    assert store.capabilities.hybrid_search
