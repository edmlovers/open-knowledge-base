from collections.abc import AsyncIterator
from dataclasses import replace
from typing import Any

import psycopg
import pytest

from okb.adapters.vector_stores.pgvector import PgVectorStore, create_table_sql
from okb.core.errors import InvalidInputError, StorageError, UnsupportedError
from okb.core.filter import FilterOp, retrieval_filter_adapter
from okb.core.ids import (
    ChunkId,
    DataSourceId,
    DocumentId,
    new_data_source_id,
    new_document_id,
    new_knowledge_base_id,
)
from okb.core.model import FieldMapping, SearchType
from okb.core.vector import (
    ChunkRecord,
    DeleteDataSource,
    DeleteDocument,
    IndexRef,
    IndexSpec,
    ScoredChunk,
    StoredDocumentVersion,
    VectorQuery,
)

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


def chunk(
    chunk_id: str, doc: DocumentId, ds: DataSourceId, version: str, text: str = "hello"
) -> ChunkRecord:
    return ChunkRecord(
        id=ChunkId(chunk_id),
        document_id=doc,
        data_source_id=ds,
        document_version=version,
        source_uri="s3://b/doc.txt",
        text=text,
        embedding=[0.25] * 8,
        metadata={"x-amz-bedrock-kb-document-page-number": 2},
    )


@pytest.mark.parametrize("primary_key", ["text", "uuid"])
async def test_writes_and_deletes_chunks(
    store: PgVectorStore, vector_db_url: str, primary_key: str
) -> None:
    statements = create_table_sql("kb_chunks", CUSTOM, 8)
    statements[1] = statements[1].replace('"chunk_id" text', f'"chunk_id" {primary_key}')
    run(vector_db_url, *statements)
    ref = spec("kb_chunks", CUSTOM).index
    ds, other_ds = new_data_source_id(), new_data_source_id()
    doc, other_doc = new_document_id(), new_document_id()
    old = [chunk(f"{i:032x}", doc, ds, "v1") for i in range(2)]
    new = [chunk(f"{i:032x}", doc, ds, "v2", "bye") for i in range(10, 13)]
    elsewhere = [chunk(f"{99:032x}", other_doc, other_ds, "v1")]

    await store.upsert(ref, [])
    await store.upsert(ref, old + elsewhere)
    await store.upsert(ref, new)
    await store.upsert(ref, new)  # again: replaced, not duplicated
    assert await store.document_versions(ref, ds) == [
        StoredDocumentVersion(doc, "v1"),
        StoredDocumentVersion(doc, "v2"),
    ]
    with psycopg.connect(vector_db_url) as conn:
        row = conn.execute(
            "SELECT body, vec::text, meta, source_uri FROM kb_chunks WHERE document_version = 'v2'"
            " LIMIT 1"
        ).fetchone()
    assert row == (
        "bye",
        "[" + ",".join(["0.25"] * 8) + "]",
        {"x-amz-bedrock-kb-document-page-number": 2},
        "s3://b/doc.txt",
    )

    assert await store.delete(ref, DeleteDocument(doc, keep_version="v2")) == 2
    assert await store.document_versions(ref, ds) == [StoredDocumentVersion(doc, "v2")]
    assert await store.delete(ref, DeleteDocument(doc)) == 3
    assert await store.delete(ref, DeleteDataSource(other_ds)) == 1
    assert await store.document_versions(ref, other_ds) == []


async def test_write_failures_are_storage_errors(store: PgVectorStore) -> None:
    ref = spec("missing").index
    ds = new_data_source_id()
    with pytest.raises(StorageError):
        await store.upsert(ref, [chunk(f"{1:032x}", new_document_id(), ds, "v1")])
    with pytest.raises(StorageError):
        await store.delete(ref, DeleteDataSource(ds))
    with pytest.raises(StorageError):
        await store.document_versions(ref, ds)


def vector(x: float, y: float) -> list[float]:
    return [x, y, 0, 0, 0, 0, 0, 0]


def semantic(embedding: list[float], limit: int) -> VectorQuery:
    return VectorQuery(
        embedding=embedding, text="q", search_type=SearchType.SEMANTIC, filter=None, limit=limit
    )


@pytest.mark.parametrize("primary_key", ["text", "uuid"])
async def test_finds_the_nearest_chunks_by_cosine(
    store: PgVectorStore, vector_db_url: str, primary_key: str
) -> None:
    statements = create_table_sql("kb_chunks", CUSTOM, 8)
    statements[1] = statements[1].replace('"chunk_id" text', f'"chunk_id" {primary_key}')
    run(vector_db_url, *statements)
    ref = spec("kb_chunks", CUSTOM).index
    ds, doc = new_data_source_id(), new_document_id()
    same, near, opposite = (
        replace(chunk(f"{i:032x}", doc, ds, "v1", text), embedding=e)
        for i, (text, e) in enumerate(
            [("same", vector(1, 0)), ("near", vector(1, 1)), ("opposite", vector(-1, 0))]
        )
    )
    await store.upsert(ref, [opposite, near, same])

    found = await store.query(ref, semantic(vector(2, 0), 2))

    assert [c.text for c in found] == ["same", "near"]
    assert replace(found[0], score=1.0) == ScoredChunk(
        id=same.id,
        document_id=doc,
        data_source_id=ds,
        source_uri="s3://b/doc.txt",
        text="same",
        metadata={"x-amz-bedrock-kb-document-page-number": 2},
        score=1.0,
    )
    assert [c.score for c in found] == pytest.approx([1.0, (1 + 2**-0.5) / 2])
    [last] = (await store.query(ref, semantic(vector(2, 0), 3)))[2:]
    assert last.text == "opposite"
    assert last.score == pytest.approx(0.0)


async def test_skips_chunks_without_a_direction(store: PgVectorStore, vector_db_url: str) -> None:
    run(vector_db_url, *create_table_sql("zero", FieldMapping(), 8))
    ref = spec("zero").index
    ds, doc = new_data_source_id(), new_document_id()
    await store.upsert(
        ref,
        [
            replace(chunk(f"{1:032x}", doc, ds, "v1", "zero"), embedding=vector(0, 0)),
            replace(chunk(f"{2:032x}", doc, ds, "v1", "one"), embedding=vector(1, 0)),
        ],
    )

    assert [c.text for c in await store.query(ref, semantic(vector(1, 0), 5))] == ["one"]
    assert await store.query(ref, semantic(vector(0, 0), 5)) == []


async def test_returns_more_results_than_hnsw_scans_by_default(
    store: PgVectorStore, vector_db_url: str
) -> None:
    run(vector_db_url, *create_table_sql("many", FieldMapping(), 8))
    # So few rows would be scanned in full; make Postgres use the HNSW index,
    # on the connections the store opens from now on.
    name = vector_db_url.rsplit("/", 1)[1]
    run(vector_db_url, f'ALTER DATABASE "{name}" SET enable_seqscan = off')
    ref = spec("many").index
    ds, doc = new_data_source_id(), new_document_id()
    await store.upsert(
        ref,
        [replace(chunk(f"{i:032x}", doc, ds, "v1"), embedding=vector(1, i)) for i in range(60)],
    )

    assert len(await store.query(ref, semantic(vector(1, 0), 50))) == 50


def hybrid(embedding: list[float], text: str, limit: int) -> VectorQuery:
    return VectorQuery(
        embedding=embedding, text=text, search_type=SearchType.HYBRID, filter=None, limit=limit
    )


@pytest.fixture
async def keywords(store: PgVectorStore, vector_db_url: str) -> IndexRef:
    """Chunks the query vector `vector(1, 0)` ranks in this order, the one with
    the rare keyword `XR-7731` last."""
    run(vector_db_url, *create_table_sql("keywords", FieldMapping(), 8))
    ref = spec("keywords").index
    ds, doc = new_data_source_id(), new_document_id()
    texts = [f"general notes about topic {i}" for i in range(9)]
    texts.append("error code XR-7731 means the disk is full")
    await store.upsert(
        ref,
        [
            replace(chunk(f"{i:032x}", doc, ds, "v1", text), embedding=vector(1, i))
            for i, text in enumerate(texts)
        ],
    )
    return ref


async def test_hybrid_search_finds_an_exact_keyword_semantic_search_ranks_low(
    store: PgVectorStore, keywords: IndexRef
) -> None:
    semantic_hits = await store.query(keywords, semantic(vector(1, 0), 3))
    assert all("XR-7731" not in c.text for c in semantic_hits)

    found = await store.query(keywords, hybrid(vector(1, 0), "what does xr-7731 mean", 3))

    assert found[0].text == "error code XR-7731 means the disk is full"
    assert len(found) == 3
    assert [c.score for c in found] == sorted((c.score for c in found), reverse=True)
    assert all(0 < c.score <= 1 for c in found)


async def test_hybrid_scores_one_for_a_chunk_first_in_both_lists(
    store: PgVectorStore, keywords: IndexRef
) -> None:
    [best, *_] = await store.query(keywords, hybrid(vector(1, 0), "topic 0", 2))
    assert best.text == "general notes about topic 0"
    assert best.score == pytest.approx(1.0)


@pytest.mark.parametrize(
    "text", ["", "?!", "the of and", "nothing matches", "a & b | !c 'd':* x\\y it's"]
)
async def test_hybrid_search_without_keyword_matches_is_semantic_order(
    store: PgVectorStore, keywords: IndexRef, text: str
) -> None:
    found = await store.query(keywords, hybrid(vector(1, 0), text, 3))
    assert [c.text for c in found] == [f"general notes about topic {i}" for i in range(3)]
    # Scored as when only the vector list counts.
    assert found[0].score == pytest.approx(1.0)


async def test_hybrid_search_ignores_stopwords(store: PgVectorStore, vector_db_url: str) -> None:
    run(vector_db_url, *create_table_sql("stopwords", FieldMapping(), 8))
    ref = spec("stopwords").index
    ds, doc = new_data_source_id(), new_document_id()
    # The vectors rank the keyword chunk last; the prose repeats the
    # question's common words.
    texts = [f"what does it do? what does it {i} do? what does it mean?" for i in range(9)]
    texts.append("error code XR-7731: disk full")
    await store.upsert(
        ref,
        [
            replace(chunk(f"{i:032x}", doc, ds, "v1", text), embedding=vector(1, i))
            for i, text in enumerate(texts)
        ],
    )

    [best] = await store.query(ref, hybrid(vector(1, 0), "what does xr-7731 do", 1))

    assert best.text == "error code XR-7731: disk full"


async def test_hybrid_search_parses_the_query_as_text_search_is_generated(
    store: PgVectorStore, vector_db_url: str
) -> None:
    statements = create_table_sql("english", FieldMapping(), 8)
    statements[1] = statements[1].replace("'simple'", "'english'")
    run(vector_db_url, *statements)
    ref = spec("english").index
    ds, doc = new_data_source_id(), new_document_id()
    texts = [f"notes {i}" for i in range(5)] + ["she was running fast", "recycle tin cans"]
    await store.upsert(
        ref,
        [
            replace(chunk(f"{i:032x}", doc, ds, "v1", text), embedding=vector(1, i))
            for i, text in enumerate(texts)
        ],
    )

    # Stemmed as the chunks were: "runs" and "running" are both "run".
    [best] = await store.query(ref, hybrid(vector(1, 0), "who runs", 1))
    assert best.text == "she was running fast"

    # "cans" stems to "can", an English stopword; the chunks hold "can" too.
    [best] = await store.query(ref, hybrid(vector(1, 0), "cans", 1))
    assert best.text == "recycle tin cans"


async def test_hybrid_search_applies_the_filter_to_both_sides(
    store: PgVectorStore, filtered: IndexRef
) -> None:
    query = replace(
        hybrid(vector(1, 0), "a b c d e", 10),
        filter=retrieval_filter_adapter.validate_python(eq("team", "ingest")),
    )
    assert [c.text for c in await store.query(filtered, query)] == ["b"]


def test_supports_hybrid_search_and_every_filter(store: PgVectorStore) -> None:
    assert store.capabilities.hybrid_search
    assert store.capabilities.filter_ops == frozenset(FilterOp)


METADATA: dict[str, dict[str, Any]] = {
    "a": {"team": "search", "year": 2023, "tags": ["x", "y"], "draft": False, "title": "Hello"},
    "b": {"team": "ingest", "year": 2024.5, "tags": ["y"], "title": "Goodbye"},
    "c": {"team": "search", "year": "2025"},
    "d": {},
    "e": {"team": 7, "tags": "x"},
}
"""Chunk metadata, by chunk text. `c` and `e` have unusual types."""


@pytest.fixture
async def filtered(store: PgVectorStore, vector_db_url: str) -> IndexRef:
    run(vector_db_url, *create_table_sql("filtered", FieldMapping(), 8))
    ref = spec("filtered").index
    ds, doc = new_data_source_id(), new_document_id()
    await store.upsert(
        ref,
        [
            replace(chunk(f"{i:032x}", doc, ds, "v1", name), metadata=metadata)
            for i, (name, metadata) in enumerate(METADATA.items())
        ],
    )
    return ref


def eq(key: str, value: object) -> dict[str, Any]:
    return {"equals": {"key": key, "value": value}}


@pytest.mark.parametrize(
    ("f", "expected"),
    [
        (eq("team", "search"), "ac"),
        (eq("year", 2023.0), "a"),  # numbers compare by value
        (eq("draft", False), "a"),
        (eq("team", 7), "e"),
        (eq("missing", "x"), ""),
        ({"notEquals": {"key": "team", "value": "search"}}, "bde"),  # with those lacking it
        ({"greaterThan": {"key": "year", "value": 2023}}, "b"),  # "2025" is not a number
        ({"greaterThanOrEquals": {"key": "year", "value": 2023}}, "ab"),
        ({"lessThan": {"key": "year", "value": 2024}}, "a"),
        ({"lessThanOrEquals": {"key": "year", "value": 2024.5}}, "ab"),
        ({"in": {"key": "team", "value": ["search", 7]}}, "ace"),
        ({"notIn": {"key": "team", "value": ["search"]}}, "bde"),
        ({"startsWith": {"key": "title", "value": "Hel"}}, "a"),
        ({"startsWith": {"key": "team", "value": "se"}}, "ac"),
        ({"stringContains": {"key": "title", "value": "ood"}}, "b"),
        ({"stringContains": {"key": "tags", "value": "x"}}, "ae"),  # a list member, or a string
        ({"listContains": {"key": "tags", "value": "y"}}, "ab"),
        ({"listContains": {"key": "tags", "value": "x"}}, "a"),  # not the string
        ({"andAll": [eq("team", "search"), {"greaterThan": {"key": "year", "value": 0}}]}, "a"),
        (
            {"orAll": [eq("team", "ingest"), {"listContains": {"key": "tags", "value": "x"}}]},
            "ab",
        ),
        (
            {
                "andAll": [
                    {"orAll": [eq("team", "search"), eq("team", "ingest")]},
                    {"notEquals": {"key": "draft", "value": False}},
                ]
            },
            "bc",
        ),
    ],
)
async def test_filters_on_metadata(
    store: PgVectorStore, filtered: IndexRef, f: dict[str, Any], expected: str
) -> None:
    query = replace(semantic(vector(1, 0), 10), filter=retrieval_filter_adapter.validate_python(f))
    assert "".join(sorted(c.text for c in await store.query(filtered, query))) == expected


async def test_filter_keys_and_values_are_parameters(
    store: PgVectorStore, filtered: IndexRef
) -> None:
    sneaky = "x') OR true OR ('"
    for f in (eq(sneaky, sneaky), {"startsWith": {"key": "title", "value": "%"}}):
        query = replace(
            semantic(vector(1, 0), 10), filter=retrieval_filter_adapter.validate_python(f)
        )
        assert await store.query(filtered, query) == []


@pytest.mark.parametrize("method", ["hnsw", "ivfflat"])
async def test_a_filtered_search_returns_enough_results(
    store: PgVectorStore, vector_db_url: str, method: str
) -> None:
    statements = create_table_sql("sparse", FieldMapping(), 8)
    if method == "ivfflat":
        # Built once the rows are in, so that its lists fit them.
        statements = [s for s in statements if "hnsw" not in s]
    run(vector_db_url, *statements)
    name = vector_db_url.rsplit("/", 1)[1]
    run(vector_db_url, f'ALTER DATABASE "{name}" SET enable_seqscan = off')
    ref = spec("sparse").index
    ds, doc = new_data_source_id(), new_document_id()
    # The matching chunks are the farthest: an HNSW scan of the 40 nearest
    # would find none.
    await store.upsert(
        ref,
        [
            replace(
                chunk(f"{i:032x}", doc, ds, "v1"),
                embedding=vector(1, i),
                metadata={"keep": i >= 90},
            )
            for i in range(100)
        ],
    )

    if method == "ivfflat":
        run(
            vector_db_url,
            'CREATE INDEX ON "sparse" USING ivfflat (embedding vector_cosine_ops)'
            " WITH (lists = 10)",
        )

    query = replace(
        semantic(vector(1, 0), 10),
        filter=retrieval_filter_adapter.validate_python(eq("keep", True)),
    )
    found = await store.query(ref, query)
    assert len(found) == 10
    assert [c.score for c in found] == sorted((c.score for c in found), reverse=True)


async def test_query_failures_are_storage_errors(store: PgVectorStore) -> None:
    with pytest.raises(StorageError):
        await store.query(spec("missing").index, semantic(vector(1, 0), 1))


async def test_document_versions_come_in_pages_of_whole_documents(
    store: PgVectorStore, vector_db_url: str
) -> None:
    run(vector_db_url, *create_table_sql("paged", FieldMapping(), 8))
    ref = spec("paged").index
    ds = new_data_source_id()
    docs = sorted(new_document_id() for _ in range(3))
    records = [
        chunk(f"{i * 10 + v:032x}", doc, ds, f"v{v}")
        for i, doc in enumerate(docs)
        for v in range(2)
    ]
    await store.upsert(ref, records)

    first = await store.document_versions(ref, ds, limit=2)
    assert [v.document_id for v in first] == [docs[0], docs[0], docs[1], docs[1]]
    rest = await store.document_versions(ref, ds, after=docs[1], limit=2)
    assert rest == [StoredDocumentVersion(docs[2], "v0"), StoredDocumentVersion(docs[2], "v1")]
    assert await store.document_versions(ref, ds, after=docs[2]) == []
