"""`VectorStore` on pgvector.

Each knowledge base uses one table that the user creates beforehand, as with
Bedrock's own vector stores. The server never creates or drops tables;
`create_table_sql` produces the recommended schema for the
`okb vector-table sql` command, which prints it or applies it.

A table has the four mapped columns (primary key, vector, text, metadata) plus
fixed-name bookkeeping columns, an HNSW (or IVFFlat) index on the vector and a
`tsvector` column for the keyword side of hybrid search (fused with RRF).
"""

import logging
import math
import re
from collections.abc import Callable, Iterable
from dataclasses import replace
from typing import Any

import psycopg
from psycopg import sql
from psycopg.types.json import Jsonb
from psycopg_pool import AsyncConnectionPool

from okb.core.errors import InvalidInputError, StorageError, UnsupportedError
from okb.core.filter import AndAll, FilterOp, OrAll, RetrievalFilter, leaf
from okb.core.fusion import DEFAULT_K, reciprocal_rank_fusion
from okb.core.ids import ChunkId, DataSourceId, DocumentId
from okb.core.model import FieldMapping, SearchType
from okb.core.vector import (
    ChunkRecord,
    DeleteDataSource,
    DeleteSelector,
    IndexRef,
    IndexSpec,
    ScoredChunk,
    StoredDocumentVersion,
    VectorQuery,
    VectorStoreCapabilities,
)

log = logging.getLogger(__name__)

CAPABILITIES = VectorStoreCapabilities(hybrid_search=True, filter_ops=frozenset(FilterOp))
"""What the pgvector adapter supports: hybrid search and every filter operator."""

MAX_INDEXED_DIMENSIONS = 2000
"""pgvector's limit for an HNSW or IVFFlat index on a `vector` column."""

SYSTEM_COLUMNS: dict[str, str] = {
    "document_id": "uuid",
    "data_source_id": "uuid",
    "document_version": "text",
    "source_uri": "text",
    "text_search": "tsvector",
}
"""Columns every table has besides the mapped ones, with their types.
Ingestion and `Retrieve` rely on them."""

PRIMARY_KEY_TYPES = ("text", "character varying", "uuid")
"""okb's chunk ids are 32 hex digits, which Postgres also reads as a `uuid`
(the type Bedrock's tables use)."""

DISTANCE_OPS = "vector_cosine_ops"
"""okb ranks chunks by cosine distance (`<=>`), so the vector index must be
built with this operator class or searches cannot use it."""

DEFAULT_EF_SEARCH = 40
"""pgvector's default `hnsw.ef_search`: queries asking for more raise it."""

MIN_HYBRID_CANDIDATES = 50
"""Each side of a hybrid search ranks at least this many chunks before fusion,
so a chunk fairly high in both lists is not lost below `numberOfResults` in
either."""

RRF_K = DEFAULT_K

DEFAULT_TEXT_SEARCH_CONFIG = "simple"
"""The text search config of `create_table_sql`'s `text_search`, and the one
used when a table's config cannot be read from its generation expression."""

_TEXT_SEARCH_CONFIG = re.compile(r"to_tsvector\('([a-z_][a-z0-9_.]*)'::regconfig")

KEYWORD_QUERY_SQL = (
    "SELECT coalesce(string_agg("
    # Quote each lexeme ('' and \\ escaped), so no word is read as an operator.
    r"'''' || replace(replace(l, '\', '\\'), '''', '''''') || '''', ' | '), '')"
    " FROM (SELECT DISTINCT l"
    "  FROM unnest(tsvector_to_array(to_tsvector('simple', %(text)s))) AS w,"
    "   unnest(tsvector_to_array(to_tsvector(%(config)s::regconfig, w))) AS l"
    "  WHERE ts_lexize('english_stem', w) IS DISTINCT FROM '{}') AS words"
)
"""The query text as a `tsquery` matching any of its words, parsed with the
table's config. English stopwords (which `english_stem` lexizes to nothing)
are left out, before stemming: they match most chunks, which makes ranking
slow and noisy. On tables of another language, words spelled like English
stopwords are left out too. `''` if no word is left."""

_IDENTIFIER = re.compile(r"[a-z_][a-z0-9_]{0,62}")


def create_table_sql(table: str, fields: FieldMapping, dimensions: int) -> list[str]:
    """The recommended table for a knowledge base, as SQL statements to run in
    order (in one transaction)."""
    check_names(table, fields)
    check_dimensions(dimensions)
    t = _quote_table(table)
    pk, vector, text, metadata = (
        _quote(fields.primary_key_field),
        _quote(fields.vector_field),
        _quote(fields.text_field),
        _quote(fields.metadata_field),
    )
    return [
        "CREATE EXTENSION IF NOT EXISTS vector",
        (
            f"CREATE TABLE {t} (\n"
            f"    {pk} text PRIMARY KEY,\n"
            "    document_id uuid NOT NULL,\n"
            "    data_source_id uuid NOT NULL,\n"
            "    document_version text NOT NULL,\n"
            "    source_uri text NOT NULL,\n"
            f"    {text} text NOT NULL,\n"
            f"    {vector} vector({dimensions}) NOT NULL,\n"
            f"    {metadata} jsonb NOT NULL DEFAULT '{{}}',\n"
            f"    text_search tsvector GENERATED ALWAYS AS (to_tsvector('simple', {text})) STORED\n"
            ")"
        ),
        # Unnamed: Postgres picks a free name in the table's schema.
        f"CREATE INDEX ON {t} USING hnsw ({vector} {DISTANCE_OPS})",
        f"CREATE INDEX ON {t} USING gin (text_search)",
        f"CREATE INDEX ON {t} (data_source_id, document_id)",
    ]


class PgVectorStore:
    """A pgvector database declared under `[vector_stores.<id>]`."""

    def __init__(self, pool: AsyncConnectionPool, *, store_id: str | None = None) -> None:
        self._pool = pool
        self._store_id = store_id
        """The store's catalog id, for the commands error messages suggest."""
        self._text_search_configs: dict[str, str] = {}
        """Each table's `text_search` config, by table name, read once."""

    @classmethod
    def lazy(cls, url: str, *, store_id: str | None = None, timeout: float = 10.0) -> PgVectorStore:
        """A store whose pool opens with `open()`, so nothing connects yet.
        `timeout` bounds the wait for a connection."""
        return cls(
            AsyncConnectionPool(url, min_size=0, max_size=10, timeout=timeout, open=False),
            store_id=store_id,
        )

    async def open(self) -> None:
        # Connections are made on first use, so the server starts while the
        # store is down.
        await self._pool.open(wait=False)

    async def close(self) -> None:
        await self._pool.close()

    @property
    def capabilities(self) -> VectorStoreCapabilities:
        return CAPABILITIES

    async def create_table(self, spec: IndexSpec) -> None:
        """Runs `create_table_sql` in one transaction. For the CLI's `--apply`;
        the server never calls it."""
        statements = create_table_sql(
            spec.index.index_name, spec.index.field_mapping, spec.dimensions
        )
        try:
            async with self._pool.connection() as conn, conn.transaction():
                for statement in statements:
                    await conn.execute(sql.SQL(statement))
        except psycopg.Error as e:
            raise _storage_error(e) from e

    async def check_index(self, spec: IndexSpec) -> str:
        fields = spec.index.field_mapping
        check_names(spec.index.index_name, fields)
        check_dimensions(spec.dimensions)
        try:
            async with self._pool.connection() as conn:
                return await self._check_index(conn, spec)
        except psycopg.Error as e:
            raise _storage_error(e) from e

    async def _check_index(self, conn: psycopg.AsyncConnection, spec: IndexSpec) -> str:
        fields = spec.index.field_mapping
        # Resolve the name as Postgres does (search_path included), so `docs`
        # and `public.docs` are recognised as one table.
        row = await (
            await conn.execute(
                "SELECT c.oid, n.nspname::text, c.relname::text"
                " FROM pg_class c JOIN pg_namespace n ON n.oid = c.relnamespace"
                " WHERE c.oid = to_regclass(%s) AND c.relkind IN ('r', 'p')",
                (spec.index.index_name,),
            )
        ).fetchone()
        if row is None:
            raise InvalidInputError(
                f"table {spec.index.index_name} does not exist in the vector store; "
                f"create it first, for example with `{self._create_command(spec)}`"
            )
        oid, schema, name = row
        table = f"{schema}.{name}"
        # The schema comes from the search_path, which the name check above
        # never saw; the stored name must be as safe as a typed one.
        try:
            check_names(table, fields)
        except InvalidInputError:
            raise InvalidInputError(
                f"table {spec.index.index_name} resolves to {table!r}; okb needs plain "
                "lowercase schema and table names, so name it as schema.table with such names"
            ) from None

        columns = await (
            await conn.execute(
                "SELECT attname::text, format_type(atttypid, atttypmod) FROM pg_attribute"
                " WHERE attrelid = %s AND attnum > 0 AND NOT attisdropped",
                (oid,),
            )
        ).fetchall()
        check_columns(table, fields, spec.dimensions, dict(columns))

        primary_key = await (
            await conn.execute(
                "SELECT a.attname::text FROM pg_index i"
                " JOIN pg_attribute a ON a.attrelid = i.indrelid AND a.attnum = i.indkey[0]"
                " WHERE i.indrelid = %s AND i.indisprimary AND i.indnatts = 1",
                (oid,),
            )
        ).fetchone()
        if primary_key is None or primary_key[0] != fields.primary_key_field:
            raise InvalidInputError(
                f"table {table}: column {fields.primary_key_field} must be the table's "
                "primary key, on its own"
            )

        # Keyword search reads text_search; if nothing fills it, hybrid
        # searches silently match nothing.
        if not await _exists(
            conn,
            "SELECT 1 FROM pg_attribute g"
            " JOIN pg_attrdef e ON e.adrelid = g.attrelid AND e.adnum = g.attnum"
            " JOIN pg_attribute t ON t.attrelid = g.attrelid"
            # The generation expression depends on each column it reads.
            " JOIN pg_depend d ON d.classid = 'pg_attrdef'::regclass AND d.objid = e.oid"
            "   AND d.refclassid = 'pg_class'::regclass"
            "   AND d.refobjid = t.attrelid AND d.refobjsubid = t.attnum"
            " WHERE g.attrelid = %s AND g.attname = 'text_search'"
            "   AND g.attgenerated = 's' AND t.attname = %s",
            (oid, fields.text_field),
        ):
            text = fields.text_field
            raise InvalidInputError(
                f"table {table}: text_search must be generated from {text}, for example "
                f"text_search tsvector GENERATED ALWAYS AS (to_tsvector('simple', {text})) STORED"
            )

        # Without an approximate index on the distance okb uses, every search
        # scans the whole table.
        if not await _exists(
            conn,
            "SELECT 1 FROM pg_index i"
            " JOIN pg_class c ON c.oid = i.indexrelid"
            " JOIN pg_am am ON am.oid = c.relam"
            " JOIN pg_opclass op ON op.oid = i.indclass[0]"
            " JOIN pg_attribute a ON a.attrelid = i.indrelid AND a.attnum = i.indkey[0]"
            " WHERE i.indrelid = %s AND a.attname = %s"
            "   AND am.amname IN ('hnsw', 'ivfflat') AND op.opcname = %s",
            (oid, fields.vector_field, DISTANCE_OPS),
        ):
            vector = fields.vector_field
            raise InvalidInputError(
                f"table {table} has no HNSW or IVFFlat index on {vector} with {DISTANCE_OPS} "
                "(okb searches by cosine distance); create one, for example "
                f"CREATE INDEX ON {table} USING hnsw ({vector} {DISTANCE_OPS})"
            )
        return table

    def _create_command(self, spec: IndexSpec) -> str:
        """The `okb` command that creates a table for this spec."""
        parts = [
            f"okb vector-table sql --table {spec.index.index_name} --dimensions {spec.dimensions}"
        ]
        if self._store_id is not None:
            parts.append(f"--store {self._store_id}")
        default = FieldMapping()
        for name in ("primary_key_field", "vector_field", "text_field", "metadata_field"):
            value = getattr(spec.index.field_mapping, name)
            if value != getattr(default, name):
                parts.append(f"--{name.replace('_', '-')} {value}")
        return " ".join(parts)

    async def upsert(self, index: IndexRef, chunks: list[ChunkRecord]) -> None:
        if not chunks:
            return
        f = index.field_mapping
        check_names(index.index_name, f)
        columns = [
            _quote(f.primary_key_field),
            "document_id",
            "data_source_id",
            "document_version",
            "source_uri",
            _quote(f.text_field),
            _quote(f.vector_field),
            _quote(f.metadata_field),
        ]
        updates = ", ".join(f"{c} = EXCLUDED.{c}" for c in columns[1:])
        query = (
            f"INSERT INTO {_quote_table(index.index_name)} ({', '.join(columns)})"  # noqa: S608 (checked names)
            " VALUES (%s, %s, %s, %s, %s, %s, %s::vector, %s)"
            f" ON CONFLICT ({columns[0]}) DO UPDATE SET {updates}"
        )
        rows = [
            (
                c.id,
                c.document_id,
                c.data_source_id,
                c.document_version,
                c.source_uri,
                c.text,
                _vector(c.embedding),
                Jsonb(c.metadata),
            )
            for c in chunks
        ]
        try:
            async with self._pool.connection() as conn, conn.transaction(), conn.cursor() as cur:
                await cur.executemany(sql.SQL(query), rows)
        except psycopg.Error as e:
            raise _storage_error(e) from e

    async def delete(self, index: IndexRef, selector: DeleteSelector) -> int:
        check_names(index.index_name, index.field_mapping)
        table = _quote_table(index.index_name)
        params: tuple[object, ...]
        if isinstance(selector, DeleteDataSource):
            where, params = "data_source_id = %s", (selector.data_source_id,)
        elif selector.keep_version is None:
            where, params = "document_id = %s", (selector.document_id,)
        else:
            where = "document_id = %s AND document_version <> %s"
            params = (selector.document_id, selector.keep_version)
        try:
            async with self._pool.connection() as conn:
                cursor = await conn.execute(
                    sql.SQL(f"DELETE FROM {table} WHERE {where}"),  # noqa: S608 (checked names)
                    params,
                )
                return cursor.rowcount
        except psycopg.Error as e:
            raise _storage_error(e) from e

    async def query(self, index: IndexRef, query: VectorQuery) -> list[ScoredChunk]:
        """The chunks that best match the query, best first.

        A semantic search ranks chunks by cosine distance to the query vector.
        Its score is `1 - distance / 2`, the cosine similarity mapped to [0, 1]
        as OpenSearch's `cosinesimil` space (Bedrock's default store) scores it.

        A hybrid search also ranks the chunks whose `text_search` matches any
        word of the query text but English stopwords (by `ts_rank_cd`), parsing
        it with `text_search`'s own config, with the same filter, and fuses
        both lists with Reciprocal Rank Fusion. Its score is the RRF score
        divided by the best possible one, so it is in [0, 1] as well: 1 for a
        chunk first in both lists, or first in the vector list when no chunk
        has a query word.
        """
        f = index.field_mapping
        check_names(index.index_name, f)
        hybrid = query.search_type is SearchType.HYBRID
        candidates = max(query.limit, MIN_HYBRID_CANDIDATES) if hybrid else query.limit
        search = _Search(index, query.filter, candidates)
        try:
            async with self._pool.connection() as conn, conn.transaction():
                # An HNSW scan returns at most `ef_search` rows (40 by default).
                await conn.execute(
                    "SELECT set_config('hnsw.ef_search', %s, true)",
                    (str(max(DEFAULT_EF_SEARCH, candidates)),),
                )
                if query.filter is not None:
                    await _scan_until_enough(conn)
                nearest = await search.rows(conn, search.nearest(query.embedding))
                if not hybrid:
                    return [
                        _scored(row, 1.0 - distance / 2.0)
                        for *row, distance in nearest[: query.limit]
                        # A zero vector has no direction: its distance is NaN (sorted last).
                        if not math.isnan(distance)
                    ]
                matching = await self._keyword_rows(conn, index.index_name, search, query.text)
        except psycopg.Error as e:
            raise _storage_error(e) from e
        return _fuse(
            [
                [_scored(row, 0.0) for *row, distance in nearest if not math.isnan(distance)],
                [_scored(row, 0.0) for *row, _rank in matching],
            ],
            query.limit,
        )

    async def _keyword_rows(
        self, conn: psycopg.AsyncConnection, table: str, search: _Search, text: str
    ) -> list[tuple[Any, ...]]:
        config = await self._text_search_config(conn, table)
        row = await (
            await conn.execute(KEYWORD_QUERY_SQL, {"config": config, "text": text})
        ).fetchone()
        words = row[0] if row else ""
        if not words:
            return []
        return await search.rows(conn, search.keyword(words))

    async def _text_search_config(self, conn: psycopg.AsyncConnection, table: str) -> str:
        """The config in `text_search`'s generation expression, so query words
        are parsed (and stemmed) as the chunks' words were."""
        config = self._text_search_configs.get(table)
        if config is None:
            row = await (
                await conn.execute(
                    "SELECT pg_get_expr(e.adbin, e.adrelid) FROM pg_attrdef e"
                    " JOIN pg_attribute a ON a.attrelid = e.adrelid AND a.attnum = e.adnum"
                    " WHERE e.adrelid = to_regclass(%s) AND a.attname = 'text_search'",
                    (table,),
                )
            ).fetchone()
            found = _TEXT_SEARCH_CONFIG.search(row[0]) if row else None
            config = found.group(1) if found else DEFAULT_TEXT_SEARCH_CONFIG
            self._text_search_configs[table] = config
        return config

    async def document_versions(
        self,
        index: IndexRef,
        data_source_id: DataSourceId,
        *,
        after: DocumentId | None = None,
        limit: int = 1000,
    ) -> list[StoredDocumentVersion]:
        check_names(index.index_name, index.field_mapping)
        table = _quote_table(index.index_name)
        query = (
            "SELECT DISTINCT document_id, document_version"  # noqa: S608 (checked names)
            f" FROM {table} WHERE data_source_id = %(ds)s AND document_id IN ("
            f"   SELECT DISTINCT document_id FROM {table} WHERE data_source_id = %(ds)s"
            "    AND (%(after)s::uuid IS NULL OR document_id > %(after)s)"
            "    ORDER BY document_id LIMIT %(limit)s"
            ") ORDER BY document_id, document_version"
        )
        try:
            async with self._pool.connection() as conn:
                cursor = await conn.execute(
                    sql.SQL(query), {"ds": data_source_id, "after": after, "limit": limit}
                )
                rows = await cursor.fetchall()
        except psycopg.Error as e:
            raise _storage_error(e) from e
        return [
            StoredDocumentVersion(document_id=DocumentId(doc_id), document_version=version)
            for doc_id, version in rows
        ]


class _Search:
    """The SQL of one side of a search: the chunks of a table, filtered, best
    first, with the value they are ranked by as the last column."""

    def __init__(self, index: IndexRef, f: RetrievalFilter | None, limit: int) -> None:
        self._fields = index.field_mapping
        self._table = _quote_table(index.index_name)
        self._limit = limit
        self._where = "true"
        self._params: dict[str, object] = {}
        if f is not None:
            condition = FilterSql(_quote(self._fields.metadata_field))
            self._where = condition.condition(f)
            self._params = condition.params

    def nearest(self, embedding: list[float]) -> tuple[str, dict[str, object]]:
        """By cosine distance, nearest first."""
        rank = f"{_quote(self._fields.vector_field)} <=> %(vector)s::vector"
        statement = self._select(rank, self._where, "ASC")
        # An IVFFlat iterative scan (filtered searches) may return rows
        # slightly out of order.
        statement = f"WITH found AS MATERIALIZED ({statement}) SELECT * FROM found ORDER BY rank"  # noqa: S608 (checked names)
        return statement, {"vector": _vector(embedding)}

    def keyword(self, words: str) -> tuple[str, dict[str, object]]:
        """Chunks matching `words` (a `tsquery`), by `ts_rank_cd`, best first;
        ties by primary key, so the same chunks make the cut every time."""
        statement = self._select(
            "ts_rank_cd(text_search, %(words)s::tsquery)",
            f"text_search @@ %(words)s::tsquery AND {self._where}",
            f"DESC, {_quote(self._fields.primary_key_field)}",
        )
        return statement, {"words": words}

    def _select(self, rank: str, where: str, order: str) -> str:
        f = self._fields
        return (
            # A `uuid` key reads back as 8-4-4-4-12; okb's ids are the bare 32 digits.
            f"SELECT replace({_quote(f.primary_key_field)}::text, '-', ''),"  # noqa: S608 (checked names)
            " document_id, data_source_id,"
            f" source_uri, {_quote(f.text_field)}, {_quote(f.metadata_field)}, {rank} AS rank"
            f" FROM {self._table} WHERE {where}"
            f" ORDER BY rank {order} LIMIT %(limit)s"
        )

    async def rows(
        self, conn: psycopg.AsyncConnection, search: tuple[str, dict[str, object]]
    ) -> list[tuple[Any, ...]]:
        statement, params = search
        cursor = await conn.execute(
            sql.SQL(statement), {**self._params, **params, "limit": self._limit}
        )
        return await cursor.fetchall()


def _scored(row: list[Any], score: float) -> ScoredChunk:
    chunk_id, doc_id, ds_id, uri, text, metadata = row
    return ScoredChunk(
        id=ChunkId(chunk_id),
        document_id=DocumentId(doc_id),
        data_source_id=DataSourceId(ds_id),
        source_uri=uri,
        text=text,
        metadata=metadata,
        score=score,
    )


def _fuse(lists: list[list[ScoredChunk]], limit: int) -> list[ScoredChunk]:
    """The best `limit` chunks of the ranked lists by RRF, scored in [0, 1]:
    1 for a chunk first in every list that found anything."""
    chunks = {c.id: c for ranked in lists for c in ranked}
    best = max(1, sum(1 for ranked in lists if ranked)) / (RRF_K + 1)
    fused = reciprocal_rank_fusion(([c.id for c in ranked] for ranked in lists), k=RRF_K)
    return [replace(chunks[chunk_id], score=score / best) for chunk_id, score in fused[:limit]]


async def _scan_until_enough(conn: psycopg.AsyncConnection) -> None:
    """Makes a filtered index scan go on until it finds enough matching rows,
    rather than filter only the rows it would scan without a filter: the
    `ef_search` nearest (HNSW) or the probed lists (IVFFlat). Needs pgvector
    0.8; with an older one, filtered searches may return fewer results."""
    try:
        async with conn.transaction():  # a savepoint: a failure leaves the query's open
            await conn.execute(
                "SELECT set_config('hnsw.iterative_scan', 'strict_order', true),"
                " set_config('ivfflat.iterative_scan', 'relaxed_order', true)"
            )
    except psycopg.Error as e:
        log.warning("filtered searches may return fewer results (pgvector < 0.8?): %s", e)


class FilterSql:
    """A `RetrievalFilter` as a SQL condition on the metadata column (`jsonb`).

    Keys and values are bound as named parameters (`params`), never written
    into the SQL. Every condition is true or false, never null, so negations
    match the chunks that lack the key, as in Bedrock.
    """

    def __init__(self, column: str) -> None:
        self._column = column
        """Quoted."""
        self.params: dict[str, object] = {}

    def condition(self, f: RetrievalFilter) -> str:
        match f:
            case AndAll(and_all=children):
                return "(" + " AND ".join(self.condition(c) for c in children) + ")"
            case OrAll(or_all=children):
                return "(" + " OR ".join(self.condition(c) for c in children) + ")"
            case _:
                op, a = leaf(f)
                attr = self._attribute(a.key)
                return _LEAF_SQL[op](attr, lambda cast: self._param(a.value, cast))

    def _attribute(self, key: str) -> str:
        return f"({self._column} -> {self._param(key, 'text')})"

    def _param(self, value: object, cast: str) -> str:
        name = f"f{len(self.params)}"
        self.params[name] = Jsonb(value) if cast == "jsonb" else value
        return f"%({name})s::{cast}"


type _Bind = Callable[[str], str]
"""Binds the filter's value as a parameter cast to the given type; returns
the placeholder."""


def _equals(attr: str, bind: _Bind) -> str:
    # jsonb compares numbers by value: 1 equals 1.0.
    return f"coalesce({attr} = {bind('jsonb')}, false)"


def _in(attr: str, bind: _Bind) -> str:
    return f"coalesce({bind('jsonb')} @> jsonb_build_array({attr}), false)"


def _compare(op: str) -> Callable[[str, _Bind], str]:
    def compare(attr: str, bind: _Bind) -> str:
        # CASE, not AND: Postgres may evaluate either side of an AND first,
        # and casting a string to numeric fails.
        return (
            f"(CASE WHEN jsonb_typeof({attr}) = 'number'"
            f" THEN ({attr})::numeric {op} {bind('numeric')} ELSE false END)"
        )

    return compare


def _starts_with(attr: str, bind: _Bind) -> str:
    return (
        f"(CASE WHEN jsonb_typeof({attr}) = 'string'"
        f" THEN starts_with({attr} #>> '{{}}', {bind('text')}) ELSE false END)"
    )


def _string_contains(attr: str, bind: _Bind) -> str:
    value = bind("text")
    member = f"jsonb_typeof(e) = 'string' AND strpos(e #>> '{{}}', {value}) > 0"
    return (
        f"(CASE jsonb_typeof({attr})"
        f" WHEN 'string' THEN strpos({attr} #>> '{{}}', {value}) > 0"
        f" WHEN 'array' THEN EXISTS (SELECT FROM jsonb_array_elements({attr}) e WHERE {member})"
        " ELSE false END)"
    )


def _list_contains(attr: str, bind: _Bind) -> str:
    return (
        f"(CASE WHEN jsonb_typeof({attr}) = 'array'"
        f" THEN {attr} @> jsonb_build_array({bind('jsonb')}) ELSE false END)"
    )


_LEAF_SQL: dict[FilterOp, Callable[[str, _Bind], str]] = {
    FilterOp.EQUALS: _equals,
    FilterOp.NOT_EQUALS: lambda attr, bind: f"NOT {_equals(attr, bind)}",
    FilterOp.GREATER_THAN: _compare(">"),
    FilterOp.GREATER_THAN_OR_EQUALS: _compare(">="),
    FilterOp.LESS_THAN: _compare("<"),
    FilterOp.LESS_THAN_OR_EQUALS: _compare("<="),
    FilterOp.IN: _in,
    FilterOp.NOT_IN: lambda attr, bind: f"NOT {_in(attr, bind)}",
    FilterOp.STARTS_WITH: _starts_with,
    FilterOp.STRING_CONTAINS: _string_contains,
    FilterOp.LIST_CONTAINS: _list_contains,
}
"""Each leaf operator's condition on an attribute (a `jsonb` expression)."""


def _vector(values: list[float]) -> str:
    """pgvector's text form, `[1.0,2.0]`; `repr` keeps every digit of a float."""
    return "[" + ",".join(repr(float(v)) for v in values) + "]"


async def _exists(conn: psycopg.AsyncConnection, query: str, params: tuple[object, ...]) -> bool:
    row = await (await conn.execute(f"SELECT EXISTS ({query})", params)).fetchone()
    return bool(row and row[0])


def check_columns(
    table: str, fields: FieldMapping, dimensions: int, columns: dict[str, str]
) -> None:
    """Every column okb uses must exist with the right type."""
    expected: Iterable[tuple[str, tuple[str, ...]]] = [
        (fields.primary_key_field, PRIMARY_KEY_TYPES),
        (fields.vector_field, (f"vector({dimensions})",)),
        (fields.text_field, ("text",)),
        (fields.metadata_field, ("jsonb",)),
        *((name, (type_,)) for name, type_ in SYSTEM_COLUMNS.items()),
    ]
    for column, types in expected:
        actual = columns.get(column)
        if actual is None:
            raise InvalidInputError(f"table {table} has no column {column} ({' or '.join(types)})")
        if actual not in types:
            raise InvalidInputError(
                f"table {table}: column {column} is {actual}, expected {' or '.join(types)}"
            )


def check_dimensions(dimensions: int) -> None:
    if not 1 <= dimensions <= MAX_INDEXED_DIMENSIONS:
        raise UnsupportedError(
            f"pgvector can index 1 to {MAX_INDEXED_DIMENSIONS} dimensions; "
            f"the model has {dimensions}"
        )


def check_names(table: str, fields: FieldMapping) -> None:
    """Table and column names are interpolated into SQL, so they are restricted
    to plain lowercase identifiers (and quoted as well). A table may be
    qualified with its schema: `schema.table`."""
    parts = table.split(".")
    if len(parts) > 2:
        raise InvalidInputError(f"table {table!r}: use `table` or `schema.table`")
    for part in parts:
        _check_identifier(part)

    mapped = [
        fields.primary_key_field,
        fields.vector_field,
        fields.text_field,
        fields.metadata_field,
    ]
    for i, name in enumerate(mapped):
        _check_identifier(name)
        if name in SYSTEM_COLUMNS:
            raise InvalidInputError(f"field name {name!r} is reserved by okb")
        if name in mapped[:i]:
            raise InvalidInputError(
                f"field {name!r} is mapped twice; each field needs its own column"
            )


def _check_identifier(name: str) -> None:
    if not _IDENTIFIER.fullmatch(name):
        raise InvalidInputError(
            f"{name!r} is not a valid name: use lowercase letters, digits and _, "
            "starting with a letter or _, up to 63 characters"
        )


def _quote(identifier: str) -> str:
    return '"' + identifier.replace('"', '""') + '"'


def _quote_table(table: str) -> str:
    return ".".join(_quote(part) for part in table.split("."))


def _storage_error(e: psycopg.Error) -> StorageError:
    return StorageError(f"vector store: {e}", retryable=isinstance(e, psycopg.OperationalError))
