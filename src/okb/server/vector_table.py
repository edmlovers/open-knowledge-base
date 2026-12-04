"""`okb vector-table`: helps users create the table a knowledge base uses.

okb never creates tables from the server, as with Bedrock's own vector stores.
This prints the recommended schema for review, or applies it.
"""

import argparse
import asyncio
import sys
from collections.abc import Mapping
from typing import Any

from okb.adapters.vector_stores import pgvector
from okb.config import AppConfig
from okb.core.errors import ConfigError
from okb.core.ids import new_knowledge_base_id
from okb.core.model import FieldMapping
from okb.core.vector import IndexRef, IndexSpec
from okb.server.bootstrap import pgvector_store


def add_parser(commands: Any, common: argparse.ArgumentParser) -> None:
    """Adds `vector-table sql` to the `okb` command's subparsers."""
    group = commands.add_parser(
        "vector-table", parents=[common], help="create the table a knowledge base stores chunks in"
    )
    sub = group.add_subparsers(dest="vector_table_command", required=True, metavar="COMMAND")
    sql = sub.add_parser(
        "sql",
        parents=[common],
        help="print the SQL that creates a knowledge base table, or run it",
    )
    sql.add_argument("--table", required=True, help="table to create, as table or schema.table")
    size = sql.add_mutually_exclusive_group(required=True)
    size.add_argument(
        "--embedding-model", help="size the vector column for this catalog embedding model"
    )
    size.add_argument("--dimensions", type=int, help="size the vector column explicitly")
    sql.add_argument(
        "--store", help="vector store from the config; may be left out when there is only one"
    )
    sql.add_argument(
        "--apply",
        action="store_true",
        help="create the table now instead of printing the SQL; runs in one transaction "
        "and checks the result as the server will",
    )
    default = FieldMapping()
    for name in ("primary_key_field", "vector_field", "text_field", "metadata_field"):
        sql.add_argument(f"--{name.replace('_', '-')}", default=getattr(default, name))


def run(config: AppConfig, env: Mapping[str, str], args: argparse.Namespace) -> None:
    dimensions = _dimensions(config, args)
    store_id = _store_id(config, args.store)
    spec = IndexSpec(
        index=IndexRef(
            knowledge_base_id=new_knowledge_base_id(),
            index_name=args.table,
            field_mapping=FieldMapping(
                primary_key_field=args.primary_key_field,
                vector_field=args.vector_field,
                text_field=args.text_field,
                metadata_field=args.metadata_field,
            ),
        ),
        dimensions=dimensions,
    )

    if not args.apply:
        statements = pgvector.create_table_sql(args.table, spec.index.field_mapping, dimensions)
        out = sys.stdout
        out.write(
            f"-- Knowledge base table for vector store {store_id!r} ({dimensions} dimensions).\n"
        )
        out.write("-- Review, then run it, or run this command again with --apply.\n")
        out.write("BEGIN;\n\n")
        for statement in statements:
            out.write(f"{statement};\n\n")
        out.write("COMMIT;\n")
        return

    table = asyncio.run(_apply(pgvector_store(config, store_id, env), spec))
    sys.stdout.write(
        f"created table {table} in vector store {store_id!r} ({dimensions} dimensions); "
        "use it as the table name when you create the knowledge base\n"
    )


async def _apply(store: pgvector.PgVectorStore, spec: IndexSpec) -> str:
    await store.open()
    try:
        await store.create_table(spec)
        return await store.check_index(spec)
    finally:
        await store.close()


def _dimensions(config: AppConfig, args: argparse.Namespace) -> int:
    if args.embedding_model is None:
        return int(args.dimensions)
    model = config.embedding_model(args.embedding_model)
    if model is None:
        raise ConfigError(f"unknown embedding model {args.embedding_model!r}")
    return model.dimensions


def _store_id(config: AppConfig, requested: str | None) -> str:
    if requested is not None:
        if requested not in config.vector_stores:
            raise ConfigError(f"unknown vector store {requested!r}")
        return requested
    stores = list(config.vector_stores)
    if not stores:
        raise ConfigError("the config declares no vector store")
    if len(stores) > 1:
        raise ConfigError("the config declares several vector stores; choose one with --store")
    return stores[0]
