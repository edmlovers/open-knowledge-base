"""The app database (Postgres): the control plane's state, never chunks. Each
feature's repository lives next to the feature, in its `postgres.py`.

The schema is managed by the SQL files in `migrations/`, applied only by an
explicit `okb migrate`. The server checks at startup that every migration has
been applied and refuses to start otherwise.
"""

import hashlib
import re
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from importlib.resources import files
from typing import Any

import psycopg
from psycopg import sql
from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool

from okb.core.errors import ConfigError, StorageError

MIGRATIONS_TABLE = "okb_schema_migrations"

_MIGRATION_FILE = re.compile(r"(\d{4})_([a-z0-9_]+)\.sql")

_LOCK_ID = 0x6F6B62_6D696772  # "okbmigr": one `okb migrate` at a time


@dataclass(frozen=True, slots=True)
class Migration:
    version: int
    name: str
    sql: str

    @property
    def checksum(self) -> str:
        return hashlib.sha256(self.sql.encode()).hexdigest()


def migrations() -> list[Migration]:
    """The migrations this build ships, oldest first."""
    found = []
    for entry in files("okb.control_plane.migrations").iterdir():
        match = _MIGRATION_FILE.fullmatch(entry.name)
        if match:
            found.append(Migration(int(match[1]), match[2], entry.read_text(encoding="utf-8")))
    return sorted(found, key=lambda m: m.version)


class AppDb:
    """A connection pool to the app database. Nothing connects before `open()`."""

    def __init__(self, url: str, *, max_size: int = 10) -> None:
        self._url = url
        self.pool = AsyncConnectionPool(url, min_size=1, max_size=max_size, open=False)

    async def open(self) -> None:
        """Opens the pool, failing if the database cannot be reached."""
        try:
            await self.pool.open(wait=True, timeout=10)
        except psycopg.Error as e:
            raise storage_error(e) from e

    async def close(self) -> None:
        await self.pool.close()

    async def migrate(self) -> int:
        """Applies the pending migrations, each in its own transaction. Returns how
        many were applied. Fails on the checks `check_migrations` makes.

        Uses its own autocommit connection, so each `transaction()` below is a
        real transaction rather than a savepoint in a shared one, and a failing
        migration leaves the ones before it applied.
        """
        try:
            async with await psycopg.AsyncConnection.connect(self._url, autocommit=True) as conn:
                await conn.execute("SELECT pg_advisory_lock(%s)", (_LOCK_ID,))
                try:
                    await conn.execute(
                        sql.SQL(
                            "CREATE TABLE IF NOT EXISTS {} ("
                            " version integer PRIMARY KEY,"
                            " name text NOT NULL,"
                            " checksum text NOT NULL,"
                            " applied_at timestamptz NOT NULL DEFAULT now())"
                        ).format(sql.Identifier(MIGRATIONS_TABLE))
                    )
                    applied = await _applied(conn)
                    _check_known(applied)
                    count = 0
                    for m in migrations():
                        if m.version in applied:
                            continue
                        async with conn.transaction():
                            await conn.execute(sql.SQL(m.sql))
                            await conn.execute(
                                sql.SQL(
                                    "INSERT INTO {} (version, name, checksum) VALUES (%s, %s, %s)"
                                ).format(sql.Identifier(MIGRATIONS_TABLE)),
                                (m.version, m.name, m.checksum),
                            )
                        count += 1
                    return count
                finally:
                    await conn.execute("SELECT pg_advisory_unlock(%s)", (_LOCK_ID,))
        except psycopg.Error as e:
            raise StorageError(f"app database: migration failed: {e}", retryable=False) from e

    async def check_migrations(self) -> None:
        """Fails unless the schema is exactly what this build expects: every
        migration applied, unchanged, and none this build does not know (a newer
        `okb migrate` followed by a rollback of okb)."""
        try:
            async with self.pool.connection() as conn:
                applied = await _applied(conn)
        except psycopg.errors.UndefinedTable:
            raise ConfigError("the app database has not been migrated; run `okb migrate`") from None
        except psycopg.Error as e:
            raise storage_error(e) from e
        pending = [f"{m.version:04}_{m.name}" for m in migrations() if m.version not in applied]
        if pending:
            raise ConfigError(
                f"the app database has {len(pending)} pending migration(s) "
                f"({', '.join(pending)}); run `okb migrate`"
            )
        _check_known(applied)


async def _applied(conn: psycopg.AsyncConnection) -> dict[int, str]:
    """Applied migrations: version to checksum."""
    cursor = await conn.execute(
        sql.SQL("SELECT version, checksum FROM {}").format(sql.Identifier(MIGRATIONS_TABLE))
    )
    return dict(await cursor.fetchall())


def _check_known(applied: dict[int, str]) -> None:
    known = {m.version: m for m in migrations()}
    for version, checksum in sorted(applied.items()):
        m = known.get(version)
        if m is None:
            raise ConfigError(
                f"the app database has migration {version}, which this okb does not know; "
                "it was migrated by a newer version"
            )
        if m.checksum != checksum:
            raise ConfigError(
                f"migration {version:04}_{m.name} differs from the one applied to the app database"
            )


def storage_error(e: psycopg.Error) -> StorageError:
    """`OperationalError` covers lost connections and pool timeouts: worth retrying."""
    return StorageError(f"app database: {e}", retryable=isinstance(e, psycopg.OperationalError))


@asynccontextmanager
async def connection(pool: AsyncConnectionPool) -> AsyncIterator[psycopg.AsyncConnection]:
    """A pooled connection; database failures surface as `StorageError`.
    Repositories catch the errors they map (unique or foreign key violations)
    inside the block."""
    try:
        async with pool.connection() as conn:
            yield conn
    except psycopg.Error as e:
        raise storage_error(e) from e


async def fetch_all(
    pool: AsyncConnectionPool, query: str, params: tuple[Any, ...]
) -> list[dict[str, Any]]:
    """Runs a query and returns its rows as dicts."""
    async with connection(pool) as conn:
        cursor = conn.cursor(row_factory=dict_row)
        await cursor.execute(query, params)
        return await cursor.fetchall()
