import psycopg

# ruff: noqa: S608 (the table name is a constant)
import pytest

from okb.control_plane.app_db import MIGRATIONS_TABLE, AppDb, Migration, migrations
from okb.core.errors import ConfigError, StorageError


async def opened(url: str) -> AppDb:
    db = AppDb(url, max_size=2)
    await db.open()
    return db


async def test_migrates_once_then_checks_clean(app_db_url: str) -> None:
    db = await opened(app_db_url)
    try:
        with pytest.raises(ConfigError, match="has not been migrated; run `okb migrate`"):
            await db.check_migrations()
        assert await db.migrate() == len(migrations())
        assert await db.migrate() == 0
        await db.check_migrations()
    finally:
        await db.close()


def execute(url: str, statement: str) -> None:
    with psycopg.connect(url, autocommit=True) as conn:
        conn.execute(statement)


@pytest.mark.parametrize(
    ("tamper", "match"),
    [
        (
            f"DELETE FROM {MIGRATIONS_TABLE}",
            r"3 pending migration\(s\) \(0001_knowledge_bases, 0002_data_sources, 0003_ingestion\)",
        ),
        (
            f"INSERT INTO {MIGRATIONS_TABLE} (version, name, checksum) VALUES (9999, 'x', 'y')",
            "migration 9999, which this okb does not know",
        ),
        (f"UPDATE {MIGRATIONS_TABLE} SET checksum = 'changed'", "0001_knowledge_bases differs"),
    ],
)
async def test_refuses_a_schema_it_does_not_expect(
    app_db_url: str, tamper: str, match: str
) -> None:
    db = await opened(app_db_url)
    try:
        await db.migrate()
        execute(app_db_url, tamper)
        with pytest.raises(ConfigError, match=match):
            await db.check_migrations()
    finally:
        await db.close()


async def test_migrate_refuses_a_newer_schema(app_db_url: str) -> None:
    db = await opened(app_db_url)
    try:
        await db.migrate()
        execute(
            app_db_url,
            f"INSERT INTO {MIGRATIONS_TABLE} (version, name, checksum) VALUES (9999, 'x', 'y')",
        )
        with pytest.raises(ConfigError, match="newer version"):
            await db.migrate()
    finally:
        await db.close()


async def test_a_failing_migration_is_a_storage_error(app_db_url: str) -> None:
    execute(app_db_url, "CREATE TABLE knowledge_bases (id int)")
    db = await opened(app_db_url)
    try:
        with pytest.raises(StorageError, match="migration failed"):
            await db.migrate()
    finally:
        await db.close()


async def test_an_unreachable_database_is_a_storage_error() -> None:
    db = AppDb("postgresql://okb@127.0.0.1:1/x")
    with pytest.raises(StorageError, match="app database"):
        await db.open()


async def test_each_migration_commits_on_its_own(
    app_db_url: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    broken = Migration(9998, "broken", "SELECT nope")
    monkeypatch.setattr("okb.control_plane.app_db.migrations", lambda: [*migrations_before, broken])
    db = await opened(app_db_url)
    try:
        with pytest.raises(StorageError, match='column "nope" does not exist'):
            await db.migrate()
        with psycopg.connect(app_db_url) as conn:
            versions = [v for (v,) in conn.execute(f"SELECT version FROM {MIGRATIONS_TABLE}")]
        assert versions == [m.version for m in migrations_before]
    finally:
        await db.close()


migrations_before = migrations()
