"""Builds adapters from the config. URLs and secrets come from environment
variables, read through `env`, never from the file."""

from collections.abc import Mapping

from okb.adapters.vector_stores import pgvector
from okb.config import AppConfig
from okb.core.errors import ConfigError


def app_db_url(config: AppConfig, env: Mapping[str, str]) -> str:
    """The app database URL, read from the variable the config names."""
    name = config.app_db.url_env
    url = env.get(name)
    if not url:
        raise ConfigError(f"environment variable {name} is not set (app database URL)")
    return url


def pgvector_store(
    config: AppConfig, store_id: str, env: Mapping[str, str]
) -> pgvector.PgVectorStore:
    """The adapter for one configured store. Nothing connects yet."""
    store = config.vector_stores.get(store_id)
    if store is None:
        raise ConfigError(f"unknown vector store {store_id!r}")
    url = env.get(store.url_env)
    if not url:
        raise ConfigError(
            f"vector store {store_id!r}: environment variable {store.url_env} is not set"
        )
    return pgvector.PgVectorStore.lazy(url, store_id=store_id)
