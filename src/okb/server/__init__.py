"""The okb HTTP server and composition root.

This is the only package that instantiates adapters and wires them into the
services. Routes:

- `/healthz`: the process is alive
- `/v1/...`: control plane (knowledge bases, data sources, ingestion jobs,
  catalog), described by OpenAPI
- `/v1/openapi.json`: the OpenAPI document of the control plane
- `/knowledgebases/...`: Bedrock Agent Runtime data plane (`Retrieve`, then
  document ingestion), also in the OpenAPI document
- `/`: the UI
"""

import asyncio
import json
import logging
import signal
import threading
from collections.abc import AsyncIterator, Mapping
from contextlib import AsyncExitStack, asynccontextmanager
from datetime import UTC, datetime
from typing import Any

import uvicorn
from dbos import DBOS
from fastapi import FastAPI
from fastapi.responses import PlainTextResponse

import okb
from okb.adapters import providers
from okb.adapters.parsers import NativeParsers
from okb.adapters.sources.s3 import S3Access
from okb.adapters.tokenizers import Cl100kTokenizer
from okb.adapters.vector_stores import pgvector
from okb.config import AppConfig
from okb.control_plane.app_db import AppDb
from okb.control_plane.catalog import http as catalog_http
from okb.control_plane.catalog.service import CatalogService
from okb.control_plane.data_sources import http as data_sources_http
from okb.control_plane.data_sources.postgres import PgDataSources
from okb.control_plane.data_sources.service import DataSourceService
from okb.control_plane.documents import http as documents_http
from okb.control_plane.documents.postgres import PgDocuments
from okb.control_plane.documents.service import DocumentService
from okb.control_plane.ingestion_jobs import http as ingestion_jobs_http
from okb.control_plane.ingestion_jobs.postgres import PgIngestionJobs
from okb.control_plane.ingestion_jobs.service import IngestionJobService
from okb.control_plane.knowledge_bases import http as knowledge_bases_http
from okb.control_plane.knowledge_bases.postgres import PgKnowledgeBases
from okb.control_plane.knowledge_bases.service import (
    KnowledgeBaseService,
    check_embedding_models,
)
from okb.core.errors import ConfigError, StorageError
from okb.core.vector import VectorStoreCapabilities
from okb.ingest.workflow import SyncDeps, sync_workflows
from okb.query.retrieve import RetrieveService
from okb.server import data_plane, errors
from okb.server.bootstrap import app_db_url, pgvector_store

log = logging.getLogger(__name__)

VECTOR_STORE_CAPABILITIES: dict[str, VectorStoreCapabilities] = {
    "pgvector": pgvector.CAPABILITIES,
}
"""What each vector store adapter supports, by config `kind`."""


def utc_now() -> datetime:
    return datetime.now(UTC)


def check(config: AppConfig) -> None:
    """The wiring checks that need no environment: every declared option has an
    adapter in this build."""
    CatalogService(config, VECTOR_STORE_CAPABILITIES)


def create_app(config: AppConfig, env: Mapping[str, str]) -> FastAPI:
    """The whole server. URLs and secrets are read from `env` now; nothing
    connects until the app starts, when it also refuses to run on an app
    database that is not migrated."""
    db_url = app_db_url(config, env)
    app_db = AppDb(db_url)
    vector_stores = {
        store_id: pgvector_store(config, store_id, env) for store_id in config.vector_stores
    }
    embedders = providers.embedding_models(config, env)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        async with AsyncExitStack() as stack:
            await app_db.open()
            stack.push_async_callback(app_db.close)
            await app_db.check_migrations()
            await app.state.knowledge_bases.check_embedding_models()
            for store in vector_stores.values():
                await store.open()
                stack.push_async_callback(store.close)
            # Last: launching resumes the sync jobs a stop interrupted, which
            # need everything above. Launched on this event loop, DBOS runs
            # them here, where the connection pools live.
            sync_workflows.bind(sync_deps)
            # DBOS logs every schema migration and its own console's address at
            # INFO; okb reports its own progress.
            DBOS(config={"name": "okb", "system_database_url": db_url, "log_level": "WARNING"})
            stack.callback(DBOS.destroy)
            DBOS.launch()
            await sync_workflows.register_queue(config.ingestion.concurrent_documents)
            await sync_workflows.reconcile()
            yield

    app = FastAPI(
        title="okb control plane",
        description="Manage knowledge bases and their data sources, and read the model catalog.",
        version=okb.__version__,
        license_info={"name": "Apache-2.0", "identifier": "Apache-2.0"},
        openapi_tags=[
            {
                "name": knowledge_bases_http.TAG,
                "description": "Knowledge bases and where their chunks are stored",
            },
            {
                "name": data_sources_http.TAG,
                "description": "Where a knowledge base's documents come from",
            },
            {
                "name": ingestion_jobs_http.TAG,
                "description": "Syncs of a data source, run in the background",
            },
            {
                "name": documents_http.TAG,
                "description": "What syncs found in a data source, and how indexing went",
            },
            {
                "name": data_plane.TAG,
                "description": "Bedrock Agent Runtime APIs, for the official AWS SDK",
            },
            {
                "name": catalog_http.TAG,
                "description": "Options declared by the admin in the config file",
            },
        ],
        openapi_url="/v1/openapi.json",
        docs_url=None,
        redoc_url=None,
        lifespan=lifespan,
        # One schema per model: request and response share `FieldMapping`.
        separate_input_output_schemas=False,
    )
    app.state.catalog = CatalogService(config, VECTOR_STORE_CAPABILITIES)
    knowledge_bases = PgKnowledgeBases(app_db.pool)
    app.state.knowledge_bases = KnowledgeBaseService(
        config=config,
        embedders=embedders,
        vector_stores=vector_stores,
        repository=knowledge_bases,
    )
    data_sources = PgDataSources(app_db.pool)
    documents = PgDocuments(app_db.pool)
    jobs = PgIngestionJobs(app_db.pool)
    s3 = S3Access.from_config(config, env)
    app.state.data_sources = DataSourceService(
        knowledge_bases=knowledge_bases,
        repository=data_sources,
        jobs=jobs,
        runner=sync_workflows,
        source_access=s3,
    )
    sync_deps = SyncDeps(
        knowledge_bases=knowledge_bases,
        data_sources=data_sources,
        documents=documents,
        jobs=jobs,
        sources=s3,
        parsers=NativeParsers(),
        tokenizer=Cl100kTokenizer(),
        embedders=embedders,
        vector_stores=vector_stores,
        clock=utc_now,
    )
    app.state.ingestion_jobs = IngestionJobService(
        knowledge_bases=knowledge_bases,
        data_sources=data_sources,
        repository=jobs,
        documents=documents,
        runner=sync_workflows,
    )
    app.state.documents = DocumentService(
        knowledge_bases=knowledge_bases, data_sources=data_sources, repository=documents
    )
    app.include_router(knowledge_bases_http.router, prefix="/v1")
    app.include_router(data_sources_http.router, prefix="/v1")
    app.include_router(ingestion_jobs_http.router, prefix="/v1")
    app.include_router(documents_http.router, prefix="/v1")
    app.include_router(catalog_http.router, prefix="/v1")
    app.state.retrieve = RetrieveService(
        knowledge_bases=knowledge_bases, embedders=embedders, vector_stores=vector_stores
    )
    app.include_router(data_plane.router)
    errors.install(app)

    @app.get("/healthz", response_class=PlainTextResponse, include_in_schema=False)
    def healthz() -> str:
        return "ok"

    return app


def openapi_document() -> dict[str, Any]:
    """The OpenAPI document of the control plane, generated from the handlers.

    It does not depend on the config or the environment, so any will do.
    """
    config = AppConfig.from_dict({"version": 1, "app_db": {"url_env": "APP_DATABASE_URL"}})
    app = create_app(config, {"APP_DATABASE_URL": "postgresql://openapi.invalid/okb"})
    return app.openapi()


def openapi_json() -> str:
    """`openapi_document()` as the text committed in `ui/openapi.json`."""
    return json.dumps(openapi_document(), indent=2, ensure_ascii=False) + "\n"


def serve(config: AppConfig, env: Mapping[str, str]) -> None:
    """Serves until Ctrl-C / SIGTERM.

    Logging is left to the caller: uvicorn's loggers propagate to the root
    logger instead of installing their own handlers.
    """
    app = create_app(config, env)
    # Fail here, with okb's message and exit status, rather than inside
    # uvicorn's startup.
    asyncio.run(_check_app_db(config, app_db_url(config, env)))
    _treat_stop_signals_as_handled()
    log.info("okb listening on %s", config.server.bind)
    uvicorn.run(app, host=config.server.host, port=config.server.port, log_config=None)


def migrate(config: AppConfig, env: Mapping[str, str]) -> int:
    """Applies the pending app database migrations. Returns how many were applied."""

    async def run(url: str) -> int:
        async with _app_db(url) as db:
            return await db.migrate()

    return asyncio.run(run(app_db_url(config, env)))


def check_app_db(config: AppConfig, env: Mapping[str, str]) -> str:
    """`check`'s counterpart for what needs the app database: the knowledge bases
    stored there against the config. Skipped when the database cannot be used yet.
    Returns a line saying what was checked, or why not."""

    async def run(url: str) -> str:
        async with AsyncExitStack() as stack:
            try:
                db = await stack.enter_async_context(_app_db(url))
            except StorageError as e:
                reason = e.message.removeprefix("app database: ")
                return f"not checked: cannot reach it: {reason}"
            try:
                await db.check_migrations()
            except ConfigError as e:
                return f"not checked: {e.message}"
            checked = await _check_knowledge_bases(config, db)
        what = "1 knowledge base matches" if checked == 1 else f"{checked} knowledge bases match"
        return f"ok, {what} the config"

    try:
        url = app_db_url(config, env)
    except ConfigError as e:
        return f"not checked: {e.message}"
    return asyncio.run(run(url))


async def _check_app_db(config: AppConfig, url: str) -> None:
    async with _app_db(url) as db:
        await db.check_migrations()
        await _check_knowledge_bases(config, db)


async def _check_knowledge_bases(config: AppConfig, db: AppDb) -> int:
    """Returns how many knowledge bases were checked."""
    kbs = await PgKnowledgeBases(db.pool).list()
    check_embedding_models(config, kbs)
    return len(kbs)


@asynccontextmanager
async def _app_db(url: str) -> AsyncIterator[AppDb]:
    """A one-connection app database for a command."""
    db = AppDb(url, max_size=1)
    await db.open()
    try:
        yield db
    finally:
        await db.close()


def _treat_stop_signals_as_handled() -> None:
    """Makes a graceful stop on SIGTERM / Ctrl-C exit with status 0.

    After shutting down, uvicorn restores the previous signal handlers and
    re-raises the signal. With the default handlers that kills the process
    (status 143 for SIGTERM); with these no-op ones `serve` simply returns.
    """
    if threading.current_thread() is not threading.main_thread():
        return
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda _signum, _frame: None)
