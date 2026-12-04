"""The okb HTTP server and composition root.

This is the only package that instantiates adapters and wires them into the
services. Routes:

- `/healthz`: the process is alive
- `/v1/...`: control plane (knowledge bases, data sources, ingestion jobs,
  catalog), described by OpenAPI
- `/v1/openapi.json`: the OpenAPI document of the control plane
- Bedrock Agent Runtime data plane (`Retrieve`, document ingestion)
- `/`: the UI
"""

import json
import logging
import signal
import threading
from typing import Any

import uvicorn
from fastapi import FastAPI
from fastapi.responses import PlainTextResponse

import okb
from okb.adapters.vector_stores import pgvector
from okb.config import AppConfig
from okb.control_plane.catalog import http as catalog_http
from okb.control_plane.catalog.service import CatalogService
from okb.core.vector import VectorStoreCapabilities
from okb.server import errors

log = logging.getLogger(__name__)

VECTOR_STORE_CAPABILITIES: dict[str, VectorStoreCapabilities] = {
    "pgvector": pgvector.CAPABILITIES,
}
"""What each vector store adapter supports, by config `kind`."""


def create_app(config: AppConfig) -> FastAPI:
    app = FastAPI(
        title="okb control plane",
        description="Manage knowledge bases and read the model catalog.",
        version=okb.__version__,
        license_info={"name": "Apache-2.0", "identifier": "Apache-2.0"},
        openapi_tags=[
            {
                "name": catalog_http.TAG,
                "description": "Options declared by the admin in the config file",
            }
        ],
        openapi_url="/v1/openapi.json",
        docs_url=None,
        redoc_url=None,
    )
    app.state.catalog = CatalogService(config, VECTOR_STORE_CAPABILITIES)
    app.include_router(catalog_http.router, prefix="/v1")
    errors.install(app)

    @app.get("/healthz", response_class=PlainTextResponse, include_in_schema=False)
    def healthz() -> str:
        return "ok"

    return app


def openapi_document() -> dict[str, Any]:
    """The OpenAPI document of the control plane, generated from the handlers.

    It does not depend on the config, so any config will do.
    """
    config = AppConfig.from_dict({"version": 1, "app_db": {"url_env": "APP_DATABASE_URL"}})
    return create_app(config).openapi()


def openapi_json() -> str:
    """`openapi_document()` as the text committed in `ui/openapi.json`."""
    return json.dumps(openapi_document(), indent=2, ensure_ascii=False) + "\n"


def serve(config: AppConfig) -> None:
    """Serves until Ctrl-C / SIGTERM.

    Logging is left to the caller: uvicorn's loggers propagate to the root
    logger instead of installing their own handlers.
    """
    app = create_app(config)
    _treat_stop_signals_as_handled()
    log.info("okb listening on %s", config.server.bind)
    uvicorn.run(app, host=config.server.host, port=config.server.port, log_config=None)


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
