import json
import threading
import uuid
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, override

import psycopg
import pytest
from testcontainers.community.postgres import PostgresContainer

ROOT = Path(__file__).resolve().parent.parent

PGVECTOR_IMAGE = "pgvector/pgvector:0.8.2-pg17-bookworm"

SECRETS_AND_INTERNALS = [
    "OPENAI_API_KEY",
    "COHERE_API_KEY",
    "VECTOR_DATABASE_URL",
    "APP_DATABASE_URL",
    "_env",
    "http",
    "localhost",
    '"provider"',
    "search_query",
]
"""Strings from the example config that must never leave the server."""

PLACEHOLDER_ENV = {
    "APP_DATABASE_URL": "postgresql://okb@127.0.0.1:1/unused",
    "VECTOR_DATABASE_URL": "postgresql://okb@127.0.0.1:1/unused",
}
"""Enough environment to build the server from the example config. Nothing
connects unless the app is started."""


def assert_no_leak(path: str, body: str) -> None:
    for s in SECRETS_AND_INTERNALS:
        assert s not in body, f"GET {path} leaks {s!r}: {body}"


@pytest.fixture
def repo_root() -> Path:
    return ROOT


@pytest.fixture
def example_toml() -> str:
    return (ROOT / "okb.example.toml").read_text(encoding="utf-8")


# --------------------------------------------------------------- postgres --


@pytest.fixture(scope="session")
def postgres() -> Iterator[str]:
    """A Postgres server with pgvector, for the whole run. Yields an admin URL."""
    with PostgresContainer(PGVECTOR_IMAGE, driver=None) as container:
        yield container.get_connection_url()


def _fresh_database(admin_url: str) -> str:
    name = f"t_{uuid.uuid4().hex[:12]}"
    with psycopg.connect(admin_url, autocommit=True) as conn:
        conn.execute(f'CREATE DATABASE "{name}"')
    return admin_url.rsplit("/", 1)[0] + f"/{name}"


@pytest.fixture
def new_database(postgres: str) -> Callable[[], str]:
    """Makes empty databases on the shared server; returns their URLs."""
    return lambda: _fresh_database(postgres)


@pytest.fixture
def app_db_url(new_database: Callable[[], str]) -> str:
    """An empty app database."""
    return new_database()


@pytest.fixture
def vector_db_url(new_database: Callable[[], str]) -> str:
    """An empty vector database, separate from the app database."""
    return new_database()


# -------------------------------------------------------- embedding stub --


@dataclass
class StubEmbedder:
    """An OpenAI-compatible `/embeddings` server returning vectors of
    `dimensions`, or `status` with `body` when set."""

    url: str = ""
    dimensions: int = 8
    status: int = 200
    body: str = ""
    headers: dict[str, str] = field(default_factory=dict)
    requests: list[dict[str, Any]] = field(default_factory=list)


@pytest.fixture
def stub_embedder() -> Iterator[StubEmbedder]:
    stub = StubEmbedder()

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers["Content-Length"])
            request = json.loads(self.rfile.read(length))
            request["authorization"] = self.headers.get("Authorization")
            request["path"] = self.path
            stub.requests.append(request)
            if stub.status == 200:
                data = [
                    {"index": i, "embedding": [0.5] * stub.dimensions}
                    for i, _ in enumerate(request["input"])
                ]
                body = stub.body or json.dumps({"data": list(reversed(data))})
            else:
                body = stub.body
            self.send_response(stub.status)
            for name, value in stub.headers.items():
                self.send_header(name, value)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body.encode())))
            self.end_headers()
            self.wfile.write(body.encode())

        @override
        def log_message(self, format: str, *args: Any) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    stub.url = f"http://127.0.0.1:{server.server_address[1]}/v1"
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield stub
    finally:
        server.shutdown()
        server.server_close()
