import json
import threading
import time
import uuid
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from datetime import UTC, datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, override

import psycopg
import pytest
from botocore.session import get_session as botocore_session
from testcontainers.community.postgres import PostgresContainer
from testcontainers.core.container import DockerContainer
from testcontainers.core.image import DockerImage
from testcontainers.core.wait_strategies import LogMessageWaitStrategy

from okb.control_plane.app_db import AppDb
from okb.control_plane.knowledge_bases.postgres import PgKnowledgeBases
from okb.core.ids import new_knowledge_base_id
from okb.core.model import (
    EmbeddingSnapshot,
    KnowledgeBase,
    KnowledgeBaseStatus,
    SearchType,
    StorageConfiguration,
)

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


async def store_a_knowledge_base(app_db_url: str) -> None:
    """Migrates the app database and stores one knowledge base, `docs`, on
    `openai-small` as the example config declares it."""
    now = datetime(2026, 12, 4, tzinfo=UTC)
    db = AppDb(app_db_url, max_size=1)
    await db.open()
    try:
        await db.migrate()
        await PgKnowledgeBases(db.pool).insert(
            KnowledgeBase(
                id=new_knowledge_base_id(),
                name="docs",
                description=None,
                embedding=EmbeddingSnapshot(
                    model_id="openai-small", model="text-embedding-3-small", dimensions=1536
                ),
                storage=StorageConfiguration(vector_store_id="main", index_name="public.docs"),
                default_search_type=SearchType.SEMANTIC,
                status=KnowledgeBaseStatus.ACTIVE,
                created_at=now,
                updated_at=now,
            )
        )
    finally:
        await db.close()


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


# ------------------------------------------------------------------- s3 --

AWS_EMULATOR_PORT = 9297


@dataclass(frozen=True)
class S3Server:
    """An S3 server (AWS Emulator) and the only credentials it accepts."""

    endpoint_url: str
    access_key: str
    secret_key: str
    ca_bundle: str
    """Its self-signed CA certificate, as a file."""

    @property
    def env(self) -> dict[str, str]:
        """okb's environment for the keys `connection_toml` names."""
        return {
            "S3_TEST_ACCESS_KEY_ID": self.access_key,
            "S3_TEST_SECRET_ACCESS_KEY": self.secret_key,
        }

    def connection_toml(self, connection_id: str = "test") -> str:
        """An `[s3_connections.*]` entry for this server."""
        return (
            f"[s3_connections.{connection_id}]\n"
            f'endpoint_url = "{self.endpoint_url}"\n'
            'access_key_id_env = "S3_TEST_ACCESS_KEY_ID"\n'
            'secret_access_key_env = "S3_TEST_SECRET_ACCESS_KEY"\n'
            f'ca_bundle = "{self.ca_bundle}"\n'
        )

    def client(self) -> Any:
        """A synchronous botocore client, for test setup."""
        return botocore_session().create_client(
            "s3",
            endpoint_url=self.endpoint_url,
            region_name="us-east-1",
            aws_access_key_id=self.access_key,
            aws_secret_access_key=self.secret_key,
            verify=self.ca_bundle,
        )

    def create_bucket(self, name: str) -> None:
        self.client().create_bucket(Bucket=name)

    def put(self, bucket: str, objects: dict[str, str | bytes]) -> None:
        client = self.client()
        for key, body in objects.items():
            data = body.encode() if isinstance(body, str) else body
            client.put_object(Bucket=bucket, Key=key, Body=data)

    def delete(self, bucket: str, *keys: str) -> None:
        client = self.client()
        for key in keys:
            client.delete_object(Bucket=bucket, Key=key)


@pytest.fixture(scope="session")
def s3_server(tmp_path_factory: pytest.TempPathFactory) -> Iterator[S3Server]:
    """AWS Emulator for the whole run, built from `tests/aws_emulator`. It checks
    request signatures like S3 and makes new keys each time it starts."""
    with (
        DockerImage(
            ROOT / "tests" / "aws_emulator",
            tag="okb-test-aws-emulator",
            clean_up=False,  # keep it, and its cached layers, for the next run
        ) as image,
        DockerContainer(str(image))
        .with_command(f"-p {AWS_EMULATOR_PORT}")
        .with_exposed_ports(AWS_EMULATOR_PORT)
        .waiting_for(LogMessageWaitStrategy("emulator server information")) as container,
    ):
        files = f"/home/emulator/.aws/emulator/{AWS_EMULATOR_PORT}"

        def read(name: str) -> str:
            code, output = container.exec(["cat", f"{files}/{name}"])
            assert code == 0, output
            return str(output.decode())

        credentials = dict(
            line.replace(" ", "").split("=", 1)
            for line in read("emulator_credentials").splitlines()
            if "=" in line
        )
        ca_bundle = tmp_path_factory.mktemp("aws-emulator") / "ca.pem"
        ca_bundle.write_text(read("ca.pem"))
        host = container.get_container_host_ip()
        port = container.get_exposed_port(AWS_EMULATOR_PORT)
        yield S3Server(
            endpoint_url=f"https://{host}:{port}",
            access_key=credentials["aws_access_key_id"],
            secret_key=credentials["aws_secret_access_key"],
            ca_bundle=str(ca_bundle),
        )


@pytest.fixture
def bucket(s3_server: S3Server) -> str:
    """A new, empty bucket."""
    name = f"t-{uuid.uuid4().hex[:12]}"
    s3_server.create_bucket(name)
    return name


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
    delay: float = 0
    """Seconds each request takes."""
    vectors: Callable[[str], list[float]] | None = None
    """Makes each input's vector; by default every vector is `[0.5, ...]`."""
    requests: list[dict[str, Any]] = field(default_factory=list)
    in_flight: int = 0
    most_in_flight: int = 0
    """The most requests it served at once."""
    lock: threading.Lock = field(default_factory=threading.Lock)


@pytest.fixture
def stub_embedder() -> Iterator[StubEmbedder]:
    stub = StubEmbedder()

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers["Content-Length"])
            request = json.loads(self.rfile.read(length))
            request["authorization"] = self.headers.get("Authorization")
            request["path"] = self.path
            with stub.lock:
                stub.requests.append(request)
                stub.in_flight += 1
                stub.most_in_flight = max(stub.most_in_flight, stub.in_flight)
            time.sleep(stub.delay)
            with stub.lock:
                stub.in_flight -= 1
            if stub.status == 200:
                vector = stub.vectors or (lambda _text: [0.5] * stub.dimensions)
                data = [
                    {"index": i, "embedding": vector(text)}
                    for i, text in enumerate(request["input"])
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
