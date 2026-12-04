import os
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from okb.config import AppConfig
from okb.core.errors import ConfigError
from okb.server import create_app, openapi_json
from okb.server.bootstrap import pgvector_store
from okb.server.errors import describe_validation_errors
from tests.conftest import PLACEHOLDER_ENV, assert_no_leak


def test_healthz(example_toml: str) -> None:
    res = TestClient(create_app(AppConfig.from_toml_str(example_toml), PLACEHOLDER_ENV)).get(
        "/healthz"
    )
    assert (res.status_code, res.text) == (200, "ok")


def test_serves_openapi_document(example_toml: str) -> None:
    client = TestClient(create_app(AppConfig.from_toml_str(example_toml), PLACEHOLDER_ENV))
    res = client.get("/v1/openapi.json")
    assert_no_leak("/v1/openapi.json", res.text)
    paths = res.json()["paths"]
    assert set(paths) >= {
        "/v1/embedding-models",
        "/v1/rerank-models",
        "/v1/vector-stores",
        "/v1/knowledge-bases",
    }


def test_committed_openapi_document_is_current(repo_root: Path) -> None:
    """The UI generates its API client from `ui/openapi.json`. This keeps the
    committed file equal to what the server code produces."""
    path = repo_root / "ui" / "openapi.json"
    generated = openapi_json()
    if os.environ.get("OKB_UPDATE_OPENAPI"):
        path.write_text(generated, encoding="utf-8")
        return
    committed = path.read_text(encoding="utf-8") if path.exists() else ""
    assert committed == generated, (
        "ui/openapi.json is out of date; run `make openapi` (or `uv run okb openapi`)"
    )


def test_needs_the_vector_store_url(example_toml: str) -> None:
    env = {"APP_DATABASE_URL": "postgresql://x"}
    with pytest.raises(ConfigError, match="vector store 'main': environment variable"):
        create_app(AppConfig.from_toml_str(example_toml), env)


def test_unknown_vector_store(example_toml: str) -> None:
    with pytest.raises(ConfigError, match="unknown vector store 'nope'"):
        pgvector_store(AppConfig.from_toml_str(example_toml), "nope", PLACEHOLDER_ENV)


def test_describes_validation_errors() -> None:
    assert describe_validation_errors([]) == "invalid request"
    assert describe_validation_errors([{"loc": ("body",), "msg": "bad"}]) == "bad"
