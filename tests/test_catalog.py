import json
import os
from typing import Any

import pytest
from fastapi.testclient import TestClient

from okb.core.config import AppConfig
from okb.server import create_app, openapi_json

from .conftest import ROOT

# Strings from the example config that must never leave the server.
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


@pytest.fixture
def client(example_toml: str) -> TestClient:
    return TestClient(create_app(AppConfig.from_toml_str(example_toml)))


def get(client: TestClient, path: str) -> Any:
    res = client.get(path)
    assert res.status_code == 200, f"GET {path}"
    for s in SECRETS_AND_INTERNALS:
        assert s not in res.text, f"GET {path} leaks {s!r}: {res.text}"
    return res.json()


def test_lists_embedding_models(client: TestClient) -> None:
    assert get(client, "/v1/embedding-models") == {
        "items": [
            {
                "id": "openai-small",
                "displayName": "OpenAI text-embedding-3-small",
                "dimensions": 1536,
            },
            {"id": "local-nomic", "displayName": "nomic-embed-text (Ollama)", "dimensions": 768},
            {"id": "cohere-embed-v4", "displayName": "Cohere embed v4", "dimensions": 1024},
        ]
    }


def test_lists_rerank_models(client: TestClient) -> None:
    assert get(client, "/v1/rerank-models") == {
        "items": [{"id": "cohere-rerank", "displayName": "Cohere rerank 3.5"}]
    }


def test_lists_vector_stores(client: TestClient) -> None:
    assert get(client, "/v1/vector-stores") == {
        "items": [
            {
                "id": "main",
                "displayName": "Main pgvector",
                "kind": "pgvector",
                "capabilities": {"hybridSearch": True},
            }
        ]
    }


def test_display_name_falls_back_to_id() -> None:
    config = AppConfig.from_toml_str(
        """
        version = 1
        [app_db]
        url_env = "APP_DATABASE_URL"
        [providers.p]
        kind = "openai_compatible"
        base_url = "http://localhost:1/v1"
        [[embedding_models]]
        id = "plain"
        provider = "p"
        model = "m"
        dimensions = 8
        """
    )
    res = TestClient(create_app(config)).get("/v1/embedding-models")
    assert res.json() == {"items": [{"id": "plain", "displayName": "plain", "dimensions": 8}]}


def test_healthz(client: TestClient) -> None:
    res = client.get("/healthz")
    assert (res.status_code, res.text) == (200, "ok")


def test_serves_openapi_document(client: TestClient) -> None:
    paths = get(client, "/v1/openapi.json")["paths"]
    for p in ["/v1/embedding-models", "/v1/rerank-models", "/v1/vector-stores"]:
        assert p in paths, f"missing {p}"


def test_committed_openapi_document_is_current() -> None:
    """The UI generates its API client from `ui/openapi.json`. This keeps the
    committed file equal to what the server code produces."""
    path = ROOT / "ui" / "openapi.json"
    generated = openapi_json()
    if os.environ.get("OKB_UPDATE_OPENAPI"):
        path.write_text(generated, encoding="utf-8")
        return
    committed = path.read_text(encoding="utf-8") if path.exists() else ""
    assert committed == generated, (
        "ui/openapi.json is out of date; "
        "run `OKB_UPDATE_OPENAPI=1 uv run pytest tests/test_catalog.py`"
    )
    json.loads(committed)
