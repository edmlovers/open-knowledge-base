from typing import Any

import pytest
from fastapi.testclient import TestClient

from okb.config import AppConfig
from okb.server import create_app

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
