from typing import Any

import pytest
from fastapi.testclient import TestClient

from okb.config import AppConfig
from okb.server import create_app
from tests.conftest import PLACEHOLDER_ENV, assert_no_leak


@pytest.fixture
def client(example_toml: str) -> TestClient:
    return TestClient(create_app(AppConfig.from_toml_str(example_toml), PLACEHOLDER_ENV))


def get(client: TestClient, path: str) -> Any:
    res = client.get(path)
    assert res.status_code == 200, f"GET {path}"
    assert_no_leak(path, res.text)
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


def test_lists_s3_connections_without_endpoints_or_keys(client: TestClient) -> None:
    body = get(client, "/v1/s3-connections")
    assert body == {
        "items": [
            {"id": "aws", "displayName": "AWS S3"},
            {"id": "minio", "displayName": "Local MinIO"},
        ]
    }
    assert "MINIO_" not in str(body)
