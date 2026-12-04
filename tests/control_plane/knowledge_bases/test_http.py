"""The knowledge base API end to end: real app and vector databases, a stub
embedding server."""

import uuid
from collections.abc import Iterator
from typing import Any

import psycopg
import pytest
from fastapi.testclient import TestClient

from okb.adapters.vector_stores.pgvector import create_table_sql
from okb.config import AppConfig
from okb.core.errors import ConfigError
from okb.core.model import FieldMapping
from okb.server import create_app, migrate
from tests.conftest import StubEmbedder

TOML = """
version = 1
[app_db]
url_env = "APP_DATABASE_URL"

[providers.stub]
kind = "openai_compatible"
base_url = "{url}"
api_key_env = "STUB_API_KEY"

[providers.cohere]
kind = "cohere"
api_key_env = "COHERE_API_KEY"

[[embedding_models]]
id = "stub-8"
provider = "stub"
model = "secret-model-name"
dimensions = 8
document_prefix = "doc: "

[[embedding_models]]
id = "cohere"
provider = "cohere"
model = "embed-v4.0"
dimensions = 8

[vector_stores.main]
kind = "pgvector"
url_env = "VECTOR_DATABASE_URL"
"""


@pytest.fixture
def env(app_db_url: str, vector_db_url: str) -> dict[str, str]:
    return {
        "APP_DATABASE_URL": app_db_url,
        "VECTOR_DATABASE_URL": vector_db_url,
        "STUB_API_KEY": "sk-test",
    }


@pytest.fixture
def config(stub_embedder: StubEmbedder) -> AppConfig:
    return AppConfig.from_toml_str(TOML.format(url=stub_embedder.url))


@pytest.fixture
def client(config: AppConfig, env: dict[str, str]) -> Iterator[TestClient]:
    migrate(config, env)
    with psycopg.connect(env["VECTOR_DATABASE_URL"], autocommit=True) as conn:
        conn.execute("CREATE EXTENSION vector")
    for table in ("docs", "other"):
        create_table(env, table)
    with TestClient(create_app(config, env)) as client:
        yield client


def create_table(env: dict[str, str], table: str) -> None:
    with psycopg.connect(env["VECTOR_DATABASE_URL"], autocommit=True) as conn:
        for statement in create_table_sql(table, FieldMapping(), 8)[1:]:
            conn.execute(statement)


def body(**change: Any) -> dict[str, Any]:
    request: dict[str, Any] = {
        "name": "product-docs",
        "description": "Product docs",
        "knowledgeBaseConfiguration": {
            "vectorKnowledgeBaseConfiguration": {"embeddingModelId": "stub-8"}
        },
        "storageConfiguration": {"vectorStoreId": "main", "tableName": "docs"},
    }
    return request | change


def test_creates_lists_and_gets(client: TestClient, stub_embedder: StubEmbedder) -> None:
    res = client.post("/v1/knowledge-bases", json=body(defaultSearchType="HYBRID"))
    assert res.status_code == 201, res.text
    kb = res.json()
    assert "secret-model-name" not in res.text
    assert kb["name"] == "product-docs"
    assert kb["status"] == "ACTIVE"
    assert kb["defaultSearchType"] == "HYBRID"
    assert kb["knowledgeBaseConfiguration"] == {
        "vectorKnowledgeBaseConfiguration": {"embeddingModelId": "stub-8", "dimensions": 8}
    }
    assert kb["storageConfiguration"] == {
        "vectorStoreId": "main",
        "tableName": "public.docs",
        "fieldMapping": {
            "primaryKeyField": "id",
            "vectorField": "embedding",
            "textField": "text",
            "metadataField": "metadata",
        },
    }
    # The probe went to the provider with the document prefix and the key.
    (probe,) = stub_embedder.requests
    assert probe["input"] == ["doc: okb dimension check"]
    assert probe["model"] == "secret-model-name"
    assert probe["authorization"] == "Bearer sk-test"

    assert client.get(f"/v1/knowledge-bases/{kb['knowledgeBaseId']}").json() == kb

    second = client.post(
        "/v1/knowledge-bases",
        json=body(
            name="second", storageConfiguration={"vectorStoreId": "main", "tableName": "other"}
        ),
    ).json()
    listed = client.get("/v1/knowledge-bases").json()["items"]
    assert [k["knowledgeBaseId"] for k in listed] == [
        second["knowledgeBaseId"],
        kb["knowledgeBaseId"],
    ]


@pytest.mark.parametrize(
    ("change", "status", "message"),
    [
        ({"name": "bad name"}, 400, "name: String should match pattern"),
        ({"bogus": 1}, 400, "bogus: Extra inputs are not permitted"),
        ({"storageConfiguration": {"vectorStoreId": "main"}}, 400, "tableName: Field required"),
        (
            {"storageConfiguration": {"vectorStoreId": "main", "tableName": "missing"}},
            400,
            "table missing does not exist",
        ),
        (
            {"storageConfiguration": {"vectorStoreId": "elsewhere", "tableName": "docs"}},
            400,
            "unknown vector store",
        ),
        (
            {
                "knowledgeBaseConfiguration": {
                    "vectorKnowledgeBaseConfiguration": {"embeddingModelId": "cohere"}
                }
            },
            422,
            "cannot call yet",
        ),
    ],
)
def test_rejects_bad_requests(
    client: TestClient, change: dict[str, Any], status: int, message: str
) -> None:
    res = client.post("/v1/knowledge-bases", json=body(**change))
    assert res.status_code == status, res.text
    assert message in res.json()["message"]
    assert client.get("/v1/knowledge-bases").json() == {"items": []}


def test_name_and_table_are_unique(client: TestClient) -> None:
    assert client.post("/v1/knowledge-bases", json=body()).status_code == 201
    taken = client.post("/v1/knowledge-bases", json=body())
    assert (taken.status_code, taken.json()["message"]) == (
        409,
        "a knowledge base named 'product-docs' already exists",
    )
    # Another spelling of the same table.
    same_table = client.post(
        "/v1/knowledge-bases",
        json=body(
            name="x", storageConfiguration={"vectorStoreId": "main", "tableName": "public.docs"}
        ),
    )
    assert (same_table.status_code, same_table.json()["message"]) == (
        409,
        "table 'public.docs' is already used by another knowledge base",
    )


def test_a_model_returning_another_size_is_rejected(
    client: TestClient, stub_embedder: StubEmbedder
) -> None:
    stub_embedder.dimensions = 16
    res = client.post("/v1/knowledge-bases", json=body())
    assert res.status_code == 400
    assert "returned vectors of 16 dimensions, but the catalog declares 8" in res.json()["message"]


def test_a_failing_provider_is_a_bad_gateway(
    client: TestClient, stub_embedder: StubEmbedder
) -> None:
    stub_embedder.status = 401
    stub_embedder.body = '{"error": "Incorrect API key provided: sk-te***test"}'
    res = client.post("/v1/knowledge-bases", json=body())
    assert res.status_code == 502
    assert "rejected the API key" in res.json()["message"]
    assert "sk-te" not in res.text


@pytest.mark.parametrize("kb_id", [str(uuid.uuid4()), "not-a-uuid"])
def test_an_unknown_knowledge_base_is_not_found(client: TestClient, kb_id: str) -> None:
    res = client.get(f"/v1/knowledge-bases/{kb_id}")
    assert res.status_code == 404
    assert res.json()["message"].startswith("knowledge base")


def test_the_database_keeps_embedding_and_storage_immutable(
    client: TestClient, env: dict[str, str]
) -> None:
    client.post("/v1/knowledge-bases", json=body())
    with psycopg.connect(env["APP_DATABASE_URL"], autocommit=True) as conn:
        conn.execute("UPDATE knowledge_bases SET description = 'changed'")
        with pytest.raises(psycopg.errors.CheckViolation, match="cannot change"):
            conn.execute("UPDATE knowledge_bases SET embedding_dimensions = 9")


def test_the_server_refuses_an_unmigrated_app_database(
    config: AppConfig, env: dict[str, str]
) -> None:
    with pytest.raises(Exception, match="run `okb migrate`"), TestClient(create_app(config, env)):
        pass


def test_the_server_refuses_to_start_when_a_model_in_use_changed(
    client: TestClient, env: dict[str, str], stub_embedder: StubEmbedder
) -> None:
    assert client.post("/v1/knowledge-bases", json=body()).status_code == 201
    changed = AppConfig.from_toml_str(
        TOML.format(url=stub_embedder.url).replace('"secret-model-name"', '"another-model"')
    )
    with (
        pytest.raises(ConfigError, match="'stub-8', used by 1 knowledge base"),
        TestClient(create_app(changed, env)),
    ):
        pass


def test_storage_failures_do_not_leak_details(client: TestClient, env: dict[str, str]) -> None:
    with psycopg.connect(env["APP_DATABASE_URL"], autocommit=True) as conn:
        conn.execute("ALTER TABLE knowledge_bases RENAME TO gone")
    res = client.get("/v1/knowledge-bases")
    assert (res.status_code, res.json()) == (503, {"message": "Service Unavailable"})


def test_timestamps_are_utc_whatever_the_database_time_zone(
    config: AppConfig, env: dict[str, str], client: TestClient
) -> None:
    database = env["APP_DATABASE_URL"].rsplit("/", 1)[1]
    with psycopg.connect(env["APP_DATABASE_URL"], autocommit=True) as conn:
        conn.execute(f"ALTER DATABASE \"{database}\" SET timezone = 'Asia/Ho_Chi_Minh'")
    created = client.post("/v1/knowledge-bases", json=body()).json()
    with TestClient(create_app(config, env)) as fresh:  # new connections, new time zone
        assert fresh.get(f"/v1/knowledge-bases/{created['knowledgeBaseId']}").json() == created
