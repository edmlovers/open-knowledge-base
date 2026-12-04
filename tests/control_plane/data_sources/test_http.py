"""The data source API end to end: a real app database, a real S3 server (AWS
Emulator) and a stub embedding server for creating the knowledge base."""

import time
import uuid
from collections.abc import Iterator
from typing import Any

import psycopg
import pytest
from fastapi.testclient import TestClient

from okb.config import AppConfig
from okb.server import create_app, migrate
from tests.conftest import S3Server, StubEmbedder
from tests.control_plane.knowledge_bases.test_http import TOML, create_table


@pytest.fixture
def env(app_db_url: str, vector_db_url: str, s3_server: S3Server) -> dict[str, str]:
    return {
        "APP_DATABASE_URL": app_db_url,
        "VECTOR_DATABASE_URL": vector_db_url,
        "STUB_API_KEY": "sk-test",
    } | s3_server.env


@pytest.fixture
def client(
    stub_embedder: StubEmbedder, s3_server: S3Server, env: dict[str, str]
) -> Iterator[TestClient]:
    config = AppConfig.from_toml_str(
        TOML.format(url=stub_embedder.url) + s3_server.connection_toml()
    )
    migrate(config, env)
    with psycopg.connect(env["VECTOR_DATABASE_URL"], autocommit=True) as conn:
        conn.execute("CREATE EXTENSION vector")
    create_table(env, "docs")
    with TestClient(create_app(config, env)) as client:
        yield client


@pytest.fixture
def kb_id(client: TestClient) -> str:
    res = client.post(
        "/v1/knowledge-bases",
        json={
            "name": "kb",
            "knowledgeBaseConfiguration": {
                "vectorKnowledgeBaseConfiguration": {"embeddingModelId": "stub-8"}
            },
            "storageConfiguration": {"vectorStoreId": "main", "tableName": "docs"},
        },
    )
    assert res.status_code == 201, res.text
    return str(res.json()["knowledgeBaseId"])


def body(bucket: str, _s3_server: S3Server, **change: Any) -> dict[str, Any]:
    request: dict[str, Any] = {
        "name": "s3-docs",
        "description": "Product docs",
        "dataSourceConfiguration": {
            "type": "S3",
            "s3Configuration": {
                "connectionId": "test",
                "bucketName": bucket,
                "inclusionPrefixes": ["docs/"],
            },
        },
    }
    return request | change


def test_creates_lists_gets_updates_and_deletes(
    client: TestClient, kb_id: str, bucket: str, s3_server: S3Server
) -> None:
    sources = f"/v1/knowledge-bases/{kb_id}/data-sources"
    assert client.get(sources).json() == {"items": []}

    res = client.post(sources, json=body(bucket, s3_server))
    assert res.status_code == 201, res.text
    ds = res.json()
    assert ds["knowledgeBaseId"] == kb_id
    assert ds["status"] == "AVAILABLE"
    assert ds["dataDeletionPolicy"] == "DELETE"
    assert ds["dataSourceConfiguration"] == {
        "type": "S3",
        "s3Configuration": {
            "connectionId": "test",
            "bucketName": bucket,
            "inclusionPrefixes": ["docs/"],
        },
    }
    assert ds["vectorIngestionConfiguration"] == {
        "chunkingConfiguration": {
            "chunkingStrategy": "FIXED_SIZE",
            "fixedSizeChunkingConfiguration": {"maxTokens": 300, "overlapPercentage": 20},
        },
        "parsingConfiguration": {"parsingStrategy": "NATIVE"},
    }
    one = f"{sources}/{ds['dataSourceId']}"
    assert client.get(one).json() == ds
    assert client.get(sources).json() == {"items": [ds]}

    res = client.put(
        one,
        json=body(
            bucket,
            s3_server,
            name="renamed",
            description=None,
            dataDeletionPolicy="RETAIN",
        ),
    )
    assert res.status_code == 200, res.text
    updated = res.json()
    assert (updated["name"], updated["description"], updated["dataDeletionPolicy"]) == (
        "renamed",
        None,
        "RETAIN",
    )
    assert updated["vectorIngestionConfiguration"] == ds["vectorIngestionConfiguration"]
    assert updated["createdAt"] == ds["createdAt"]
    assert client.get(one).json() == updated

    res = client.delete(one)
    assert res.status_code == 202, res.text
    assert res.json()["status"] == "DELETING"
    wait_gone(client, one)
    assert client.get(sources).json() == {"items": []}


def wait_gone(client: TestClient, url: str) -> None:
    """Waits for a data source's deletion to end."""
    deadline = time.monotonic() + 30
    while (res := client.get(url)).status_code == 200:
        assert res.json()["status"] == "DELETING", res.text
        assert time.monotonic() < deadline, "still deleting"
        time.sleep(0.1)
    assert res.status_code == 404, res.text


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"name": "bad name"}, "name: String should match pattern"),
        ({"bogus": 1}, "bogus: Extra inputs are not permitted"),
        (
            {
                "dataSourceConfiguration": {
                    "type": "S3",
                    "s3Configuration": {"connectionId": "test", "bucketName": ""},
                }
            },
            "bucketName: Value error, enter the bucket name",
        ),
        (
            {
                "dataSourceConfiguration": {
                    "type": "WEB",
                    "s3Configuration": {"connectionId": "test", "bucketName": "b"},
                }
            },
            "type: Input should be 'S3'",
        ),
        (
            {
                "vectorIngestionConfiguration": {
                    "chunkingConfiguration": {
                        "chunkingStrategy": "FIXED_SIZE",
                        "fixedSizeChunkingConfiguration": {"overlapPercentage": 100},
                    }
                }
            },
            "overlapPercentage: Input should be less than or equal to 99",
        ),
        (
            {"vectorIngestionConfiguration": {"chunkingConfiguration": {"chunkingStrategy": "X"}}},
            "does not match any of the expected tags: 'FIXED_SIZE', 'NONE'",
        ),
        (
            {"vectorIngestionConfiguration": {"parsingConfiguration": {"parsingStrategy": "X"}}},
            "parsingStrategy: Input should be 'NATIVE'",
        ),
        (
            {"dataDeletionPolicy": "KEEP"},
            "dataDeletionPolicy: Input should be 'DELETE' or 'RETAIN'",
        ),
    ],
)
def test_rejects_invalid_requests(
    client: TestClient,
    kb_id: str,
    bucket: str,
    s3_server: S3Server,
    change: dict[str, Any],
    message: str,
) -> None:
    res = client.post(
        f"/v1/knowledge-bases/{kb_id}/data-sources", json=body(bucket, s3_server) | change
    )
    assert res.status_code == 400, res.text
    assert message in res.json()["message"]


def test_rejects_a_bucket_the_server_cannot_list(
    client: TestClient, kb_id: str, s3_server: S3Server
) -> None:
    sources = f"/v1/knowledge-bases/{kb_id}/data-sources"
    res = client.post(sources, json=body("no-such-bucket", s3_server))
    assert res.status_code == 400
    assert res.json()["message"] == "bucket 'no-such-bucket' on S3 connection 'test' does not exist"
    assert client.get(sources).json() == {"items": []}


def test_rejects_an_unknown_connection(client: TestClient, kb_id: str, s3_server: S3Server) -> None:
    request = body("docs", s3_server)
    request["dataSourceConfiguration"]["s3Configuration"]["connectionId"] = "elsewhere"
    res = client.post(f"/v1/knowledge-bases/{kb_id}/data-sources", json=request)
    assert (res.status_code, res.json()["message"]) == (400, "unknown S3 connection 'elsewhere'")


def test_an_update_to_an_unlistable_bucket_changes_nothing(
    client: TestClient, kb_id: str, bucket: str, s3_server: S3Server
) -> None:
    sources = f"/v1/knowledge-bases/{kb_id}/data-sources"
    ds = client.post(sources, json=body(bucket, s3_server)).json()
    res = client.put(f"{sources}/{ds['dataSourceId']}", json=body("gone-bucket", s3_server))
    assert res.status_code == 400
    assert "does not exist" in res.json()["message"]
    assert client.get(f"{sources}/{ds['dataSourceId']}").json() == ds


def test_names_are_unique_within_a_knowledge_base(
    client: TestClient, kb_id: str, bucket: str, s3_server: S3Server
) -> None:
    sources = f"/v1/knowledge-bases/{kb_id}/data-sources"
    assert client.post(sources, json=body(bucket, s3_server)).status_code == 201
    taken = client.post(sources, json=at(bucket, "faq/"))
    assert (taken.status_code, taken.json()["message"]) == (
        409,
        "the knowledge base already has a data source named 's3-docs'",
    )
    other = client.post(sources, json=at(bucket, "faq/", name="other")).json()
    renamed = client.put(f"{sources}/{other['dataSourceId']}", json=at(bucket, "faq/"))
    assert renamed.status_code == 409


def test_the_parsing_and_chunking_configuration_cannot_change(
    client: TestClient, kb_id: str, bucket: str, s3_server: S3Server
) -> None:
    sources = f"/v1/knowledge-bases/{kb_id}/data-sources"
    fixed = {"chunkingConfiguration": {"chunkingStrategy": "NONE"}}
    res = client.post(sources, json=body(bucket, s3_server, vectorIngestionConfiguration=fixed))
    assert res.status_code == 201, res.text
    ds = res.json()
    one = f"{sources}/{ds['dataSourceId']}"

    changed = client.put(one, json=body(bucket, s3_server))  # left out: unchanged
    assert changed.status_code == 200, changed.text
    repeated = client.put(
        one, json=body(bucket, s3_server, vectorIngestionConfiguration=fixed, name="again")
    )
    assert repeated.status_code == 200, repeated.text
    assert repeated.json()["vectorIngestionConfiguration"] == ds["vectorIngestionConfiguration"]

    other = {"chunkingConfiguration": {"chunkingStrategy": "FIXED_SIZE"}}
    refused = client.put(one, json=body(bucket, s3_server, vectorIngestionConfiguration=other))
    assert refused.status_code == 400
    assert "cannot change; create a new data source" in refused.json()["message"]
    assert client.get(one).json()["name"] == "again"


def at(bucket: str, *prefix: str, name: str = "s3-docs") -> dict[str, Any]:
    """A data source request for `prefix` of the bucket; none: the whole bucket."""
    return {
        "name": name,
        "dataSourceConfiguration": {
            "type": "S3",
            "s3Configuration": {
                "connectionId": "test",
                "bucketName": bucket,
                "inclusionPrefixes": list(prefix),
            },
        },
    }


@pytest.mark.parametrize(
    ("first", "second"),
    [
        (["A/"], ["A/"]),
        (["A/"], ["A/B/C/"]),
        (["A/B/C/"], ["A/"]),
        ([], ["A/"]),
        (["A/"], []),
        (["docs"], ["docs-old/"]),  # S3 prefixes are plain string prefixes
    ],
)
def test_data_sources_of_a_knowledge_base_cannot_overlap(
    client: TestClient, kb_id: str, bucket: str, first: list[str], second: list[str]
) -> None:
    sources = f"/v1/knowledge-bases/{kb_id}/data-sources"
    created = client.post(sources, json=at(bucket, *first, name="first"))
    assert created.status_code == 201, created.text
    res = client.post(sources, json=at(bucket, *second, name="second"))
    where = "/".join([f"s3://{bucket}", *first]) if first else f"s3://{bucket}/"
    assert res.status_code == 409, res.text
    assert res.json()["message"].startswith(f"data source 'first' already covers {where}")


def test_disjoint_prefixes_and_other_buckets_do_not_overlap(
    client: TestClient, kb_id: str, bucket: str, s3_server: S3Server
) -> None:
    sources = f"/v1/knowledge-bases/{kb_id}/data-sources"
    other_bucket = f"{bucket}-2"
    s3_server.create_bucket(other_bucket)
    for i, request in enumerate([at(bucket, "A/"), at(bucket, "B/"), at(other_bucket, "A/")]):
        res = client.post(sources, json=request | {"name": f"ds-{i}"})
        assert res.status_code == 201, res.text
    # Its own location is no conflict for an update, a neighbour's is.
    first = client.get(sources).json()["items"][0]
    one = f"{sources}/{first['dataSourceId']}"
    assert client.put(one, json=at(bucket, "A/sub/", name="ds-0")).status_code == 200
    assert client.put(one, json=at(bucket, "B/x/", name="ds-0")).status_code == 409


@pytest.mark.parametrize("bad_id", [str(uuid.uuid4()), "not-a-uuid"])
def test_unknown_ids_are_not_found(
    client: TestClient, kb_id: str, bucket: str, s3_server: S3Server, bad_id: str
) -> None:
    assert client.get(f"/v1/knowledge-bases/{bad_id}/data-sources").status_code == 404
    res = client.post(f"/v1/knowledge-bases/{bad_id}/data-sources", json=body(bucket, s3_server))
    assert res.status_code == 404
    assert res.json()["message"].startswith("knowledge base")
    one = f"/v1/knowledge-bases/{kb_id}/data-sources/{bad_id}"
    for res in (
        client.get(one),
        client.put(one, json=body(bucket, s3_server)),
        client.delete(one),
    ):
        assert res.status_code == 404
        assert res.json()["message"].startswith("data source")


def test_a_data_source_is_reached_only_through_its_knowledge_base(
    client: TestClient, kb_id: str, bucket: str, s3_server: S3Server, env: dict[str, str]
) -> None:
    ds = client.post(f"/v1/knowledge-bases/{kb_id}/data-sources", json=body(bucket, s3_server))
    ds_id = ds.json()["dataSourceId"]
    create_table(env, "other")
    other_kb = client.post(
        "/v1/knowledge-bases",
        json={
            "name": "other",
            "knowledgeBaseConfiguration": {
                "vectorKnowledgeBaseConfiguration": {"embeddingModelId": "stub-8"}
            },
            "storageConfiguration": {"vectorStoreId": "main", "tableName": "other"},
        },
    ).json()["knowledgeBaseId"]
    assert client.get(f"/v1/knowledge-bases/{other_kb}/data-sources/{ds_id}").status_code == 404
    assert client.get(f"/v1/knowledge-bases/{other_kb}/data-sources").json() == {"items": []}
