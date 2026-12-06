"""`Retrieve` end to end, called with the official AWS SDK (botocore) against a
running server: files synced from S3, embedded by a stub, searched in pgvector."""

import socket
import threading
import time
import uuid
from collections.abc import Iterator
from typing import Any

import httpx
import psycopg
import pytest
import uvicorn
from botocore.session import get_session

from okb.config import AppConfig
from okb.server import create_app, migrate
from tests.conftest import S3Server, StubEmbedder
from tests.control_plane.knowledge_bases.test_http import TOML, create_table
from tests.ingest.test_sync import data_source_body

VOCABULARY = ["apple", "rocket", "river", "piano", "garden", "winter", "copper", "violin"]

DOCUMENTS = {
    "docs/fruit.md": "# Fruit\n\nAn apple a day; apple pie in the garden.",
    "docs/space.txt": "The rocket rose over the river.",
    "docs/music.txt": "A piano and a violin played all winter.",
}

METADATA_FILES = {
    "docs/fruit.md.metadata.json": '{"metadataAttributes": {"topic": "food", "year": 2021}}',
    "docs/space.txt.metadata.json": '{"metadataAttributes": {"topic": "science", "year": 2024}}',
}


def words(text: str) -> list[float]:
    """A vector counting each vocabulary word, so related texts are near."""
    lowered = text.lower()
    return [lowered.count(word) + 0.01 for word in VOCABULARY]


@pytest.fixture
def env(app_db_url: str, vector_db_url: str, s3_server: S3Server) -> dict[str, str]:
    return {
        "APP_DATABASE_URL": app_db_url,
        "VECTOR_DATABASE_URL": vector_db_url,
        "STUB_API_KEY": "sk-test",
    } | s3_server.env


@pytest.fixture
def server(stub_embedder: StubEmbedder, s3_server: S3Server, env: dict[str, str]) -> Iterator[str]:
    """A running okb server; yields its URL."""
    stub_embedder.vectors = words
    config = AppConfig.from_toml_str(
        TOML.format(url=stub_embedder.url) + s3_server.connection_toml()
    )
    migrate(config, env)
    with psycopg.connect(env["VECTOR_DATABASE_URL"], autocommit=True) as conn:
        conn.execute("CREATE EXTENSION vector")
    create_table(env, "docs")

    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    uv = uvicorn.Server(uvicorn.Config(create_app(config, env), log_config=None))
    thread = threading.Thread(target=uv.run, kwargs={"sockets": [sock]}, daemon=True)
    thread.start()
    deadline = time.monotonic() + 30
    while not uv.started:
        assert thread.is_alive(), "the server stopped while starting"
        assert time.monotonic() < deadline, "the server did not start"
        time.sleep(0.05)
    try:
        yield f"http://127.0.0.1:{sock.getsockname()[1]}"
    finally:
        uv.should_exit = True
        thread.join(timeout=30)
        sock.close()


@pytest.fixture
def knowledge_base(server: str, s3_server: S3Server, bucket: str) -> str:
    """A knowledge base whose one data source holds `DOCUMENTS`, synced.
    Returns its id."""
    s3_server.put(bucket, {**DOCUMENTS, **METADATA_FILES})
    with httpx.Client(base_url=server, timeout=10) as client:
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
        kb_id: str = res.json()["knowledgeBaseId"]
        sources = f"/v1/knowledge-bases/{kb_id}/data-sources"
        res = client.post(sources, json=data_source_body(bucket))
        assert res.status_code == 201, res.text
        jobs = f"{sources}/{res.json()['dataSourceId']}/ingestion-jobs"
        res = client.post(jobs)
        assert res.status_code == 202, res.text
        job = res.json()
        deadline = time.monotonic() + 60
        while job["status"] in {"STARTING", "IN_PROGRESS"}:
            assert time.monotonic() < deadline, f"the job is still {job['status']}"
            time.sleep(0.2)
            job = client.get(f"{jobs}/{job['ingestionJobId']}").json()
        assert job["status"] == "COMPLETE", job
    return kb_id


@pytest.fixture
def bedrock(server: str) -> Any:
    """The official SDK's Bedrock Agent Runtime client, pointed at okb."""
    return get_session().create_client(
        "bedrock-agent-runtime",
        endpoint_url=server,
        region_name="us-east-1",
        aws_access_key_id="unused",
        aws_secret_access_key="unused",
    )


def test_retrieves_the_most_relevant_chunks(
    bedrock: Any, knowledge_base: str, stub_embedder: StubEmbedder, bucket: str
) -> None:
    response = bedrock.retrieve(
        knowledgeBaseId=knowledge_base,
        retrievalQuery={"text": "Which rocket?"},
        retrievalConfiguration={"vectorSearchConfiguration": {"numberOfResults": 2}},
    )

    # Embedded as a query: without the document prefix.
    assert stub_embedder.requests[-1]["input"] == ["Which rocket?"]
    results = response["retrievalResults"]
    assert len(results) == 2
    best = results[0]
    uri = f"s3://{bucket}/docs/space.txt"
    assert best["content"] == {"text": DOCUMENTS["docs/space.txt"], "type": "TEXT"}
    assert best["location"] == {"type": "S3", "s3Location": {"uri": uri}}
    metadata = best["metadata"]
    assert metadata["x-amz-bedrock-kb-source-uri"] == uri
    assert len(metadata["x-amz-bedrock-kb-chunk-id"]) == 32
    uuid.UUID(metadata["x-amz-bedrock-kb-data-source-id"])
    assert (metadata["topic"], metadata["year"]) == ("science", 2024)
    assert 0 < results[1]["score"] < best["score"] <= 1


def test_returns_five_results_by_default(bedrock: Any, knowledge_base: str) -> None:
    response = bedrock.retrieve(knowledgeBaseId=knowledge_base, retrievalQuery={"text": "apple"})

    results = response["retrievalResults"]
    assert len(results) == 3  # every chunk there is, fewer than 5
    assert results[0]["location"]["s3Location"]["uri"].endswith("/docs/fruit.md")
    scores = [r["score"] for r in results]
    assert scores == sorted(scores, reverse=True)


def test_filters_on_metadata(bedrock: Any, knowledge_base: str) -> None:
    def retrieve(f: dict[str, Any]) -> list[str]:
        response = bedrock.retrieve(
            knowledgeBaseId=knowledge_base,
            retrievalQuery={"text": "apple"},
            retrievalConfiguration={"vectorSearchConfiguration": {"filter": f}},
        )
        return sorted(
            r["location"]["s3Location"]["uri"].rsplit("/", 1)[1]
            for r in response["retrievalResults"]
        )

    assert retrieve({"equals": {"key": "topic", "value": "science"}}) == ["space.txt"]
    assert retrieve({"greaterThan": {"key": "year", "value": 2020}}) == ["fruit.md", "space.txt"]
    assert retrieve({"notIn": {"key": "topic", "value": ["food", "science"]}}) == ["music.txt"]
    assert retrieve(
        {
            "orAll": [
                {"startsWith": {"key": "topic", "value": "foo"}},
                {"lessThan": {"key": "year", "value": 2000}},
            ]
        }
    ) == ["fruit.md"]


def test_hybrid_search_finds_a_keyword_the_vectors_miss(bedrock: Any, knowledge_base: str) -> None:
    def best(search_type: str) -> dict[str, Any]:
        response = bedrock.retrieve(
            knowledgeBaseId=knowledge_base,
            # Not in the vocabulary: its vector is closest to music.txt's.
            retrievalQuery={"text": "pie"},
            retrievalConfiguration={
                "vectorSearchConfiguration": {
                    "numberOfResults": 1,
                    "overrideSearchType": search_type,
                }
            },
        )
        [result] = response["retrievalResults"]
        return dict(result)

    assert best("SEMANTIC")["location"]["s3Location"]["uri"].endswith("/docs/music.txt")
    hybrid = best("HYBRID")
    assert hybrid["location"]["s3Location"]["uri"].endswith("/docs/fruit.md")
    assert 0 < hybrid["score"] <= 1


def test_an_unknown_knowledge_base_is_not_found(bedrock: Any) -> None:
    for kb_id in (str(uuid.uuid4()), "ABCDEFGHIJ"):
        with pytest.raises(bedrock.exceptions.ResourceNotFoundException):
            bedrock.retrieve(knowledgeBaseId=kb_id, retrievalQuery={"text": "apple"})


@pytest.mark.parametrize(
    ("request_", "message"),
    [
        ({"retrievalQuery": {"text": ""}}, "retrievalQuery.text"),
        ({"retrievalQuery": {"text": "   "}}, "retrievalQuery.text"),
        (
            {
                "retrievalQuery": {"text": "apple"},
                "retrievalConfiguration": {
                    "vectorSearchConfiguration": {"overrideSearchType": "KEYWORD"}
                },
            },
            "overrideSearchType",
        ),
        (
            {
                "retrievalQuery": {"text": "apple"},
                "retrievalConfiguration": {
                    "vectorSearchConfiguration": {
                        "filter": {"greaterThan": {"key": "year", "value": "2020"}}
                    }
                },
            },
            "filter.greaterThan.greaterThan.value: must be a number",
        ),
    ],
)
def test_invalid_requests_are_validation_errors(
    bedrock: Any, knowledge_base: str, request_: dict[str, Any], message: str
) -> None:
    with pytest.raises(bedrock.exceptions.ValidationException, match=message):
        bedrock.retrieve(knowledgeBaseId=knowledge_base, **request_)
