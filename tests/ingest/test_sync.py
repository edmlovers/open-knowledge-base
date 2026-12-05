"""A sync end to end: files in an S3 server (AWS Emulator), a stub embedding
server, DBOS on the app database, and chunks landing in pgvector."""

import time
import uuid
from collections.abc import Callable, Iterator
from datetime import UTC, datetime
from typing import Any

import psycopg
import pytest
from dbos import DBOS
from fastapi import FastAPI
from fastapi.testclient import TestClient

from okb.config import AppConfig
from okb.core.ids import DataSourceId, IngestionJobId, KnowledgeBaseId
from okb.core.model import IngestionJob, IngestionJobStatus
from okb.ingest import pipeline
from okb.ingest.workflow import sync_workflows
from okb.server import create_app, migrate
from tests.conftest import S3Server, StubEmbedder
from tests.control_plane.data_sources.test_http import wait_gone
from tests.control_plane.knowledge_bases.test_http import TOML, create_table

GUIDE = """# Guide

Read this first.

## Install

""" + " ".join(f"word{i}" for i in range(60))


@pytest.fixture
def env(app_db_url: str, vector_db_url: str, s3_server: S3Server) -> dict[str, str]:
    return {
        "APP_DATABASE_URL": app_db_url,
        "VECTOR_DATABASE_URL": vector_db_url,
        "STUB_API_KEY": "sk-test",
    } | s3_server.env


@pytest.fixture
def config(stub_embedder: StubEmbedder, s3_server: S3Server) -> AppConfig:
    return AppConfig.from_toml_str(TOML.format(url=stub_embedder.url) + s3_server.connection_toml())


@pytest.fixture
def new_app(config: AppConfig, env: dict[str, str]) -> Callable[[], FastAPI]:
    """Builds the server, on databases ready for it."""
    migrate(config, env)
    with psycopg.connect(env["VECTOR_DATABASE_URL"], autocommit=True) as conn:
        conn.execute("CREATE EXTENSION vector")
    create_table(env, "docs")
    return lambda: create_app(config, env)


@pytest.fixture
def client(new_app: Callable[[], FastAPI]) -> Iterator[TestClient]:
    with TestClient(new_app()) as client:
        yield client


@pytest.fixture
def put(s3_server: S3Server, bucket: str) -> Callable[[dict[str, str | bytes]], None]:
    """Writes objects to the data source's bucket."""
    return lambda objects: s3_server.put(bucket, objects)


@pytest.fixture
def remove(s3_server: S3Server, bucket: str) -> Callable[..., None]:
    """Deletes objects from the data source's bucket."""
    return lambda *keys: s3_server.delete(bucket, *keys)


@pytest.fixture
def data_source(client: TestClient, bucket: str) -> str:
    """A knowledge base with one data source, under `docs/`, in 20-token chunks.
    Returns the data source's path."""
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
    sources = f"/v1/knowledge-bases/{res.json()['knowledgeBaseId']}/data-sources"
    res = client.post(sources, json=data_source_body(bucket))
    assert res.status_code == 201, res.text
    return f"{sources}/{res.json()['dataSourceId']}"


def data_source_body(bucket: str, chunking: dict[str, Any] | None = None) -> dict[str, Any]:
    return {
        "name": "docs",
        "dataSourceConfiguration": {
            "type": "S3",
            "s3Configuration": {
                "connectionId": "test",
                "bucketName": bucket,
                "inclusionPrefixes": ["docs/"],
            },
        },
        "vectorIngestionConfiguration": {
            "chunkingConfiguration": chunking
            or {
                "chunkingStrategy": "FIXED_SIZE",
                "fixedSizeChunkingConfiguration": {"maxTokens": 20, "overlapPercentage": 10},
            }
        },
    }


def sync(client: TestClient, data_source: str) -> dict[str, Any]:
    """Starts a sync and waits for it to end."""
    res = client.post(f"{data_source}/ingestion-jobs")
    assert res.status_code == 202, res.text
    job: dict[str, Any] = res.json()
    assert job["status"] == "STARTING"
    deadline = time.monotonic() + 60
    while job["status"] in {"STARTING", "IN_PROGRESS"}:
        assert time.monotonic() < deadline, f"the job is still {job['status']}"
        time.sleep(0.2)
        res = client.get(f"{data_source}/ingestion-jobs/{job['ingestionJobId']}")
        assert res.status_code == 200, res.text
        job = res.json()
    return job


def documents(client: TestClient, data_source: str) -> dict[str, tuple[str, str | None]]:
    res = client.get(f"{data_source}/documents")
    assert res.status_code == 200, res.text
    return {
        d["uri"].rsplit("/", 1)[1]: (d["status"], d["statusReason"]) for d in res.json()["items"]
    }


def chunks(env: dict[str, str]) -> dict[str, list[tuple[str, str]]]:
    """Text and stored version of the chunks in the store, by key."""
    with psycopg.connect(env["VECTOR_DATABASE_URL"]) as conn:
        rows = conn.execute(
            "SELECT source_uri, text, document_version, embedding::text FROM docs ORDER BY text"
        ).fetchall()
    found: dict[str, list[tuple[str, str]]] = {}
    for uri, text, version, embedding in rows:
        assert embedding == "[" + ",".join(["0.5"] * 8) + "]"
        found.setdefault(uri.rsplit("/", 1)[1], []).append((text, version))
    return found


def test_syncs_documents_into_the_vector_store(
    client: TestClient,
    data_source: str,
    put: Callable[[dict[str, str | bytes]], None],
    env: dict[str, str],
    stub_embedder: StubEmbedder,
    remove: Callable[..., None],
) -> None:
    put(
        {
            "docs/note.txt": "A short note.",
            "docs/guide.md": GUIDE,
            "docs/latin1.txt": b"caf\xe9",
            "docs/photo.png": b"\x89PNG",
            "docs/empty.md": "   \n",
            "elsewhere/skipped.txt": "not under the prefix",
        },
    )
    job = sync(client, data_source)
    assert job["status"] == "COMPLETE", job
    assert job["failureReasons"] == []
    assert job["statistics"] == {
        "numberOfDocumentsScanned": 5,
        "numberOfMetadataDocumentsScanned": 0,
        "numberOfNewDocumentsIndexed": 2,
        "numberOfModifiedDocumentsIndexed": 0,
        "numberOfMetadataDocumentsModified": 0,
        "numberOfDocumentsDeleted": 0,
        "numberOfDocumentsFailed": 3,
    }
    assert documents(client, data_source) == {
        "empty.md": ("FAILED", "the document has no text"),
        "guide.md": ("INDEXED", None),
        "latin1.txt": ("FAILED", "not UTF-8 text (byte 3)"),
        "note.txt": ("INDEXED", None),
        "photo.png": ("FAILED", "unsupported format: .png files cannot be parsed yet"),
    }
    stored = chunks(env)
    assert sorted(stored) == ["guide.md", "note.txt"]
    assert [text for text, _ in stored["note.txt"]] == ["A short note."]
    guide = [text for text, _ in stored["guide.md"]]
    assert len(guide) > 1
    assert any(text.startswith("Guide\n\nRead this first.\n\nInstall") for text in guide)
    # Documents are embedded with the model's document prefix.
    assert "doc: A short note." in [t for r in stub_embedder.requests for t in r["input"]]

    # Again, unchanged: nothing is fetched or embedded, and the chunks stay.
    embedded = len(stub_embedder.requests)
    job = sync(client, data_source)
    assert counts(job) == {"scanned": 5, "new": 0, "modified": 0, "deleted": 0, "failed": 3}
    assert len(stub_embedder.requests) == embedded
    assert chunks(env) == stored
    assert documents(client, data_source)["guide.md"] == ("INDEXED", None)

    # One file edited, one removed, one added: exactly that work is done.
    put({"docs/note.txt": "A longer note.", "docs/added.txt": "Brand new."})
    remove("docs/guide.md")
    job = sync(client, data_source)
    assert counts(job) == {"scanned": 5, "new": 1, "modified": 1, "deleted": 1, "failed": 3}
    assert len(stub_embedder.requests) == embedded + 2
    after = chunks(env)
    assert sorted(after) == ["added.txt", "note.txt"]
    assert [text for text, _ in after["note.txt"]] == ["A longer note."]
    assert after["note.txt"][0][1] != stored["note.txt"][0][1]
    assert "guide.md" not in documents(client, data_source)


def test_a_modified_document_loses_its_old_chunks_even_if_it_fails(
    client: TestClient,
    data_source: str,
    put: Callable[[dict[str, str | bytes]], None],
    env: dict[str, str],
) -> None:
    put({"docs/note.txt": "A short note."})
    assert counts(sync(client, data_source))["new"] == 1
    assert sorted(chunks(env)) == ["note.txt"]

    put({"docs/note.txt": "   "})  # overwritten with a version that cannot be indexed
    job = sync(client, data_source)
    assert counts(job) == {"scanned": 1, "new": 0, "modified": 0, "deleted": 0, "failed": 1}
    assert documents(client, data_source) == {"note.txt": ("FAILED", "the document has no text")}
    assert chunks(env) == {}  # searches no longer return the old text


def chunk_metadata(env: dict[str, str]) -> dict[str, list[dict[str, Any]]]:
    """The metadata of the chunks in the store, by key."""
    with psycopg.connect(env["VECTOR_DATABASE_URL"]) as conn:
        rows = conn.execute("SELECT source_uri, metadata FROM docs ORDER BY text").fetchall()
    found: dict[str, list[dict[str, Any]]] = {}
    for uri, metadata in rows:
        found.setdefault(uri.rsplit("/", 1)[1], []).append(metadata)
    return found


def test_a_metadata_file_gives_every_chunk_its_attributes(
    client: TestClient,
    data_source: str,
    put: Callable[[dict[str, str | bytes]], None],
    remove: Callable[..., None],
    env: dict[str, str],
) -> None:
    put(
        {
            "docs/guide.md": GUIDE,
            "docs/guide.md.metadata.json": '{"metadataAttributes": {"team": "search"}}',
            "docs/note.txt": "A short note.",
        }
    )
    job = sync(client, data_source)
    assert counts(job) == {"scanned": 2, "new": 2, "modified": 0, "deleted": 0, "failed": 0}
    guide = chunk_metadata(env)["guide.md"]
    assert len(guide) > 1
    assert all(m == {"team": "search"} for m in guide)
    assert chunk_metadata(env)["note.txt"] == [{}]

    # Only the metadata file changed: the document is indexed again.
    put({"docs/guide.md.metadata.json": '{"metadataAttributes": {"team": "ingest", "year": 2}}'})
    assert counts(sync(client, data_source))["modified"] == 1
    assert {str(m) for m in chunk_metadata(env)["guide.md"]} == {"{'team': 'ingest', 'year': 2}"}

    # Added to another document; removed from this one.
    put({"docs/note.txt.metadata.json": '{"metadataAttributes": {"tags": ["a"]}}'})
    remove("docs/guide.md.metadata.json")
    assert counts(sync(client, data_source))["modified"] == 2
    assert chunk_metadata(env)["note.txt"] == [{"tags": ["a"]}]
    assert all(m == {} for m in chunk_metadata(env)["guide.md"])


def test_a_document_with_an_invalid_metadata_file_fails(
    client: TestClient,
    data_source: str,
    put: Callable[[dict[str, str | bytes]], None],
    env: dict[str, str],
    bucket: str,
) -> None:
    put({"docs/note.txt": "A note.", "docs/note.txt.metadata.json": '{"metadataAttributes": 1}'})
    job = sync(client, data_source)
    assert counts(job)["failed"] == 1
    [(status, why)] = documents(client, data_source).values()
    assert status == "FAILED"
    assert why is not None
    assert why.startswith(f"s3://{bucket}/docs/note.txt.metadata.json: the metadata file is not")
    assert chunks(env) == {}


def counts(job: dict[str, Any]) -> dict[str, int]:
    s = job["statistics"]
    return {
        "scanned": s["numberOfDocumentsScanned"],
        "new": s["numberOfNewDocumentsIndexed"],
        "modified": s["numberOfModifiedDocumentsIndexed"],
        "deleted": s["numberOfDocumentsDeleted"],
        "failed": s["numberOfDocumentsFailed"],
    }


def test_a_document_grown_too_large_loses_its_chunks(
    client: TestClient,
    data_source: str,
    put: Callable[[dict[str, str | bytes]], None],
    env: dict[str, str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    put({"docs/a.txt": "short"})
    assert counts(sync(client, data_source))["new"] == 1
    monkeypatch.setattr(pipeline, "MAX_DOCUMENT_BYTES", 10)
    put({"docs/a.txt": "now longer than ten bytes"})
    job = sync(client, data_source)
    assert counts(job) == {"scanned": 1, "new": 0, "modified": 0, "deleted": 0, "failed": 1}
    assert documents(client, data_source)["a.txt"][0] == "FAILED"
    assert chunks(env) == {}  # the source is the truth: not indexed, not searchable


@pytest.mark.parametrize(("policy", "kept"), [("DELETE", []), ("RETAIN", ["a.txt"])])
def test_deleting_a_data_source_deletes_its_chunks_unless_retained(
    client: TestClient,
    data_source: str,
    put: Callable[[dict[str, str | bytes]], None],
    env: dict[str, str],
    policy: str,
    kept: list[str],
) -> None:
    put({"docs/a.txt": "a"})
    sync(client, data_source)
    configured = client.get(data_source).json()
    res = client.put(
        data_source,
        json={k: configured[k] for k in ["name", "dataSourceConfiguration"]}
        | {"dataDeletionPolicy": policy},
    )
    assert res.status_code == 200, res.text
    res = client.delete(data_source)
    assert (res.status_code, res.json()["status"]) == (202, "DELETING")
    wait_gone(client, data_source)
    assert sorted(chunks(env)) == kept


def test_a_deletion_left_over_runs_again_at_the_next_start(
    new_app: Callable[[], FastAPI],
    env: dict[str, str],
    client: TestClient,
    data_source: str,
    put: Callable[[dict[str, str | bytes]], None],
) -> None:
    put({"docs/a.txt": "a"})
    sync(client, data_source)
    client.__exit__(None, None, None)
    with psycopg.connect(env["APP_DATABASE_URL"]) as conn:  # its workflow never started
        conn.execute("UPDATE data_sources SET status = 'DELETING'")
    with TestClient(new_app()) as restarted:
        wait_gone(restarted, data_source)
    assert chunks(env) == {}


def test_a_job_fails_when_the_bucket_cannot_be_listed(
    client: TestClient, data_source: str, s3_server: S3Server, bucket: str
) -> None:
    s3_server.client().delete_bucket(Bucket=bucket)
    job = sync(client, data_source)
    assert job["status"] == "FAILED"
    assert job["failureReasons"] == [f"bucket {bucket!r} on S3 connection 'test' does not exist"]


def test_jobs_are_listed_newest_first(client: TestClient, data_source: str) -> None:
    first, second = sync(client, data_source), sync(client, data_source)
    res = client.get(f"{data_source}/ingestion-jobs")
    assert res.status_code == 200, res.text
    assert [j["ingestionJobId"] for j in res.json()["items"]] == [
        second["ingestionJobId"],
        first["ingestionJobId"],
    ]
    assert first["statistics"]["numberOfDocumentsScanned"] == 0


def test_documents_are_paged(
    client: TestClient, data_source: str, put: Callable[[dict[str, str | bytes]], None]
) -> None:
    put({f"docs/{i}.txt": f"note {i}" for i in range(5)})
    sync(client, data_source)
    seen: list[str] = []
    token = None
    while True:
        params: dict[str, Any] = {"maxResults": 2} | ({"nextToken": token} if token else {})
        page = client.get(f"{data_source}/documents", params=params).json()
        seen += [d["uri"].rsplit("/", 1)[1] for d in page["items"]]
        token = page["nextToken"]
        if token is None:
            break
    assert seen == [f"{i}.txt" for i in range(5)]
    res = client.get(f"{data_source}/documents", params={"nextToken": "%%%"})
    assert res.status_code == 400


@pytest.mark.parametrize(
    "path",
    [
        "/ingestion-jobs",
        f"/ingestion-jobs/{uuid.uuid4()}",
        "/ingestion-jobs/not-a-uuid",
        "/documents",
    ],
)
def test_unknown_ids_are_not_found(client: TestClient, data_source: str, path: str) -> None:
    kb = data_source.split("/data-sources/", maxsplit=1)[0]
    if path.startswith("/ingestion-jobs/"):
        assert client.get(data_source + path).status_code == 404
    assert client.get(f"{kb}/data-sources/{uuid.uuid4()}{path}").status_code == 404
    assert client.post(f"{kb}/data-sources/{uuid.uuid4()}/ingestion-jobs").status_code == 404


def test_a_job_interrupted_by_a_stop_resumes_at_the_next_start(
    new_app: Callable[[], FastAPI],
    env: dict[str, str],
    client: TestClient,
    data_source: str,
    put: Callable[[dict[str, str | bytes]], None],
    stub_embedder: StubEmbedder,
) -> None:
    put({f"docs/{i}.txt": f"note {i}" for i in range(4)})
    stub_embedder.delay = 0.5
    job = client.post(f"{data_source}/ingestion-jobs").json()
    one = f"{data_source}/ingestion-jobs/{job['ingestionJobId']}"
    deadline = time.monotonic() + 30
    while client.get(one).json()["statistics"]["numberOfDocumentsScanned"] < 1:
        assert time.monotonic() < deadline
        time.sleep(0.1)
    client.__exit__(None, None, None)  # the server stops mid-job
    embedded_before = len(stub_embedder.requests)

    stub_embedder.delay = 0
    with TestClient(new_app()) as restarted:
        deadline = time.monotonic() + 60
        while (job := restarted.get(one).json())["status"] != "COMPLETE":
            assert time.monotonic() < deadline, job
            time.sleep(0.2)
    assert job["statistics"]["numberOfDocumentsScanned"] == 4
    assert job["statistics"]["numberOfNewDocumentsIndexed"] == 4
    # Documents finished before the stop were not embedded again.
    assert len(stub_embedder.requests) - embedded_before < 4
    assert sorted(chunks(env)) == [f"{i}.txt" for i in range(4)]


def test_one_job_at_a_time(
    client: TestClient,
    data_source: str,
    put: Callable[[dict[str, str | bytes]], None],
    stub_embedder: StubEmbedder,
) -> None:
    put({"docs/a.txt": "a"})
    stub_embedder.delay = 1
    assert client.post(f"{data_source}/ingestion-jobs").status_code == 202
    res = client.post(f"{data_source}/ingestion-jobs")
    assert res.status_code == 409
    assert "already being synced" in res.json()["message"]


def set_job_status(env: dict[str, str], job_id: str, status: str) -> None:
    with psycopg.connect(env["APP_DATABASE_URL"]) as conn:
        conn.execute("UPDATE ingestion_jobs SET status = %s WHERE id = %s", (status, job_id))


def insert_job(env: dict[str, str], data_source: str, status: IngestionJobStatus) -> IngestionJob:
    """A job stored as the service stores it, with no workflow started."""
    _, _, _, kb_id, _, ds_id = data_source.split("/")
    now = datetime.now(UTC)
    job = IngestionJob(
        id=IngestionJobId(uuid.uuid4()),
        knowledge_base_id=KnowledgeBaseId(uuid.UUID(kb_id)),
        data_source_id=DataSourceId(uuid.UUID(ds_id)),
        status=status,
        started_at=now,
        updated_at=now,
    )
    with psycopg.connect(env["APP_DATABASE_URL"]) as conn:
        conn.execute(
            "INSERT INTO ingestion_jobs (id, knowledge_base_id, data_source_id, status,"
            " statistics, failure_reasons, started_at, updated_at)"
            " VALUES (%s, %s, %s, %s, '{}', '[]', %s, %s)",
            (job.id, job.knowledge_base_id, job.data_source_id, status.value, now, now),
        )
    return job


def test_jobs_no_workflow_will_finish_fail_at_the_next_start(
    new_app: Callable[[], FastAPI],
    env: dict[str, str],
    client: TestClient,
    data_source: str,
    put: Callable[[dict[str, str | bytes]], None],
) -> None:
    put({"docs/a.txt": "a"})
    ended = sync(client, data_source)["ingestionJobId"]
    set_job_status(env, ended, "IN_PROGRESS")  # its workflow ended without saving it
    client.__exit__(None, None, None)
    with TestClient(new_app()) as restarted:
        job = restarted.get(f"{data_source}/ingestion-jobs/{ended}").json()
        assert (job["status"], job["failureReasons"]) == (
            "FAILED",
            ["the job ended unexpectedly; see the server log"],
        )
        never_began = insert_job(env, data_source, IngestionJobStatus.STARTING)
    with TestClient(new_app()) as restarted:
        job = restarted.get(f"{data_source}/ingestion-jobs/{never_began.id}").json()
        assert (job["status"], job["failureReasons"]) == (
            "FAILED",
            ["the server stopped before the job began"],
        )
        assert sync(restarted, data_source)["status"] == "COMPLETE"


def test_a_job_interrupted_by_an_upgrade_fails(
    new_app: Callable[[], FastAPI],
    env: dict[str, str],
    client: TestClient,
    data_source: str,
    put: Callable[[dict[str, str | bytes]], None],
    stub_embedder: StubEmbedder,
) -> None:
    put({f"docs/{i}.txt": f"note {i}" for i in range(4)})
    stub_embedder.delay = 0.5
    job = client.post(f"{data_source}/ingestion-jobs").json()
    one = f"{data_source}/ingestion-jobs/{job['ingestionJobId']}"
    deadline = time.monotonic() + 30
    while client.get(one).json()["statistics"]["numberOfDocumentsScanned"] < 1:
        assert time.monotonic() < deadline
        time.sleep(0.1)
    client.__exit__(None, None, None)
    with psycopg.connect(env["APP_DATABASE_URL"]) as conn:  # started by an older okb
        conn.execute(
            "UPDATE dbos.workflow_status SET application_version = 'older'"
            " WHERE workflow_uuid = %s",
            (job["ingestionJobId"],),
        )

    stub_embedder.delay = 0
    with TestClient(new_app()) as restarted:
        job = restarted.get(one).json()
        assert (job["status"], job["failureReasons"]) == (
            "FAILED",
            ["the server was upgraded during the job; start it again"],
        )
        status = DBOS.get_workflow_status(job["ingestionJobId"])
        assert status is not None
        assert status.status == "CANCELLED"


def test_a_job_failed_before_its_workflow_began_stays_failed(
    env: dict[str, str],
    client: TestClient,
    data_source: str,
    put: Callable[[dict[str, str | bytes]], None],
    stub_embedder: StubEmbedder,
) -> None:
    put({"docs/a.txt": "a"})
    job = insert_job(env, data_source, IngestionJobStatus.FAILED)
    embedded_before = len(stub_embedder.requests)  # creating the knowledge base embeds
    assert client.portal is not None  # the server runs
    client.portal.call(sync_workflows.start, job)
    deadline = time.monotonic() + 30
    while (status := DBOS.get_workflow_status(str(job.id))) is None or status.status != "SUCCESS":
        assert time.monotonic() < deadline, status
        time.sleep(0.1)
    stored = client.get(f"{data_source}/ingestion-jobs/{job.id}").json()
    assert stored["status"] == "FAILED"
    assert stored["statistics"]["numberOfDocumentsScanned"] == 0
    assert len(stub_embedder.requests) == embedded_before


def test_documents_are_indexed_in_parallel(
    client: TestClient,
    data_source: str,
    put: Callable[[dict[str, str | bytes]], None],
    stub_embedder: StubEmbedder,
) -> None:
    put({f"docs/{i}.txt": f"note {i}" for i in range(6)})
    stub_embedder.delay = 0.5
    job = sync(client, data_source)
    assert counts(job)["new"] == 6
    assert stub_embedder.most_in_flight > 1


def test_a_stopped_job_finishes_its_documents_in_progress(
    client: TestClient,
    data_source: str,
    put: Callable[[dict[str, str | bytes]], None],
    stub_embedder: StubEmbedder,
    remove: Callable[..., None],
) -> None:
    put({f"docs/{i:02}.txt": f"note {i}" for i in range(12)})
    put({"docs/gone.txt": "indexed, then removed"})
    sync(client, data_source)
    remove("docs/gone.txt")
    put({f"docs/{i:02}.txt": f"note {i}, edited" for i in range(12)})
    stub_embedder.delay = 1
    embedded = len(stub_embedder.requests)
    job = client.post(f"{data_source}/ingestion-jobs").json()
    one = f"{data_source}/ingestion-jobs/{job['ingestionJobId']}"
    deadline = time.monotonic() + 30
    while len(stub_embedder.requests) == embedded:  # the first documents are being embedded
        assert time.monotonic() < deadline
        time.sleep(0.05)

    res = client.post(f"{one}/stop")
    assert res.status_code == 200, res.text
    assert res.json()["status"] == "STOPPING"
    assert client.delete(data_source).status_code == 409  # not while it runs
    deadline = time.monotonic() + 60
    while (job := client.get(one).json())["status"] == "STOPPING":
        assert time.monotonic() < deadline
        time.sleep(0.2)
    assert job["status"] == "STOPPED"
    modified = counts(job)["modified"]
    assert 0 < modified < 12  # the documents in progress, not those queued
    assert len(stub_embedder.requests) - embedded == modified
    # Deletions come before indexing: the removed file was gone before the stop.
    assert counts(job)["deleted"] == 1
    assert "gone.txt" not in documents(client, data_source)
    res = client.post(f"{one}/stop")
    assert res.status_code == 409
    assert "only a running job can be stopped" in res.json()["message"]

    stub_embedder.delay = 0
    job = sync(client, data_source)
    assert counts(job) == {
        "scanned": 12,
        "new": 0,
        "modified": 12 - modified,
        "deleted": 0,
        "failed": 0,
    }
    assert all(status == ("INDEXED", None) for status in documents(client, data_source).values())


def test_stale_chunks_are_deleted(
    client: TestClient,
    data_source: str,
    put: Callable[[dict[str, str | bytes]], None],
    env: dict[str, str],
) -> None:
    put({"docs/a.txt": "a"})
    sync(client, data_source)
    indexed = chunks(env)
    # As a crash between writing a version and committing it would leave them,
    # and the chunks of a document no longer tracked.
    with psycopg.connect(env["VECTOR_DATABASE_URL"]) as conn:
        conn.execute(
            "INSERT INTO docs (id, document_id, data_source_id, document_version, source_uri,"
            " text, embedding, metadata)"
            " SELECT id || '-stale', document_id, data_source_id, 'other:version', source_uri,"
            " 'stale', embedding, metadata FROM docs"
            " UNION ALL SELECT id || '-orphan', gen_random_uuid(), data_source_id,"
            " document_version, source_uri, 'orphan', embedding, metadata FROM docs"
        )
    assert len(chunks(env)["a.txt"]) == 3
    job = sync(client, data_source)
    assert counts(job)["scanned"] == 1
    assert chunks(env) == indexed


def test_a_job_fails_when_its_vector_table_is_gone(
    client: TestClient,
    data_source: str,
    put: Callable[[dict[str, str | bytes]], None],
    env: dict[str, str],
) -> None:
    put({"docs/a.txt": "a"})
    with psycopg.connect(env["VECTOR_DATABASE_URL"], autocommit=True) as conn:
        conn.execute("DROP TABLE docs")
    job = sync(client, data_source)
    assert job["status"] == "FAILED"
    [why] = job["failureReasons"]
    assert "docs" in why
    # The deletions found it gone, before any document was indexed.
    assert documents(client, data_source)["a.txt"] == (
        "FAILED",
        "the sync ended before this document was indexed",
    )
