import os
from pathlib import Path

from fastapi.testclient import TestClient

from okb.config import AppConfig
from okb.server import create_app, openapi_json
from tests.conftest import assert_no_leak


def test_healthz(example_toml: str) -> None:
    res = TestClient(create_app(AppConfig.from_toml_str(example_toml))).get("/healthz")
    assert (res.status_code, res.text) == (200, "ok")


def test_serves_openapi_document(example_toml: str) -> None:
    client = TestClient(create_app(AppConfig.from_toml_str(example_toml)))
    res = client.get("/v1/openapi.json")
    assert_no_leak("/v1/openapi.json", res.text)
    paths = res.json()["paths"]
    assert set(paths) >= {"/v1/embedding-models", "/v1/rerank-models", "/v1/vector-stores"}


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
