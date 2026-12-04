import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from okb.core import errors
from okb.server.errors import install


@pytest.mark.parametrize(
    ("error", "status", "message"),
    [
        (errors.InvalidInputError("bad name"), 400, "bad name"),
        (errors.NotFoundError("kb 1"), 404, "kb 1"),
        (errors.ConflictError("exists"), 409, "exists"),
        (errors.UnsupportedError("no hybrid"), 422, "no hybrid"),
        (errors.ProviderError("down", retryable=True), 502, "Bad Gateway"),
        (errors.StorageError("db", retryable=True), 503, "Service Unavailable"),
        (errors.InternalError("secret detail"), 500, "Internal Server Error"),
        (errors.ConfigError("secret detail"), 500, "Internal Server Error"),
    ],
)
def test_maps_domain_errors_to_http(error: errors.OkbError, status: int, message: str) -> None:
    app = FastAPI()
    install(app)

    @app.get("/boom")
    def boom() -> None:
        raise error

    res = TestClient(app, raise_server_exceptions=False).get("/boom")
    assert (res.status_code, res.json()) == (status, {"message": message})
