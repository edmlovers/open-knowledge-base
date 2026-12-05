import pytest
from fastapi import APIRouter, FastAPI
from fastapi.testclient import TestClient
from pydantic import BaseModel

from okb.core import errors
from okb.server.data_plane import BedrockRoute
from okb.server.errors import install


@pytest.mark.parametrize(
    ("error", "status", "message"),
    [
        (errors.InvalidInputError("bad name"), 400, "bad name"),
        (errors.NotFoundError("kb 1"), 404, "kb 1"),
        (errors.ConflictError("exists"), 409, "exists"),
        (errors.UnsupportedError("no hybrid"), 422, "no hybrid"),
        (errors.ProviderError("down", retryable=True), 502, "down"),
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


@pytest.mark.parametrize(
    ("error", "status", "code", "message"),
    [
        (errors.InvalidInputError("bad"), 400, "ValidationException", "bad"),
        (errors.UnsupportedError("no hybrid"), 400, "ValidationException", "no hybrid"),
        (errors.NotFoundError("kb 1"), 404, "ResourceNotFoundException", "kb 1"),
        (errors.ConflictError("busy"), 409, "ConflictException", "busy"),
        (errors.ProviderError("down", retryable=True), 424, "DependencyFailedException", "down"),
        (
            errors.StorageError("db", retryable=True),
            500,
            "InternalServerException",
            "Internal Server Error",
        ),
        (
            errors.ConfigError("OPENAI_API_KEY is not set"),
            500,
            "InternalServerException",
            "Internal Server Error",
        ),
    ],
)
def test_data_plane_errors_take_the_aws_shape(
    error: errors.OkbError, status: int, code: str, message: str
) -> None:
    app = FastAPI()
    install(app)
    router = APIRouter(route_class=BedrockRoute)

    @router.post("/boom")
    def boom(_body: Body) -> None:
        raise error

    app.include_router(router)
    client = TestClient(app, raise_server_exceptions=False)

    res = client.post("/boom", json={"count": 1})
    assert (res.status_code, res.headers["x-amzn-ErrorType"], res.json()) == (
        status,
        code,
        {"message": message},
    )
    res = client.post("/boom", json={"count": "x"})
    assert (res.status_code, res.headers["x-amzn-ErrorType"]) == (400, "ValidationException")
    assert res.json()["message"].startswith("count: ")


class Body(BaseModel):
    count: int


def test_unexpected_data_plane_errors_take_the_aws_shape() -> None:
    app = FastAPI()
    install(app)
    router = APIRouter(route_class=BedrockRoute)

    @router.post("/boom")
    def boom() -> None:
        raise ValueError("secret detail")

    app.include_router(router)
    res = TestClient(app, raise_server_exceptions=False).post("/boom")
    assert (res.status_code, res.headers["x-amzn-ErrorType"], res.json()) == (
        500,
        "InternalServerException",
        {"message": "Internal Server Error"},
    )
