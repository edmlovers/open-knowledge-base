"""The LiteLLM adapter against a real HTTP server speaking the OpenAI API."""

import json
import threading
from collections.abc import Callable, Iterator
from datetime import timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, override

import pytest

from okb.adapters.providers import embedding_models
from okb.adapters.providers.litellm_embeddings import (
    LiteLlmEmbedder,
    LiteLlmOptions,
    MissingApiKey,
)
from okb.config import AppConfig
from okb.core.embedding import InputType
from okb.core.errors import ConfigError, ProviderError

type Reply = tuple[int, dict[str, str], Any]
"""Status, headers, JSON body (or a raw string)."""


class Provider:
    """Records each request and answers with `reply(request)`."""

    def __init__(self) -> None:
        self.url = ""
        self.requests: list[dict[str, Any]] = []
        self.reply: Callable[[dict[str, Any]], Reply] = vectors_of_length


def vectors_of_length(request: dict[str, Any]) -> Reply:
    """One vector per text, holding its length, in reverse order."""
    data = [{"index": i, "embedding": [float(len(t))]} for i, t in enumerate(request["input"])]
    return 200, {}, {"object": "list", "data": data[::-1], "model": "m", "usage": {}}


@pytest.fixture
def provider() -> Iterator[Provider]:
    state = Provider()

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            request["authorization"] = self.headers.get("Authorization")
            state.requests.append(request)
            status, headers, body = state.reply(request)
            raw = (body if isinstance(body, str) else json.dumps(body)).encode()
            self.send_response(status)
            for name, value in {"Content-Type": "application/json", **headers}.items():
                self.send_header(name, value)
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        @override
        def log_message(self, format: str, *args: Any) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    state.url = f"http://127.0.0.1:{server.server_address[1]}/v1"
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield state
    finally:
        server.shutdown()
        server.server_close()


def embedder(provider: Provider, **options: Any) -> LiteLlmEmbedder:
    return LiteLlmEmbedder(
        LiteLlmOptions(**({"model": "openai/m", "api_base": provider.url} | options))
    )


async def test_batches_prefixes_and_orders_by_index(provider: Provider) -> None:
    e = embedder(provider, batch_size=2, document_prefix="doc: ", api_key="sk-1")
    assert await e.embed(InputType.DOCUMENT, ["a", "bb", "ccc"]) == [[6.0], [7.0], [8.0]]
    assert [r["input"] for r in provider.requests] == [["doc: a", "doc: bb"], ["doc: ccc"]]
    assert {r["model"] for r in provider.requests} == {"m"}
    assert provider.requests[0]["authorization"] == "Bearer sk-1"


async def test_query_prefix_and_no_key(provider: Provider, monkeypatch: pytest.MonkeyPatch) -> None:
    # A key in the environment must never reach a provider that needs none.
    monkeypatch.setenv("OPENAI_API_KEY", "sk-from-env")
    e = embedder(provider, query_prefix="q: ")
    assert await e.embed(InputType.QUERY, ["x"]) == [[4.0]]
    assert await e.embed(InputType.DOCUMENT, ["x"]) == [[1.0]]
    assert await e.embed(InputType.DOCUMENT, []) == []
    assert {r["authorization"] for r in provider.requests} == {"Bearer no-api-key"}


async def test_asks_for_dimensions_only_when_configured(provider: Provider) -> None:
    # Any model name, not only OpenAI's `text-embedding-3`: LiteLLM refuses
    # the parameter for others unless told to let it through.
    await embedder(provider, model="openai/Qwen/Qwen3-Embedding-0.6B", dimensions=256).embed(
        InputType.QUERY, ["x"]
    )
    await embedder(provider).embed(InputType.QUERY, ["x"])
    assert [r.get("dimensions") for r in provider.requests] == [256, None]


async def test_a_missing_key_fails_at_call_time(provider: Provider) -> None:
    e = embedder(provider, api_key=MissingApiKey("OPENAI_API_KEY"))
    with pytest.raises(ConfigError, match="OPENAI_API_KEY is not set"):
        await e.embed(InputType.QUERY, ["x"])
    assert provider.requests == []


def test_rejects_a_bad_batch_size(provider: Provider) -> None:
    with pytest.raises(ConfigError):
        embedder(provider, batch_size=0)


ERROR = {"error": {"message": "slow down"}}


@pytest.mark.parametrize(
    ("reply", "retryable", "retry_after", "message"),
    [
        (
            (429, {"Retry-After": "1.5"}, ERROR),
            True,
            timedelta(seconds=1.5),
            "returned 429: slow down",
        ),
        ((503, {"Retry-After": "soon"}, ERROR), True, None, "returned 503"),
        ((500, {"Retry-After": "-1"}, ERROR), True, None, "returned 500"),
        ((502, {"Retry-After": "inf"}, ERROR), True, None, "returned 502"),
        ((400, {}, {"error": {"message": "x" * 600}}), False, None, "x" * 500 + "…"),
        (
            (401, {}, {"error": {"message": "Incorrect API key provided: sk-ab***wxyz"}}),
            False,
            None,
            "rejected the API key",
        ),
        (
            (200, {}, {"object": "list", "data": [], "model": "m"}),
            False,
            None,
            "0 embeddings for 1",
        ),
        (
            (200, {}, {"object": "list", "model": "m", "data": [{"index": 3, "embedding": [1.0]}]}),
            False,
            None,
            "out of range",
        ),
    ],
)
async def test_maps_failures_and_never_retries(
    provider: Provider,
    reply: Reply,
    retryable: bool,
    retry_after: timedelta | None,
    message: str,
) -> None:
    provider.reply = lambda _request: reply
    with pytest.raises(ProviderError) as caught:
        await embedder(provider).embed(InputType.DOCUMENT, ["x"])
    assert caught.value.retryable is retryable
    assert caught.value.retry_after == retry_after
    assert message in caught.value.message
    assert "sk-ab" not in caught.value.message
    assert "litellm" not in caught.value.message
    # Retrying is the caller's decision.
    assert len(provider.requests) == 1


async def test_a_repeated_index_is_an_error(provider: Provider) -> None:
    data = [{"index": 0, "embedding": [1.0]}, {"index": 0, "embedding": [2.0]}]
    provider.reply = lambda _r: (200, {}, {"object": "list", "data": data, "model": "m"})
    with pytest.raises(ProviderError, match="repeated"):
        await embedder(provider).embed(InputType.DOCUMENT, ["a", "b"])


async def test_connection_failures_are_retryable() -> None:
    e = LiteLlmEmbedder(LiteLlmOptions(model="openai/m", api_base="http://127.0.0.1:1/v1"))
    with pytest.raises(ProviderError) as caught:
        await e.embed(InputType.DOCUMENT, ["x"])
    assert caught.value.retryable
    assert "Connection error" in caught.value.message


async def test_asks_for_dimensions_when_the_entry_says_so(provider: Provider) -> None:
    config = AppConfig.from_dict(
        {
            "version": 1,
            "app_db": {"url_env": "APP_DATABASE_URL"},
            "providers": {"local": {"kind": "openai_compatible", "base_url": provider.url}},
            "embedding_models": [
                {
                    "id": "short",
                    "provider": "local",
                    "model": "m",
                    "dimensions": 256,
                    "request_dimensions": True,
                },
                {"id": "native", "provider": "local", "model": "m", "dimensions": 768},
            ],
        }
    )
    models = embedding_models(config, {})
    await models["short"].embed(InputType.QUERY, ["x"])
    await models["native"].embed(InputType.QUERY, ["x"])
    assert [r.get("dimensions") for r in provider.requests] == [256, None]


def test_builds_one_embedder_per_callable_model(example_toml: str) -> None:
    config = AppConfig.from_toml_str(example_toml)
    models = embedding_models(config, {"OPENAI_API_KEY": "sk"})
    # Cohere embeddings are not supported yet.
    assert set(models) == {"openai-small", "local-nomic"}
