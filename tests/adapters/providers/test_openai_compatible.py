import json
from datetime import timedelta

import httpx
import pytest

from okb.adapters.providers import embedding_models
from okb.adapters.providers.openai_compatible import (
    MissingApiKey,
    OpenAiCompatibleEmbedder,
    OpenAiCompatibleOptions,
)
from okb.config import AppConfig
from okb.core.embedding import InputType
from okb.core.errors import ConfigError, ProviderError


def embedder(handler: httpx.MockTransport, **options: object) -> OpenAiCompatibleEmbedder:
    defaults: dict[str, object] = {"base_url": "http://provider/v1/", "model": "m"}
    return OpenAiCompatibleEmbedder(
        OpenAiCompatibleOptions(**(defaults | options)),  # type: ignore[arg-type]
        client=httpx.AsyncClient(transport=handler),
    )


def echo(seen: list[httpx.Request]) -> httpx.MockTransport:
    """Answers each text with a vector holding its length, in reverse order."""

    def handle(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        texts = json.loads(request.content)["input"]
        data = [{"index": i, "embedding": [float(len(t))]} for i, t in enumerate(texts)]
        return httpx.Response(200, json={"data": data[::-1]})

    return httpx.MockTransport(handle)


async def test_batches_prefixes_and_orders_by_index() -> None:
    seen: list[httpx.Request] = []
    e = embedder(echo(seen), batch_size=2, document_prefix="doc: ", api_key="sk-1")
    vectors = await e.embed(InputType.DOCUMENT, ["a", "bb", "ccc"])
    assert vectors == [[6.0], [7.0], [8.0]]
    assert [json.loads(r.content)["input"] for r in seen] == [["doc: a", "doc: bb"], ["doc: ccc"]]
    assert {str(r.url) for r in seen} == {"http://provider/v1/embeddings"}
    assert seen[0].headers["authorization"] == "Bearer sk-1"
    assert json.loads(seen[0].content)["model"] == "m"
    await e.aclose()


async def test_query_prefix_and_no_key() -> None:
    seen: list[httpx.Request] = []
    e = embedder(echo(seen), query_prefix="q: ")
    assert await e.embed(InputType.QUERY, ["x"]) == [[4.0]]
    assert "authorization" not in seen[0].headers
    assert await e.embed(InputType.DOCUMENT, ["x"]) == [[1.0]]
    assert await e.embed(InputType.DOCUMENT, []) == []


async def test_a_missing_key_fails_at_call_time() -> None:
    e = embedder(echo([]), api_key=MissingApiKey("OPENAI_API_KEY"))
    with pytest.raises(ConfigError, match="OPENAI_API_KEY is not set"):
        await e.embed(InputType.QUERY, ["x"])


def test_rejects_a_bad_batch_size() -> None:
    with pytest.raises(ConfigError):
        embedder(echo([]), batch_size=0)


def respond(response: httpx.Response) -> httpx.MockTransport:
    return httpx.MockTransport(lambda _request: response)


@pytest.mark.parametrize(
    ("response", "retryable", "retry_after", "message"),
    [
        (
            httpx.Response(429, headers={"Retry-After": "1.5"}, text="slow down"),
            True,
            timedelta(seconds=1.5),
            "429 Too Many Requests: slow down",
        ),
        (httpx.Response(503, headers={"Retry-After": "soon"}), True, None, "503"),
        (httpx.Response(500, headers={"Retry-After": "-1"}), True, None, "500"),
        (httpx.Response(502, headers={"Retry-After": "inf"}), True, None, "502"),
        (httpx.Response(400, text="x" * 600), False, None, "x" * 500 + "…"),
        (
            httpx.Response(401, text="Incorrect API key provided: sk-ab***wxyz"),
            False,
            None,
            "rejected the API key",
        ),
        (httpx.Response(200, text="not json"), False, None, "unexpected embedding response"),
        (httpx.Response(200, json={"data": []}), False, None, "0 embeddings for 1 inputs"),
        (
            httpx.Response(200, json={"data": [{"index": 3, "embedding": [1.0]}]}),
            False,
            None,
            "out of range",
        ),
    ],
)
async def test_maps_failures(
    response: httpx.Response,
    retryable: bool,
    retry_after: timedelta | None,
    message: str,
) -> None:
    with pytest.raises(ProviderError) as caught:
        await embedder(respond(response)).embed(InputType.DOCUMENT, ["x"])
    assert caught.value.retryable is retryable
    assert caught.value.retry_after == retry_after
    assert message in caught.value.message
    assert "sk-ab" not in caught.value.message


async def test_a_repeated_index_is_an_error() -> None:
    body = {"data": [{"index": 0, "embedding": [1.0]}, {"index": 0, "embedding": [2.0]}]}
    with pytest.raises(ProviderError, match="repeated"):
        await embedder(respond(httpx.Response(200, json=body))).embed(
            InputType.DOCUMENT, ["a", "b"]
        )


async def test_connection_failures_are_retryable() -> None:
    def fail(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    with pytest.raises(ProviderError) as caught:
        await embedder(httpx.MockTransport(fail)).embed(InputType.DOCUMENT, ["x"])
    assert caught.value.retryable


def test_builds_one_embedder_per_callable_model(example_toml: str) -> None:
    config = AppConfig.from_toml_str(example_toml)
    models = embedding_models(config, {"OPENAI_API_KEY": "sk"})
    # Cohere embeddings are not supported yet.
    assert set(models) == {"openai-small", "local-nomic"}
