"""Embeddings over the OpenAI `/embeddings` API, spoken by OpenAI, Ollama, vLLM,
LM Studio, TEI and others.

The API has no notion of query vs document, so models that need one (nomic,
e5, bge, ...) get it through the catalog's `query_prefix` / `document_prefix`,
prepended to every text.
"""

import logging
import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import timedelta
from http import HTTPStatus

import httpx
from pydantic import BaseModel, ValidationError

from okb.core.embedding import InputType
from okb.core.errors import ConfigError, ProviderError

log = logging.getLogger(__name__)

DEFAULT_BATCH_SIZE = 64
"""Texts per request when the caller does not say. Well under OpenAI's limit of
2048 inputs, and small enough for local servers."""

REQUEST_TIMEOUT = httpx.Timeout(120.0, connect=10.0)

MAX_ERROR_BODY = 500
"""Longest provider error body kept in an error message."""


@dataclass(frozen=True, slots=True)
class MissingApiKey:
    """The config names an environment variable that is not set.

    Calls fail with a configuration error instead of the server refusing to
    start, so an instance can run with only some providers set up.
    """

    env: str


@dataclass(frozen=True, slots=True)
class OpenAiCompatibleOptions:
    base_url: str
    """For example `https://api.openai.com/v1`."""
    model: str
    """Provider-side model name, sent as `model`."""
    api_key: str | MissingApiKey | None = field(default=None, repr=False)
    """`None` when the provider needs no key (a local Ollama, for example)."""
    query_prefix: str | None = None
    document_prefix: str | None = None
    batch_size: int = DEFAULT_BATCH_SIZE


class _Item(BaseModel):
    index: int
    embedding: list[float]


class _Response(BaseModel):
    data: list[_Item]


class OpenAiCompatibleEmbedder:
    """An `EmbeddingProvider` for one catalog model."""

    def __init__(
        self, options: OpenAiCompatibleOptions, *, client: httpx.AsyncClient | None = None
    ) -> None:
        if options.batch_size <= 0:
            raise ConfigError("batch size must be > 0")
        self._options = options
        self._endpoint = options.base_url.rstrip("/") + "/embeddings"
        self._client = client or httpx.AsyncClient(timeout=REQUEST_TIMEOUT)

    async def aclose(self) -> None:
        await self._client.aclose()

    async def embed(self, input_type: InputType, texts: Sequence[str]) -> list[list[float]]:
        prefix = self._prefix(input_type)
        size = self._options.batch_size
        vectors: list[list[float]] = []
        for start in range(0, len(texts), size):
            batch = [prefix + t for t in texts[start : start + size]]
            vectors.extend(await self._embed_batch(batch))
        return vectors

    def _prefix(self, input_type: InputType) -> str:
        match input_type:
            case InputType.QUERY:
                return self._options.query_prefix or ""
            case InputType.DOCUMENT:
                return self._options.document_prefix or ""

    def _headers(self) -> dict[str, str]:
        match self._options.api_key:
            case None:
                return {}
            case MissingApiKey(env=env):
                raise ConfigError(
                    f"the API key for model {self._options.model!r} is missing: "
                    f"environment variable {env} is not set"
                )
            case key:
                return {"Authorization": f"Bearer {key}"}

    async def _embed_batch(self, texts: list[str]) -> list[list[float]]:
        headers = self._headers()
        body = {"model": self._options.model, "input": texts, "encoding_format": "float"}
        try:
            response = await self._client.post(self._endpoint, json=body, headers=headers)
        except (httpx.TransportError, httpx.TimeoutException) as e:
            # Connection problems, timeouts and bodies cut off mid-way are
            # usually transient.
            raise ProviderError(f"embedding request failed: {e!r}", retryable=True) from e

        if not response.is_success:
            raise _status_error(response)
        try:
            parsed = _Response.model_validate_json(response.content)
        except ValidationError as e:
            raise ProviderError(
                f"unexpected embedding response: {e.error_count()} problem(s), "
                f"first: {e.errors(include_url=False)[0]['msg']}",
                retryable=False,
            ) from e
        return _order_vectors(parsed.data, len(texts))


def _order_vectors(items: list[_Item], expected: int) -> list[list[float]]:
    """The API returns an `index` per item; do not rely on response order."""
    if len(items) != expected:
        raise ProviderError(
            f"the provider returned {len(items)} embeddings for {expected} inputs",
            retryable=False,
        )
    slots: list[list[float] | None] = [None] * expected
    for item in items:
        if not 0 <= item.index < expected:
            raise ProviderError(f"embedding index {item.index} out of range", retryable=False)
        if slots[item.index] is not None:
            raise ProviderError(f"embedding index {item.index} repeated", retryable=False)
        slots[item.index] = item.embedding
    # Every slot is filled: `expected` distinct in-range indexes.
    return [v for v in slots if v is not None]


def _status_error(response: httpx.Response) -> ProviderError:
    """429 and 5xx are worth retrying; other errors (bad key, unknown model,
    input too long) are not.

    The body is kept in the message to say what to fix, except for 401/403:
    providers echo part of the key there (OpenAI: "Incorrect API key provided:
    sk-ab***wxyz"), and the message reaches API clients. It is logged instead.
    """
    status = response.status_code
    label = f"{status} {response.reason_phrase}".strip()
    retryable = status == HTTPStatus.TOO_MANY_REQUESTS or status >= 500
    if status in {HTTPStatus.UNAUTHORIZED, HTTPStatus.FORBIDDEN}:
        log.warning("the embedding provider rejected the credentials: %s %s", label, response.text)
        message = (
            f"embedding request returned {label}: the provider rejected the API key; "
            "ask the admin to check it"
        )
    else:
        body = response.text
        detail = body[:MAX_ERROR_BODY] + ("…" if len(body) > MAX_ERROR_BODY else "")
        message = f"embedding request returned {label}: {detail.strip()}"
    return ProviderError(
        message,
        retryable=retryable,
        retry_after=_retry_after(response) if retryable else None,
    )


def _retry_after(response: httpx.Response) -> timedelta | None:
    """`Retry-After` in seconds. The HTTP-date form is rare for these APIs and is
    ignored, leaving the delay to the caller's backoff."""
    value = response.headers.get("retry-after")
    if value is None:
        return None
    try:
        seconds = float(value.strip())
    except ValueError:
        return None
    if not math.isfinite(seconds) or seconds < 0:
        return None
    return timedelta(seconds=seconds)
