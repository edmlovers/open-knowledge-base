"""`EmbeddingProvider` over [LiteLLM](https://docs.litellm.ai/), which speaks the
embedding APIs of OpenAI-compatible servers (OpenAI, Ollama, vLLM, LM Studio,
TEI, ...) and of vendors with their own (Cohere, Voyage, Bedrock, ...).

LiteLLM only makes the call. okb keeps what decides the meaning of vectors and
how failures are handled:

- the catalog's `query_prefix` / `document_prefix`, prepended to every text for
  models that need them (nomic, e5, bge, ...);
- batching, so one call never exceeds what a local server accepts;
- retries: LiteLLM and the OpenAI client do none, and failures become
  `ProviderError`s whose `retryable` / `retry_after` the caller acts on;
- the API key: always passed explicitly, so LiteLLM never falls back to a key
  it finds in the environment (`OPENAI_API_KEY`, ...) and sends it to another
  provider.
"""

import logging
import math
import os
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import timedelta
from http import HTTPStatus
from typing import TYPE_CHECKING, Any

from okb.core.embedding import InputType
from okb.core.errors import ConfigError, ProviderError

if TYPE_CHECKING:
    from types import ModuleType

log = logging.getLogger(__name__)

DEFAULT_BATCH_SIZE = 64
"""Texts per request. Well under OpenAI's limit of 2048 inputs, and small enough
for local servers."""

REQUEST_TIMEOUT_SECONDS = 120.0

MAX_ERROR_DETAIL = 500
"""Longest provider error text kept in an error message."""

_LITELLM_PREFIX = re.compile(r"^(litellm\.\w+: )?(\w+: )?(\w+Exception - )?(Error code: \d+ - )?")
"""What LiteLLM puts before the provider's own message
(`litellm.RateLimitError: RateLimitError: OpenAIException - Error code: 429 - `)."""

NO_API_KEY = "no-api-key"
"""Sent to providers that need no key (a local Ollama): the OpenAI client
refuses to run without one, and an explicit value stops LiteLLM from using a
key it finds in the environment."""


@dataclass(frozen=True, slots=True)
class MissingApiKey:
    """The config names an environment variable that is not set.

    Calls fail with a configuration error instead of the server refusing to
    start, so an instance can run with only some providers set up.
    """

    env: str


@dataclass(frozen=True, slots=True)
class LiteLlmOptions:
    model: str
    """LiteLLM model name, with its provider prefix (`openai/text-embedding-3-small`)."""
    api_base: str | None = None
    api_key: str | MissingApiKey | None = field(default=None, repr=False)
    """`None` when the provider needs no key."""
    dimensions: int | None = None
    """Vector length to ask for; `None` keeps the model's own."""
    query_prefix: str | None = None
    document_prefix: str | None = None
    batch_size: int = DEFAULT_BATCH_SIZE


_litellm: ModuleType | None = None


def _load_litellm() -> ModuleType:
    """Imports LiteLLM on first use: it takes seconds, which every `okb` command
    would otherwise pay."""
    global _litellm  # noqa: PLW0603 (a lazily imported module)
    if _litellm is None:
        # Use the model price list bundled with LiteLLM instead of downloading
        # it at import: okb must work offline.
        os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")
        import litellm  # noqa: PLC0415

        litellm.suppress_debug_info = True
        # okb owns retries. `max_retries=0` per call is not enough: LiteLLM's
        # OpenAI route reads it as `max_retries or DEFAULT_MAX_RETRIES`.
        litellm.DEFAULT_MAX_RETRIES = 0  # type: ignore[attr-defined]  # set at runtime
        _litellm = litellm
    return _litellm


class LiteLlmEmbedder:
    """An `EmbeddingProvider` for one catalog model."""

    def __init__(self, options: LiteLlmOptions) -> None:
        if options.batch_size <= 0:
            raise ConfigError("batch size must be > 0")
        self._options = options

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

    def _api_key(self) -> str:
        match self._options.api_key:
            case None:
                return NO_API_KEY
            case MissingApiKey(env=env):
                raise ConfigError(
                    f"the API key for model {self._options.model!r} is missing: "
                    f"environment variable {env} is not set"
                )
            case key:
                return key

    def _dimensions(self) -> dict[str, Any]:
        if self._options.dimensions is None:
            return {}
        # LiteLLM's OpenAI route refuses `dimensions` unless the model name
        # contains `text-embedding-3`; the admin asked for it, so let it through
        # to servers hosting other models (vLLM with Qwen3, ...).
        return {"dimensions": self._options.dimensions, "allowed_openai_params": ["dimensions"]}

    async def _embed_batch(self, texts: list[str]) -> list[list[float]]:
        api_key = self._api_key()
        litellm = _load_litellm()
        try:
            response = await litellm.aembedding(
                model=self._options.model,
                input=texts,
                api_base=self._options.api_base,
                api_key=api_key,
                encoding_format="float",
                timeout=REQUEST_TIMEOUT_SECONDS,
                max_retries=0,
                **self._dimensions(),
            )
        except Exception as e:
            raise _provider_error(e, litellm) from e
        return _order_vectors(response.data, len(texts))


def _order_vectors(items: Sequence[Any], expected: int) -> list[list[float]]:
    """The API returns an `index` per item; do not rely on response order."""
    if len(items) != expected:
        raise ProviderError(
            f"the provider returned {len(items)} embeddings for {expected} inputs",
            retryable=False,
        )
    slots: list[list[float] | None] = [None] * expected
    for item in items:
        index, embedding = _field(item, "index"), _field(item, "embedding")
        if not isinstance(index, int) or not isinstance(embedding, list):
            raise ProviderError("unexpected embedding response", retryable=False)
        if not 0 <= index < expected:
            raise ProviderError(f"embedding index {index} out of range", retryable=False)
        if slots[index] is not None:
            raise ProviderError(f"embedding index {index} repeated", retryable=False)
        slots[index] = [float(x) for x in embedding]
    # Every slot is filled: `expected` distinct in-range indexes.
    return [v for v in slots if v is not None]


def _field(item: Any, name: str) -> Any:
    return item.get(name) if isinstance(item, dict) else getattr(item, name, None)


def _provider_error(error: Exception, litellm: ModuleType) -> ProviderError:
    """Rate limits, server errors, timeouts and lost connections are worth
    retrying; other errors (bad key, unknown model, input too long) are not.

    The provider's message is kept to say what to fix, except on 401/403:
    providers echo part of the key there (OpenAI: "Incorrect API key provided:
    sk-ab***wxyz"), and the message reaches API clients. It is logged instead.
    """
    status = getattr(error, "status_code", None)
    transient = (
        litellm.RateLimitError,
        litellm.InternalServerError,
        litellm.ServiceUnavailableError,
        litellm.BadGatewayError,
        litellm.APIConnectionError,
        litellm.Timeout,
    )
    retryable = isinstance(error, transient) or (
        isinstance(status, int)
        and (status == HTTPStatus.TOO_MANY_REQUESTS or status >= HTTPStatus.INTERNAL_SERVER_ERROR)
    )
    # LiteLLM reports a refused connection as a 500 too ("Connection error.").
    label = f"returned {status}" if isinstance(status, int) else "failed"
    if isinstance(
        error, (litellm.AuthenticationError, litellm.PermissionDeniedError)
    ) or status in {
        HTTPStatus.UNAUTHORIZED,
        HTTPStatus.FORBIDDEN,
    }:
        log.warning("the embedding provider rejected the credentials: %s", error)
        message = (
            f"embedding request {label}: the provider rejected the API key; "
            "ask the admin to check it"
        )
    else:
        detail = _LITELLM_PREFIX.sub("", str(getattr(error, "message", "") or error)).strip()
        if len(detail) > MAX_ERROR_DETAIL:
            detail = detail[:MAX_ERROR_DETAIL] + "…"
        message = f"embedding request {label}: {detail}"
    return ProviderError(
        message, retryable=retryable, retry_after=_retry_after(error) if retryable else None
    )


def _retry_after(error: Exception) -> timedelta | None:
    """`Retry-After` in seconds, from the provider's response. The HTTP-date form
    is rare for these APIs and is ignored, leaving the delay to the caller's
    backoff."""
    headers = getattr(error, "litellm_response_headers", None)
    if headers is None:
        response = getattr(error, "response", None)
        headers = getattr(response, "headers", None)
    value = headers.get("retry-after") if headers is not None else None
    if not isinstance(value, str):
        return None
    try:
        seconds = float(value.strip())
    except ValueError:
        return None
    if not math.isfinite(seconds) or seconds < 0:
        return None
    return timedelta(seconds=seconds)
