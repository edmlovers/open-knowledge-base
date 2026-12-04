"""Provider adapters.

- `openai_compatible`: `EmbeddingProvider` over `/embeddings`, applying the
  catalog's `query_prefix` / `document_prefix`.
- Planned: `cohere` native embeddings (with `input_type`) and Cohere-style
  `/rerank` (Cohere, Jina, Voyage, TEI).
"""

import logging
from collections.abc import Mapping

from okb.adapters.providers.openai_compatible import (
    MissingApiKey,
    OpenAiCompatibleEmbedder,
    OpenAiCompatibleOptions,
)
from okb.config import AppConfig, CohereProvider, OpenaiCompatibleProvider
from okb.core.embedding import EmbeddingProvider

__all__ = [
    "MissingApiKey",
    "OpenAiCompatibleEmbedder",
    "OpenAiCompatibleOptions",
    "embedding_models",
]

log = logging.getLogger(__name__)


def embedding_models(config: AppConfig, env: Mapping[str, str]) -> dict[str, EmbeddingProvider]:
    """One `EmbeddingProvider` per `[[embedding_models]]` entry whose provider
    kind this build supports, by catalog id. Nothing connects yet.

    Secrets are read from `env`, never from the file. Entries of an
    unsupported kind are left out; using them fails at the call site.
    """
    models: dict[str, EmbeddingProvider] = {}
    for entry in config.embedding_models:
        match config.providers[entry.provider]:
            case OpenaiCompatibleProvider(base_url=base_url, api_key_env=key_env):
                models[entry.id] = OpenAiCompatibleEmbedder(
                    OpenAiCompatibleOptions(
                        base_url=base_url,
                        model=entry.model,
                        api_key=_api_key(key_env, env),
                        query_prefix=entry.query_prefix,
                        document_prefix=entry.document_prefix,
                    )
                )
            case CohereProvider():
                log.warning(
                    "embedding model %r: Cohere embeddings are not supported yet; "
                    "this model cannot be used",
                    entry.id,
                )
    return models


def _api_key(name: str | None, env: Mapping[str, str]) -> str | MissingApiKey | None:
    if name is None:
        return None
    return env.get(name) or MissingApiKey(name)
