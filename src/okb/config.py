"""The server configuration file (TOML).

The file is where the admin declares **which options exist**: providers, the
embedding/rerank model catalog, vector store connections and S3 connections. Users pick from
this catalog in the UI when they create a knowledge base.

Secrets are never written in the file: only the name of the environment
variable that holds them (`*_env`).
"""

import ipaddress
import tomllib
from pathlib import Path
from typing import Annotated, Any, Literal, Self
from urllib.parse import urlsplit

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
    model_validator,
)

from okb.core.errors import ConfigError

CONFIG_VERSION = 1
"""The only config format version this build understands."""


class _Strict(BaseModel):
    # Strict types: `dimensions = "1536"` or `= true` is an error, not a coercion.
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)


class ServerConfig(_Strict):
    bind: str = "127.0.0.1:8080"
    """`host:port`, with IPv6 hosts in brackets (`[::1]:8080`)."""

    @field_validator("bind")
    @classmethod
    def _check_bind(cls, value: str) -> str:
        parse_socket_addr(value)
        return value

    @property
    def host(self) -> str:
        return parse_socket_addr(self.bind)[0]

    @property
    def port(self) -> int:
        return parse_socket_addr(self.bind)[1]


def parse_socket_addr(value: str) -> tuple[str, int]:
    """Parses `ip:port` (IP literal, not a hostname) into `(ip, port)`."""
    host, sep, port = value.rpartition(":")
    if not sep or not port.isdigit():
        raise ValueError(f"invalid socket address {value!r}: expected ip:port")
    if host.startswith("[") and host.endswith("]"):
        host = host[1:-1]
        ipaddress.IPv6Address(host)
    else:
        ipaddress.IPv4Address(host)
    port_number = int(port)
    if port_number > 65535:
        raise ValueError(f"invalid port in {value!r}")
    return host, port_number


class IngestionConfig(_Strict):
    concurrent_documents: int = Field(default=8, gt=0)
    """Documents this server indexes at once, across all syncs. Each one holds
    a document in memory and calls the embedding provider."""


class AppDbConfig(_Strict):
    url_env: str
    """Environment variable holding the Postgres URL of the app database."""


class OpenaiCompatibleProvider(_Strict):
    """Any server speaking the OpenAI `/v1/embeddings` API
    (OpenAI, Ollama, vLLM, LM Studio, TEI, ...)."""

    kind: Literal["openai_compatible"]
    base_url: str
    api_key_env: str | None = None


class CohereProvider(_Strict):
    """Cohere's native API (embeddings with `input_type`, `/rerank`)."""

    kind: Literal["cohere"]
    base_url: str | None = None
    api_key_env: str


type ProviderConfig = Annotated[
    OpenaiCompatibleProvider | CohereProvider, Field(discriminator="kind")
]


class EmbeddingModelConfig(_Strict):
    id: str
    """Stable id that knowledge bases reference. Never reuse an id for a
    different model."""
    provider: str
    model: str
    dimensions: int = Field(gt=0)
    """Length of the vectors the model returns."""
    request_dimensions: bool = False
    """Ask the API for vectors of `dimensions`, for models that can shorten
    theirs (OpenAI `text-embedding-3`, Gemini, Cohere v4, Voyage, Jina, Qwen3).
    Off by default: many servers reject the parameter for other models."""
    display_name: str | None = None
    query_prefix: str | None = None
    """Prepended to queries for models that need it (nomic, e5, bge, ...)."""
    document_prefix: str | None = None
    """Prepended to documents for models that need it."""


class RerankModelConfig(_Strict):
    id: str
    provider: str
    model: str
    display_name: str | None = None


class PgvectorStoreConfig(_Strict):
    kind: Literal["pgvector"]
    url_env: str
    """Environment variable holding the Postgres URL of the vector database."""
    display_name: str | None = None


type VectorStoreConfig = PgvectorStoreConfig


class S3ConnectionConfig(_Strict):
    """An S3 service data sources read from: AWS S3 or an S3-compatible one
    (MinIO, R2, ...). Users pick a connection by id; they never see its URL or
    credentials."""

    endpoint_url: str | None = None
    """For S3-compatible services. `None` = AWS S3."""
    region: str | None = None
    """`None` = `AWS_REGION` / `AWS_DEFAULT_REGION`, else `us-east-1`."""
    access_key_id_env: str | None = None
    """Environment variable holding the access key id. Without it and
    `secret_access_key_env`, botocore's default chain finds credentials
    (profiles, instance roles, ...)."""
    secret_access_key_env: str | None = None
    session_token_env: str | None = None
    ca_bundle: str | None = None
    """A PEM file of extra CA certificates to trust, for a service behind a
    private CA."""
    display_name: str | None = None

    @field_validator("endpoint_url")
    @classmethod
    def _check_endpoint_url(cls, value: str | None) -> str | None:
        if value is None:
            return None
        url = urlsplit(value)
        if url.scheme not in {"http", "https"} or not url.hostname:
            raise ValueError("must be an http:// or https:// URL")
        if url.query or url.fragment or url.username or url.password:
            raise ValueError("must not carry a query, a fragment or credentials")
        return value.rstrip("/")

    @model_validator(mode="after")
    def _check_keys(self) -> Self:
        if (self.access_key_id_env is None) != (self.secret_access_key_env is None):
            raise ValueError("set both access_key_id_env and secret_access_key_env, or neither")
        if self.session_token_env is not None and self.access_key_id_env is None:
            raise ValueError("session_token_env needs access_key_id_env")
        return self


class AppConfig(_Strict):
    version: int
    server: ServerConfig = Field(default_factory=ServerConfig)
    ingestion: IngestionConfig = Field(default_factory=IngestionConfig)
    app_db: AppDbConfig
    providers: dict[str, ProviderConfig] = Field(default_factory=dict)
    embedding_models: list[EmbeddingModelConfig] = Field(default_factory=list)
    rerank_models: list[RerankModelConfig] = Field(default_factory=list)
    vector_stores: dict[str, VectorStoreConfig] = Field(default_factory=dict)
    s3_connections: dict[str, S3ConnectionConfig] = Field(default_factory=dict)

    @classmethod
    def from_toml_str(cls, text: str) -> Self:
        try:
            data = tomllib.loads(text)
        except tomllib.TOMLDecodeError as e:
            raise ConfigError(str(e)) from e
        return cls.from_dict(data)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Self:
        try:
            config = cls.model_validate(data)
        except ValidationError as e:
            raise ConfigError(_describe(e)) from e
        config.validate_catalog()
        return config

    @classmethod
    def load(cls, path: Path) -> Self:
        try:
            text = path.read_text(encoding="utf-8")
        except OSError as e:
            raise ConfigError(f"cannot read {path}: {e.strerror or e}") from e
        return cls.from_toml_str(text)

    def validate_catalog(self) -> None:
        """Checks the file on its own. Checks against stored knowledge bases
        (immutable model entries) happen at server startup and in `okb check-config`."""
        if self.version != CONFIG_VERSION:
            raise ConfigError(
                f"unsupported config version {self.version}; this build expects {CONFIG_VERSION}"
            )

        seen: set[str] = set()
        for m in self.embedding_models:
            if m.id in seen:
                raise ConfigError(f"duplicate embedding model id {m.id!r}")
            seen.add(m.id)
            self._require_provider(m.provider, "embedding model", m.id)

        seen = set()
        for r in self.rerank_models:
            if r.id in seen:
                raise ConfigError(f"duplicate rerank model id {r.id!r}")
            seen.add(r.id)
            self._require_provider(r.provider, "rerank model", r.id)

    def embedding_model(self, model_id: str) -> EmbeddingModelConfig | None:
        return next((m for m in self.embedding_models if m.id == model_id), None)

    def rerank_model(self, model_id: str) -> RerankModelConfig | None:
        return next((m for m in self.rerank_models if m.id == model_id), None)

    def _require_provider(self, provider: str, what: str, item_id: str) -> None:
        if provider not in self.providers:
            raise ConfigError(f"{what} {item_id!r} references unknown provider {provider!r}")


def _describe(error: ValidationError) -> str:
    """One line per problem, with a dotted path into the file."""
    lines = []
    for e in error.errors(include_url=False):
        location = ".".join(str(part) for part in e["loc"]) or "<root>"
        lines.append(f"{location}: {e['msg']}")
    return "; ".join(lines)
