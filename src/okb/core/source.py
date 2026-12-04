"""Where documents come from (S3 in v1)."""

from dataclasses import dataclass
from typing import Any, Protocol

from okb.core.model import DataSourceConfiguration


@dataclass(frozen=True, slots=True)
class SourceObject:
    """An object listed by a source, without its content."""

    uri: str
    """e.g. `s3://bucket/key`."""
    version: str
    """Changes whenever the content changes (S3 ETag)."""
    size: int


@dataclass(frozen=True, slots=True)
class ListPage:
    objects: list[SourceObject]
    next_cursor: str | None
    """Pass back to `DocumentSource.list` to get the next page."""


@dataclass(frozen=True, slots=True)
class FetchedObject:
    uri: str
    version: str
    content_type: str | None
    data: bytes


class DocumentSource(Protocol):
    async def list(self, cursor: str | None) -> ListPage:
        """Lists documents one page at a time. Sidecar `*.metadata.json`
        files are not returned as documents."""
        ...

    async def fetch(self, uri: str) -> FetchedObject: ...

    async def fetch_metadata(self, uri: str) -> dict[str, Any] | None:
        """Reads the Bedrock-style sidecar (`<uri>.metadata.json`) and returns
        its `metadataAttributes`, if the sidecar exists."""
        ...


class SourceAccess(Protocol):
    """Checks a data source's configuration against the real service."""

    async def check(self, configuration: DataSourceConfiguration) -> None:
        """Fails with `InvalidInputError`, saying why, unless the server can list
        the configured location with its own credentials."""
        ...
