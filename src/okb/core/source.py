"""Where documents come from (S3 in v1)."""

from contextlib import AbstractAsyncContextManager
from dataclasses import dataclass
from typing import Protocol

from okb.core.errors import ParseError
from okb.core.model import DataSourceConfiguration


@dataclass(frozen=True, slots=True)
class SourceObject:
    """An object listed by a source, without its content."""

    uri: str
    """e.g. `s3://bucket/key`."""
    version: str
    """Changes whenever the content or the document's metadata file changes
    (see `okb.core.metadata.document_version`)."""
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
    """As `SourceObject.version`, of what was read."""
    content_type: str | None
    data: bytes
    metadata: bytes | None = None
    """The document's metadata file, if it has one."""


class DocumentSource(Protocol):
    async def list(self, cursor: str | None) -> ListPage:
        """Lists documents one page at a time. Metadata files
        (`*.metadata.json`) are not documents: they count in their document's
        version."""
        ...

    async def fetch(self, uri: str, *, max_bytes: int) -> FetchedObject:
        """Reads a document and its metadata file. Fails with `ParseError`
        (see `check_size`) without reading it if it is larger than
        `max_bytes`, or if its metadata file is larger than
        `okb.core.metadata.MAX_METADATA_BYTES`."""
        ...


def check_size(size: int, max_bytes: int) -> None:
    if size > max_bytes:
        raise ParseError(
            f"the document is {size / 2**20:.1f} MiB; the limit is {max_bytes / 2**20:g} MiB"
        )


class SourceAccess(Protocol):
    """Checks a data source's configuration against the real service."""

    async def check(self, configuration: DataSourceConfiguration) -> None:
        """Fails with `InvalidInputError`, saying why, unless the server can list
        the configured location with its own credentials."""
        ...


class DocumentSources(Protocol):
    """Opens a data source's location for a sync."""

    def open(
        self, configuration: DataSourceConfiguration
    ) -> AbstractAsyncContextManager[DocumentSource]:
        """The documents at the configured location, for one sync. Fails with
        `InvalidInputError` if the configuration names an unknown connection."""
        ...
