"""Parsing: raw bytes to a structured `ParsedDocument`.

Parsers are synchronous and must be deterministic: the same bytes and config
always produce the same document. They run off the event loop with size and
time limits, since their input is untrusted.
"""

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Protocol

from okb.core.schema import ApiModel


class ParsingStrategy(StrEnum):
    NATIVE = "NATIVE"
    """Built-in parsers."""
    # Later: EXTERNAL (endpoint), LLM (model_id).


class ParsingConfiguration(ApiModel, frozen=True):
    """Per data source. Mirrors Bedrock's `parsingConfiguration`."""

    parsing_strategy: ParsingStrategy = ParsingStrategy.NATIVE


class ElementKind(StrEnum):
    HEADING = "heading"
    PARAGRAPH = "paragraph"
    LIST_ITEM = "list_item"
    TABLE = "table"
    CODE = "code"
    IMAGE = "image"


@dataclass(frozen=True, slots=True)
class Element:
    kind: ElementKind
    text: str
    heading_level: int | None = None
    """1-6 for `HEADING` elements, `None` otherwise."""
    page: int | None = None
    """1-based page number, when the format has pages."""
    heading_path: tuple[str, ...] = ()
    """Titles of the enclosing headings, outermost first."""


@dataclass(frozen=True, slots=True)
class ParsedDocument:
    """A parsed document: an ordered list of structural elements."""

    elements: tuple[Element, ...] = field(default=())


@dataclass(frozen=True, slots=True)
class ParseInput:
    """What a parser receives."""

    uri: str
    content_type: str | None
    data: bytes


class Parser(Protocol):
    @property
    def name(self) -> str:
        """Short stable name, part of the config hash (`"native-pdf"`)."""
        ...

    @property
    def version(self) -> int:
        """Bumped whenever output for the same input changes, so documents
        are re-indexed after a parser upgrade."""
        ...

    @property
    def extensions(self) -> frozenset[str]:
        """File extensions handled, lowercase, without the dot."""
        ...

    @property
    def mime_types(self) -> frozenset[str]:
        """MIME types handled."""
        ...

    def parse(self, document: ParseInput) -> ParsedDocument: ...


class ParserRegistry(Protocol):
    """Picks the parser for a document."""

    def parser_for(self, uri: str) -> Parser | None:
        """The parser for the document's file extension, or `None` when the
        format is not supported."""
        ...
