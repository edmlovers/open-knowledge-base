"""Chunking: a `ParsedDocument` to text chunks.

Chunkers must be deterministic: chunk ids are derived from the chunk's
position, so re-running ingestion must produce the same chunks.
"""

from dataclasses import dataclass
from typing import Annotated, Literal, Protocol

from pydantic import Field

from okb.core.parse import ParsedDocument
from okb.core.schema import ApiModel


class FixedSizeChunking(ApiModel, frozen=True):
    max_tokens: int = Field(default=300, ge=1, le=8192, description="Tokens per chunk.")
    overlap_percentage: int = Field(
        default=20, ge=0, le=99, description="Share of each chunk repeated in the next one."
    )


class FixedSizeChunkingConfiguration(ApiModel, frozen=True):
    chunking_strategy: Literal["FIXED_SIZE"] = "FIXED_SIZE"
    fixed_size_chunking_configuration: FixedSizeChunking = Field(default_factory=FixedSizeChunking)


class NoChunkingConfiguration(ApiModel, frozen=True):
    """Each document is one chunk."""

    chunking_strategy: Literal["NONE"] = "NONE"


type ChunkingConfiguration = Annotated[
    FixedSizeChunkingConfiguration | NoChunkingConfiguration,
    Field(discriminator="chunking_strategy"),
]
"""Per data source. Mirrors Bedrock's `chunkingConfiguration`.

Later: HIERARCHICAL, SEMANTIC.
"""


@dataclass(frozen=True, slots=True)
class TextChunk:
    index: int
    """Position in the document, starting at 0. Part of the chunk id."""
    text: str
    page_start: int | None = None
    """First page the chunk spans, when known."""
    page_end: int | None = None
    """Last page the chunk spans, when known."""


class Tokenizer(Protocol):
    """Splits text into tokens, for chunk sizes counted in tokens."""

    @property
    def name(self) -> str:
        """Short stable name (`"cl100k_base"`), part of the config hash."""
        ...

    def token_starts(self, text: str) -> list[int]:
        """Where each token starts in `text`, as character offsets in
        ascending order."""
        ...


class Chunker(Protocol):
    @property
    def name(self) -> str:
        """Short stable name, part of the config hash."""
        ...

    @property
    def version(self) -> int:
        """Bumped whenever output for the same input changes."""
        ...

    def chunk(self, document: ParsedDocument) -> list[TextChunk]: ...
