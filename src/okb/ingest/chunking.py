"""The v1 chunkers: fixed-size token windows, or the whole document.

A document's elements are joined into one text, separated by blank lines, and
cut there. Each chunk keeps the pages its text came from.
"""

from dataclasses import dataclass

from okb.core.chunk import (
    Chunker,
    ChunkingConfiguration,
    FixedSizeChunkingConfiguration,
    NoChunkingConfiguration,
    TextChunk,
    Tokenizer,
)
from okb.core.parse import ParsedDocument

SEPARATOR = "\n\n"


@dataclass(frozen=True, slots=True)
class _Span:
    start: int
    end: int
    page: int | None


def _flatten(document: ParsedDocument) -> tuple[str, list[_Span]]:
    """The document as one text, and where each element is in it."""
    parts: list[str] = []
    spans: list[_Span] = []
    position = 0
    for element in document.elements:
        if not element.text:
            continue
        if parts:
            parts.append(SEPARATOR)
            position += len(SEPARATOR)
        parts.append(element.text)
        spans.append(_Span(position, position + len(element.text), element.page))
        position += len(element.text)
    return "".join(parts), spans


def _chunk(index: int, text: str, start: int, end: int, spans: list[_Span]) -> TextChunk:
    pages = [s.page for s in spans if s.page is not None and s.start < end and s.end > start]
    return TextChunk(
        index=index,
        text=text,
        page_start=min(pages) if pages else None,
        page_end=max(pages) if pages else None,
    )


class FixedSizeChunker:
    """Windows of `max_tokens` tokens; each starts `overlap_percentage` of a
    window before the previous one ends."""

    version = 1

    def __init__(self, max_tokens: int, overlap_percentage: int, tokenizer: Tokenizer) -> None:
        self._max = max_tokens
        self._step = max(1, max_tokens - max_tokens * overlap_percentage // 100)
        self._tokenizer = tokenizer

    @property
    def name(self) -> str:
        return f"fixed-size/{self._tokenizer.name}"

    def chunk(self, document: ParsedDocument) -> list[TextChunk]:
        text, spans = _flatten(document)
        starts = self._tokenizer.token_starts(text)
        chunks: list[TextChunk] = []
        first = 0
        while first < len(starts):
            last = first + self._max  # exclusive
            start = starts[first]
            end = starts[last] if last < len(starts) else len(text)
            piece = text[start:end].strip()
            if piece:
                chunks.append(_chunk(len(chunks), piece, start, end, spans))
            if last >= len(starts):
                break
            first += self._step
        return chunks


class WholeDocumentChunker:
    """One chunk per document."""

    name = "none"
    version = 1

    def chunk(self, document: ParsedDocument) -> list[TextChunk]:
        text, spans = _flatten(document)
        return [_chunk(0, text, 0, len(text), spans)] if text.strip() else []


def chunker_for(configuration: ChunkingConfiguration, tokenizer: Tokenizer) -> Chunker:
    match configuration:
        case FixedSizeChunkingConfiguration(fixed_size_chunking_configuration=fixed):
            return FixedSizeChunker(fixed.max_tokens, fixed.overlap_percentage, tokenizer)
        case NoChunkingConfiguration():
            return WholeDocumentChunker()
