"""Plain text: paragraphs separated by blank lines."""

import re

from okb.core.errors import ParseError
from okb.core.parse import Element, ElementKind, ParsedDocument, ParseInput

_BLANK_LINES = re.compile(r"\n[ \t]*\n")


def decode(document: ParseInput) -> str:
    """UTF-8 (a byte order mark is dropped), with `\\n` line ends."""
    try:
        text = document.data.decode("utf-8-sig")
    except UnicodeDecodeError as e:
        raise ParseError(f"not UTF-8 text (byte {e.start})") from None
    return text.replace("\r\n", "\n").replace("\r", "\n")


class TextParser:
    name = "native-text"
    version = 1
    extensions = frozenset({"txt", "text"})
    mime_types = frozenset({"text/plain"})

    def parse(self, document: ParseInput) -> ParsedDocument:
        paragraphs = (p.strip() for p in _BLANK_LINES.split(decode(document)))
        return ParsedDocument(tuple(Element(ElementKind.PARAGRAPH, p) for p in paragraphs if p))
