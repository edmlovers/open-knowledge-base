"""Native `Parser` implementations and the parser registry.

v1 formats: txt and md; html, csv, docx and pdf are planned.
"""

from okb.adapters.parsers.markdown import MarkdownParser
from okb.adapters.parsers.text import TextParser
from okb.core.parse import Parser

__all__ = ["MarkdownParser", "NativeParsers", "TextParser"]


class NativeParsers:
    """`ParserRegistry` of the built-in parsers, by file extension."""

    def __init__(self, parsers: list[Parser] | None = None) -> None:
        if parsers is None:
            parsers = [TextParser(), MarkdownParser()]
        self._by_extension: dict[str, Parser] = {}
        for parser in parsers:
            for extension in parser.extensions:
                self._by_extension[extension] = parser

    def parser_for(self, uri: str) -> Parser | None:
        name = uri.rsplit("/", 1)[-1]
        if "." not in name:
            return None
        return self._by_extension.get(name.rsplit(".", 1)[-1].lower())
