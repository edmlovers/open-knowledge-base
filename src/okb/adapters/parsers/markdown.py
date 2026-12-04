"""Markdown (CommonMark plus tables), through markdown-it-py.

Headings become `HEADING` elements and give every element after them its
heading path. Inline markup is dropped; link and image texts are kept.
"""

from markdown_it import MarkdownIt
from markdown_it.token import Token

from okb.adapters.parsers.text import decode
from okb.core.parse import Element, ElementKind, ParsedDocument, ParseInput


class MarkdownParser:
    name = "native-markdown"
    version = 1
    extensions = frozenset({"md", "markdown"})
    mime_types = frozenset({"text/markdown"})

    def __init__(self) -> None:
        self._md = MarkdownIt("commonmark").enable("table")

    def parse(self, document: ParseInput) -> ParsedDocument:
        return ParsedDocument(tuple(_Walker().walk(self._md.parse(decode(document)))))


class _Walker:
    def __init__(self) -> None:
        self.headings: list[tuple[int, str]] = []
        """The enclosing headings: (level, title), outermost first."""
        self.in_list_item = 0
        self.table_rows: list[str] | None = None
        self.row: list[str] = []

    def path(self) -> tuple[str, ...]:
        return tuple(title for _, title in self.headings)

    def walk(self, tokens: list[Token]) -> list[Element]:
        elements: list[Element] = []
        for i, token in enumerate(tokens):
            element = self._visit(token, tokens, i)
            if element is not None and element.text:
                elements.append(element)
        return elements

    def _visit(self, token: Token, tokens: list[Token], i: int) -> Element | None:
        if token.type.startswith(("table", "tr_", "th_", "td_")):
            return self._table(token, tokens, i)
        match token.type:
            case "list_item_open":
                self.in_list_item += 1
            case "list_item_close":
                self.in_list_item -= 1
            case "heading_open":
                return self._heading(int(token.tag[1]), _inline_text(tokens[i + 1]))
            case "paragraph_open" if self.table_rows is None:
                kind = ElementKind.LIST_ITEM if self.in_list_item else ElementKind.PARAGRAPH
                return Element(kind, _inline_text(tokens[i + 1]), heading_path=self.path())
            case "fence" | "code_block":
                text = token.content.rstrip("\n")
                return Element(ElementKind.CODE, text, heading_path=self.path())
            case "html_block":
                text = token.content.strip()
                return Element(ElementKind.PARAGRAPH, text, heading_path=self.path())
        return None

    def _heading(self, level: int, title: str) -> Element:
        while self.headings and self.headings[-1][0] >= level:
            self.headings.pop()
        element = Element(ElementKind.HEADING, title, heading_level=level, heading_path=self.path())
        self.headings.append((level, title))
        return element

    def _table(self, token: Token, tokens: list[Token], i: int) -> Element | None:
        """A table is one element: a line per row, cells separated by ` | `."""
        match token.type:
            case "table_open":
                self.table_rows = []
            case "tr_open":
                self.row = []
            case "th_open" | "td_open":
                self.row.append(_inline_text(tokens[i + 1]))
            case "tr_close" if self.table_rows is not None:
                self.table_rows.append(" | ".join(self.row))
            case "table_close":
                rows, self.table_rows = self.table_rows or [], None
                return Element(ElementKind.TABLE, "\n".join(rows), heading_path=self.path())
        return None


def _inline_text(token: Token) -> str:
    """The text of an `inline` token, without its markup."""
    parts: list[str] = []
    for child in token.children or []:
        match child.type:
            case "text" | "code_inline":
                parts.append(child.content)
            case "softbreak" | "hardbreak":
                parts.append("\n")
            case "image":
                parts.append(_inline_text(child))
    return "".join(parts).strip()
