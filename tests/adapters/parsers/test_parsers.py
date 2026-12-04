import pytest

from okb.adapters.parsers import MarkdownParser, NativeParsers, TextParser
from okb.core.errors import ParseError
from okb.core.parse import Element, ElementKind, ParseInput

H, P, LI, T, C = (
    ElementKind.HEADING,
    ElementKind.PARAGRAPH,
    ElementKind.LIST_ITEM,
    ElementKind.TABLE,
    ElementKind.CODE,
)


def doc(text: str | bytes, uri: str = "s3://b/doc") -> ParseInput:
    data = text.encode() if isinstance(text, str) else text
    return ParseInput(uri=uri, content_type=None, data=data)


def test_text_splits_paragraphs_on_blank_lines() -> None:
    parsed = TextParser().parse(doc("﻿First line\r\nstill first\r\n\r\n  \n\nSecond\n\n\n"))
    assert parsed.elements == (
        Element(P, "First line\nstill first"),
        Element(P, "Second"),
    )


def test_text_must_be_utf8() -> None:
    with pytest.raises(ParseError, match="not UTF-8 text"):
        TextParser().parse(doc(b"caf\xe9"))


def test_markdown_headings_give_heading_paths() -> None:
    md = """# Guide

Intro with **bold**, `code` and a [link](http://x).

## Install

- step *one*
- step two

```sh
pip install okb
```

### Linux

| OS | Ok |
|----|----|
| Debian | yes |

## Use

![diagram](d.png) explained.

<div>raw</div>
"""
    assert MarkdownParser().parse(doc(md)).elements == (
        Element(H, "Guide", heading_level=1),
        Element(P, "Intro with bold, code and a link.", heading_path=("Guide",)),
        Element(H, "Install", heading_level=2, heading_path=("Guide",)),
        Element(LI, "step one", heading_path=("Guide", "Install")),
        Element(LI, "step two", heading_path=("Guide", "Install")),
        Element(C, "pip install okb", heading_path=("Guide", "Install")),
        Element(H, "Linux", heading_level=3, heading_path=("Guide", "Install")),
        Element(T, "OS | Ok\nDebian | yes", heading_path=("Guide", "Install", "Linux")),
        Element(H, "Use", heading_level=2, heading_path=("Guide",)),
        Element(P, "diagram explained.", heading_path=("Guide", "Use")),
        Element(P, "<div>raw</div>", heading_path=("Guide", "Use")),
    )


def test_markdown_soft_breaks_keep_lines() -> None:
    assert MarkdownParser().parse(doc("one\ntwo")).elements == (Element(P, "one\ntwo"),)


@pytest.mark.parametrize(
    ("uri", "parser"),
    [
        ("s3://b/a.txt", "native-text"),
        ("s3://b/dir.v2/A.MD", "native-markdown"),
        ("s3://b/x.markdown", "native-markdown"),
        ("s3://b/x.pdf", None),
        ("s3://b/dir.v2/README", None),
    ],
)
def test_the_registry_picks_by_extension(uri: str, parser: str | None) -> None:
    found = NativeParsers().parser_for(uri)
    assert (found.name if found else None) == parser
