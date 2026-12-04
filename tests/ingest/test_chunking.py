import re

from hypothesis import given, settings
from hypothesis import strategies as st

from okb.adapters.tokenizers import Cl100kTokenizer
from okb.core.chunk import FixedSizeChunkingConfiguration, NoChunkingConfiguration, TextChunk
from okb.core.parse import Element, ElementKind, ParsedDocument
from okb.ingest.chunking import FixedSizeChunker, WholeDocumentChunker, chunker_for


class Words:
    """One token per word, so tests can count."""

    name = "words"

    def token_starts(self, text: str) -> list[int]:
        return [m.start() for m in re.finditer(r"\S+", text)]


def document(*texts: str, page: int | None = None) -> ParsedDocument:
    return ParsedDocument(tuple(Element(ElementKind.PARAGRAPH, t, page=page) for t in texts))


def words(n: int, start: int = 0) -> str:
    return " ".join(f"w{i}" for i in range(start, start + n))


def test_windows_overlap() -> None:
    chunks = FixedSizeChunker(4, 50, Words()).chunk(document(words(10)))
    assert [c.text for c in chunks] == [
        "w0 w1 w2 w3",
        "w2 w3 w4 w5",
        "w4 w5 w6 w7",
        "w6 w7 w8 w9",
    ]
    assert [c.index for c in chunks] == [0, 1, 2, 3]


def test_no_overlap_and_a_short_tail() -> None:
    chunks = FixedSizeChunker(4, 0, Words()).chunk(document(words(6)))
    assert [c.text for c in chunks] == ["w0 w1 w2 w3", "w4 w5"]


def test_elements_are_joined_and_keep_their_pages() -> None:
    parsed = ParsedDocument(
        (
            Element(ElementKind.HEADING, "Title", heading_level=1, page=1),
            Element(ElementKind.PARAGRAPH, words(3), page=1),
            Element(ElementKind.PARAGRAPH, words(3, 3), page=2),
            Element(ElementKind.PARAGRAPH, ""),
        )
    )
    chunks = FixedSizeChunker(5, 0, Words()).chunk(parsed)
    assert chunks == [
        TextChunk(0, "Title\n\nw0 w1 w2\n\nw3", page_start=1, page_end=2),
        TextChunk(1, "w4 w5", page_start=2, page_end=2),
    ]


def test_an_empty_document_has_no_chunks() -> None:
    assert FixedSizeChunker(4, 20, Words()).chunk(document()) == []
    assert WholeDocumentChunker().chunk(document("  ")) == []


def test_no_chunking_is_one_chunk() -> None:
    assert WholeDocumentChunker().chunk(document("a", "b", page=3)) == [
        TextChunk(0, "a\n\nb", page_start=3, page_end=3)
    ]


def test_the_configuration_picks_the_chunker() -> None:
    fixed = chunker_for(FixedSizeChunkingConfiguration(), Words())
    assert (fixed.name, fixed.version) == ("fixed-size/words", 1)
    assert isinstance(chunker_for(NoChunkingConfiguration(), Words()), WholeDocumentChunker)


def test_counts_cl100k_tokens() -> None:
    text = "Héllo wörld 日本語 <|endoftext|> " * 50
    chunks = FixedSizeChunker(30, 20, Cl100kTokenizer()).chunk(document(text))
    tokenizer = Cl100kTokenizer()
    assert all(len(tokenizer.token_starts(c.text)) <= 31 for c in chunks)
    assert chunks[0].text.startswith("Héllo wörld 日本語 <|endoftext|>")


paragraphs = st.lists(st.text(min_size=0, max_size=80), max_size=8)


@settings(max_examples=60, deadline=None)
@given(
    texts=paragraphs,
    max_tokens=st.integers(min_value=1, max_value=40),
    overlap=st.integers(min_value=0, max_value=99),
)
def test_the_same_input_always_gives_the_same_chunks(
    texts: list[str], max_tokens: int, overlap: int
) -> None:
    def run() -> list[TextChunk]:
        return FixedSizeChunker(max_tokens, overlap, Cl100kTokenizer()).chunk(document(*texts))

    first = run()
    assert run() == first
    assert [c.index for c in first] == list(range(len(first)))
    assert all(c.text and c.text == c.text.strip() for c in first)


@settings(max_examples=60, deadline=None)
@given(texts=paragraphs, max_tokens=st.integers(min_value=1, max_value=20))
def test_without_overlap_every_word_is_kept_once(texts: list[str], max_tokens: int) -> None:
    parsed = document(*texts)
    chunks = FixedSizeChunker(max_tokens, 0, Words()).chunk(parsed)
    joined = " ".join(c.text for c in chunks).split()
    assert joined == " ".join(texts).split()
