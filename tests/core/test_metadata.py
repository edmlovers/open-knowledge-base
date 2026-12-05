import pytest

from okb.core.errors import ParseError
from okb.core.metadata import document_version, metadata_uri, parse_metadata_file


def test_reads_bedrock_metadata_attributes() -> None:
    data = b'{"metadataAttributes": {"team": "search", "year": 2024, "ok": true, "tags": ["a"]}}'
    assert parse_metadata_file(data) == {"team": "search", "year": 2024, "ok": True, "tags": ["a"]}
    assert parse_metadata_file(b"{}") == {}


@pytest.mark.parametrize(
    ("data", "message"),
    [
        (b"not json", "not JSON"),
        (b"\xff", "not JSON"),
        (b"[]", "valid dictionary"),
        (b'{"metadata": {}}', "metadata: Extra inputs are not permitted"),
        (b'{"metadataAttributes": {"k": {"a": 1}}}', "metadataAttributes.k: must be a string"),
        (b'{"metadataAttributes": {"k": [1]}}', "metadataAttributes.k: must be a string"),
        (b'{"metadataAttributes": {"k": null}}', "metadataAttributes.k: must be a string"),
        (
            b'{"metadataAttributes": {"x-amz-bedrock-kb-chunk-id": "a"}}',
            "x-amz-bedrock-kb-chunk-id; keys starting with x-amz-bedrock-kb- are reserved",
        ),
        (b" " * (10 * 1024 + 1), "the limit is 10 KiB"),
    ],
)
def test_an_invalid_metadata_file_is_a_parse_error(data: bytes, message: str) -> None:
    with pytest.raises(ParseError, match=message):
        parse_metadata_file(data)


def test_the_metadata_file_counts_in_the_version() -> None:
    assert document_version("abc", None) == "abc"
    assert document_version("abc", "def") == "abc+def"
    assert metadata_uri("s3://b/a.txt") == "s3://b/a.txt.metadata.json"


@pytest.mark.parametrize("value", [b"NaN", b"Infinity", b"-Infinity"])
def test_numbers_are_finite(value: bytes) -> None:
    with pytest.raises(ParseError, match=r"metadataAttributes\.k: must be"):
        parse_metadata_file(b'{"metadataAttributes": {"k": ' + value + b"}}")
