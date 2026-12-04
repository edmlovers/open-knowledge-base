import pytest
from pydantic import TypeAdapter, ValidationError

from okb.core.chunk import (
    ChunkingConfiguration,
    FixedSizeChunkingConfiguration,
    NoChunkingConfiguration,
)

adapter: TypeAdapter[ChunkingConfiguration] = TypeAdapter(ChunkingConfiguration)


def test_chunking_config_matches_bedrock_json() -> None:
    value = {
        "chunkingStrategy": "FIXED_SIZE",
        "fixedSizeChunkingConfiguration": {"maxTokens": 300, "overlapPercentage": 20},
    }
    parsed = adapter.validate_python(value)
    assert parsed == FixedSizeChunkingConfiguration()
    assert adapter.dump_python(parsed, mode="json") == value

    none = adapter.validate_python({"chunkingStrategy": "NONE"})
    assert none == NoChunkingConfiguration()


def test_rejects_python_field_names() -> None:
    with pytest.raises(ValidationError):
        adapter.validate_python({"chunking_strategy": "NONE"})
