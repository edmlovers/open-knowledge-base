import pytest
from pydantic import TypeAdapter, ValidationError

from okb.core.model import KnowledgeBaseDescription, KnowledgeBaseName

names: TypeAdapter[str] = TypeAdapter(KnowledgeBaseName)
descriptions: TypeAdapter[str | None] = TypeAdapter(KnowledgeBaseDescription)


@pytest.mark.parametrize("name", ["a", "kb1", "knowledge-base-x1y2z", "a_b-c", "a-", "x" * 100])
def test_accepts_bedrock_style_names(name: str) -> None:
    assert names.validate_python(name) == name


@pytest.mark.parametrize("name", ["", "-a", "a--b", "a_-b", "a b", "é", "x" * 101])
def test_rejects_other_names(name: str) -> None:
    with pytest.raises(ValidationError):
        names.validate_python(name)


def test_limits_description_length() -> None:
    assert descriptions.validate_python("é" * 200) == "é" * 200
    with pytest.raises(ValidationError):
        descriptions.validate_python("x" * 201)


@pytest.mark.parametrize("blank", ["", "  ", None])
def test_a_blank_description_is_none(blank: str | None) -> None:
    assert descriptions.validate_python(blank) is None
