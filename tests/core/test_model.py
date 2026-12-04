import pytest

from okb.core.errors import InvalidInputError
from okb.core.model import validate_description, validate_name


@pytest.mark.parametrize("name", ["a", "kb1", "knowledge-base-x1y2z", "a_b-c", "a-", "x" * 100])
def test_accepts_bedrock_style_names(name: str) -> None:
    validate_name(name)


@pytest.mark.parametrize("name", ["", "-a", "a--b", "a_-b", "a b", "é", "x" * 101])
def test_rejects_other_names(name: str) -> None:
    with pytest.raises(InvalidInputError):
        validate_name(name)


def test_limits_description_length() -> None:
    validate_description("é" * 200)
    with pytest.raises(InvalidInputError):
        validate_description("x" * 201)
