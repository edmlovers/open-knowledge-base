import pytest
from pydantic import ValidationError

from okb.core.filter import FilterOp, filter_ops, leaf, retrieval_filter_adapter


def test_parses_bedrock_filter_json() -> None:
    value = {
        "andAll": [
            {"equals": {"key": "team", "value": "search"}},
            {
                "orAll": [
                    {"greaterThan": {"key": "year", "value": 2023}},
                    {"in": {"key": "tag", "value": ["a", "b"]}},
                ]
            },
        ]
    }
    parsed = retrieval_filter_adapter.validate_python(value)

    assert list(filter_ops(parsed)) == [FilterOp.EQUALS, FilterOp.GREATER_THAN, FilterOp.IN]
    assert retrieval_filter_adapter.dump_python(parsed, mode="json") == value


def test_rejects_python_field_names() -> None:
    with pytest.raises(ValidationError):
        retrieval_filter_adapter.validate_python({"in_": {"key": "k", "value": [1]}})


@pytest.mark.parametrize(
    ("value", "message"),
    [
        ({"greaterThan": {"key": "year", "value": "2023"}}, "greaterThan.value: must be a number"),
        ({"lessThan": {"key": "year", "value": True}}, "lessThan.value: must be a number"),
        ({"lessThan": {"key": "year", "value": float("nan")}}, "lessThan.value: must be a number"),
        ({"equals": {"key": "k", "value": float("inf")}}, "must be a string, number or boolean"),
        ({"in": {"key": "k", "value": [1, float("-inf")]}}, "in.value: must be a non-empty list"),
        ({"equals": {"key": "k", "value": [1]}}, "must be a string, number or boolean"),
        ({"equals": {"key": "k", "value": None}}, "must be a string, number or boolean"),
        ({"in": {"key": "k", "value": "a"}}, "in.value: must be a non-empty list"),
        ({"notIn": {"key": "k", "value": []}}, "notIn.value: must be a non-empty list"),
        ({"startsWith": {"key": "k", "value": 1}}, "startsWith.value: Input should be a valid str"),
        ({"stringContains": {"key": "k", "value": ["a"]}}, "stringContains.value"),
        ({"listContains": {"key": "k", "value": ["a"]}}, "must be a string, number or boolean"),
        ({"equals": {"key": "", "value": 1}}, "equals.key"),
        ({"equals": {"key": "k" * 101, "value": 1}}, "equals.key"),
        ({"equals": {"key": "k"}}, "equals.value: Field required"),
        ({"between": {"key": "k", "value": 1}}, "exactly one of the keys equals, notEquals"),
        ({}, "exactly one of the keys"),
        (
            {"equals": {"key": "k", "value": 1}, "notEquals": {"key": "k", "value": 2}},
            "exactly one of the keys",
        ),
        ({"andAll": [{"equals": {"key": "k", "value": 1}}]}, "andAll: List should have at least 2"),
        ({"orAll": [{"equals": {"key": "k", "value": i}} for i in range(6)]}, "at most 5"),
        ({"andAll": [{"equals": {"key": "k", "value": 1}}, {"or": []}]}, "andAll.1"),
    ],
)
def test_rejects_values_of_the_wrong_type(value: object, message: str) -> None:
    with pytest.raises(ValidationError) as caught:
        retrieval_filter_adapter.validate_python(value)
    described = "; ".join(
        f"{'.'.join(str(p) for p in e['loc'])}: {e['msg']}" for e in caught.value.errors()
    )
    assert message in described


def test_numbers_and_booleans_stay_apart() -> None:
    parsed = retrieval_filter_adapter.validate_python(
        {"in": {"key": "k", "value": [True, 1, 1.5, "1"]}}
    )
    assert retrieval_filter_adapter.dump_python(parsed, mode="json") == {
        "in": {"key": "k", "value": [True, 1, 1.5, "1"]}
    }
    [op, attribute] = leaf(parsed)  # type: ignore[arg-type]
    assert (op, attribute.key) == (FilterOp.IN, "k")
