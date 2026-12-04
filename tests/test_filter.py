from okb.core.filter import FilterOp, filter_ops, retrieval_filter_adapter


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
