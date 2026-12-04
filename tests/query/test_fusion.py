from okb.query.fusion import reciprocal_rank_fusion


def test_items_in_both_lists_rank_first() -> None:
    fused = reciprocal_rank_fusion([["a", "b", "c"], ["c", "d", "a"]])
    assert [item for item, _ in fused] == ["a", "c", "b", "d"]


def test_ties_are_deterministic() -> None:
    fused = reciprocal_rank_fusion([["x"], ["y"]])
    assert [item for item, _ in fused] == ["x", "y"]


def test_empty_input() -> None:
    assert reciprocal_rank_fusion([]) == []
