"""Reciprocal Rank Fusion, used to merge the vector and keyword result lists of
a hybrid search without normalising their scores.
"""

from collections.abc import Hashable, Iterable, Sequence

DEFAULT_K = 60.0
"""The usual RRF constant."""


def reciprocal_rank_fusion[T: Hashable](
    lists: Iterable[Sequence[T]], k: float = DEFAULT_K
) -> list[tuple[T, float]]:
    """Fuses ranked lists (best first) into one, best first.

    Each item scores `sum(1 / (k + rank))` over the lists it appears in, with
    `rank` starting at 1. Ties keep the order in which items were first seen,
    so the output is deterministic.
    """
    # dicts keep insertion order, so first-seen order is the dict order.
    scores: dict[T, float] = {}
    for ranked in lists:
        for rank, item in enumerate(ranked, start=1):
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + rank)
    # sorted() is stable: equal scores stay in first-seen order.
    return sorted(scores.items(), key=lambda entry: entry[1], reverse=True)
