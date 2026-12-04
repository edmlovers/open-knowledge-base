"""The ingestion steps that need no service."""

from collections.abc import Sequence
from datetime import timedelta

import pytest

from okb.core.chunk import TextChunk
from okb.core.embedding import InputType
from okb.core.errors import ParseError, ProviderError
from okb.core.source import check_size
from okb.ingest import pipeline


class RateLimited:
    """An embedder that always asks to wait `retry_after`."""

    def __init__(self, retry_after: timedelta | None) -> None:
        self.retry_after = retry_after

    async def embed(self, input_type: InputType, texts: Sequence[str]) -> list[list[float]]:  # noqa: ARG002 (the fake ignores them)
        raise ProviderError("slow down", retryable=True, retry_after=self.retry_after)


@pytest.mark.parametrize(
    ("asked", "waited"),
    [(timedelta(seconds=20), 20.0), (timedelta(hours=1), 60.0), (None, None)],
)
async def test_a_rate_limit_waits_what_the_provider_asked(
    monkeypatch: pytest.MonkeyPatch, asked: timedelta | None, waited: float | None
) -> None:
    slept: list[float] = []

    async def sleep(seconds: float) -> None:
        slept.append(seconds)

    monkeypatch.setattr("okb.ingest.pipeline.asyncio.sleep", sleep)
    with pytest.raises(ProviderError, match="slow down"):
        await pipeline.embed(RateLimited(asked), [TextChunk(index=0, text="a")], 8)
    assert slept == ([] if waited is None else [waited])


def test_sizes_above_the_limit_are_refused() -> None:
    check_size(2**20, 2**20)
    with pytest.raises(ParseError, match=r"the document is 2.0 MiB; the limit is 1 MiB"):
        check_size(2 * 2**20, 2**20)
