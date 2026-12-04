from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True, slots=True)
class RerankRequest:
    model: str
    query: str
    documents: Sequence[str]
    top_n: int


@dataclass(frozen=True, slots=True)
class RerankResult:
    index: int
    """Index into `RerankRequest.documents`."""
    relevance_score: float


class RerankProvider(Protocol):
    """A connection to a rerank API (Cohere-style `/rerank`)."""

    async def rerank(self, request: RerankRequest) -> list[RerankResult]:
        """Returns at most `top_n` results, best first."""
        ...
