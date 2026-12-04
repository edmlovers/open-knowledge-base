from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Protocol


class InputType(StrEnum):
    """Whether the text being embedded is a search query or a document.

    Asymmetric models (Cohere, Voyage, nomic, e5, bge, ...) embed the two
    differently; symmetric ones ignore it.
    """

    QUERY = "query"
    DOCUMENT = "document"


@dataclass(frozen=True, slots=True)
class EmbedRequest:
    model: str
    """Provider-side model name (e.g. `text-embedding-3-small`)."""
    input_type: InputType
    texts: Sequence[str]
    dimensions: int
    """Expected vector length; providers that support it request this size."""


class EmbeddingProvider(Protocol):
    """A connection to an embedding API. One instance per `[providers.*]` entry."""

    @property
    def max_batch_size(self) -> int:
        """Largest number of texts accepted in one call."""
        ...

    async def embed(self, request: EmbedRequest) -> list[list[float]]:
        """Returns one vector per input text, in order."""
        ...
