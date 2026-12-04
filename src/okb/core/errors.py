"""Errors shared across okb.

The split between retryable and permanent failures matters to ingestion:
a retryable error is retried with backoff, a permanent one marks the
document `FAILED` without retrying.
"""

from collections.abc import Callable
from datetime import timedelta
from functools import partial
from typing import Any, override


class OkbError(Exception):
    """Base class of every okb error."""

    prefix = "error"

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message

    @override
    def __str__(self) -> str:
        return f"{self.prefix}: {self.message}"

    @property
    def retryable(self) -> bool:
        """Whether retrying the same operation may succeed."""
        return False

    @property
    def retry_after(self) -> timedelta | None:
        """The delay a provider asked for (for example from `Retry-After`)."""
        return None


class InvalidInputError(OkbError):
    prefix = "invalid input"


class NotFoundError(OkbError):
    prefix = "not found"


class ConflictError(OkbError):
    prefix = "conflict"


class UnsupportedError(OkbError):
    prefix = "unsupported"


class ConfigError(OkbError):
    prefix = "configuration error"


class ProviderError(OkbError):
    """A remote provider (embedding, rerank) failed."""

    prefix = "provider error"

    def __init__(
        self, message: str, *, retryable: bool, retry_after: timedelta | None = None
    ) -> None:
        super().__init__(message)
        self._retryable = retryable
        self._retry_after = retry_after

    @property
    @override
    def retryable(self) -> bool:
        return self._retryable

    @property
    @override
    def retry_after(self) -> timedelta | None:
        return self._retry_after

    @override
    def __reduce__(self) -> tuple[Callable[..., Any], tuple[str]]:
        # The default rebuilds with positional args only, losing the keywords.
        return (
            partial(type(self), retryable=self._retryable, retry_after=self._retry_after),
            (self.message,),
        )


class StorageError(OkbError):
    """The vector store or the app database failed."""

    prefix = "storage error"

    def __init__(self, message: str, *, retryable: bool) -> None:
        super().__init__(message)
        self._retryable = retryable

    @property
    @override
    def retryable(self) -> bool:
        return self._retryable

    @override
    def __reduce__(self) -> tuple[Callable[..., Any], tuple[str]]:
        return (partial(type(self), retryable=self._retryable), (self.message,))


class ParseError(OkbError):
    """A document could not be parsed. Never retried."""

    prefix = "parse error"


class InternalError(OkbError):
    prefix = "internal error"
