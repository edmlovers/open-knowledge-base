import pickle
from datetime import timedelta

import pytest

from okb.core import errors


def test_only_provider_and_storage_errors_can_be_retried() -> None:
    assert errors.ProviderError("x", retryable=True).retryable
    assert not errors.ProviderError("x", retryable=False).retryable
    assert errors.StorageError("x", retryable=True).retryable
    assert not errors.ParseError("x").retryable


def test_retry_after_comes_from_the_provider() -> None:
    delay = timedelta(seconds=3)
    assert errors.ProviderError("x", retryable=True, retry_after=delay).retry_after == delay
    assert errors.NotFoundError("x").retry_after is None


def test_message_has_a_kind_prefix() -> None:
    assert str(errors.NotFoundError("kb 1")) == "not found: kb 1"


@pytest.mark.parametrize(
    "error",
    [
        errors.ProviderError("x", retryable=True, retry_after=timedelta(seconds=2)),
        errors.StorageError("x", retryable=True),
        errors.NotFoundError("x"),
    ],
)
def test_errors_survive_pickling(error: errors.OkbError) -> None:
    """Errors cross process boundaries (worker pools) intact."""
    copy = pickle.loads(pickle.dumps(error))  # noqa: S301 (our own data)
    assert type(copy) is type(error)
    assert (str(copy), copy.retryable, copy.retry_after) == (
        str(error),
        error.retryable,
        error.retry_after,
    )
