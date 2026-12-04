"""HTTP pieces shared by the control-plane features."""

from http import HTTPStatus
from typing import Any

from pydantic import Field

from okb.core.schema import ApiOutput


class ErrorBody(ApiOutput):
    """The body of every error response."""

    message: str = Field(description="What went wrong, for a person to read.")


def error_responses(*statuses: tuple[HTTPStatus, str]) -> dict[int | str, dict[str, Any]]:
    """OpenAPI `responses` for the given error statuses and their descriptions."""
    return {int(s): {"model": ErrorBody, "description": d} for s, d in statuses}
