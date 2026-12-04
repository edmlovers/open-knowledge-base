"""Maps errors to HTTP responses, in one place for every route.

Every error body is `{"message": "..."}` (`ErrorBody` in the OpenAPI document).
"""

import logging
from http import HTTPStatus
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from okb.core import errors

log = logging.getLogger(__name__)

_STATUS: dict[type[errors.OkbError], HTTPStatus] = {
    errors.InvalidInputError: HTTPStatus.BAD_REQUEST,
    errors.NotFoundError: HTTPStatus.NOT_FOUND,
    errors.ConflictError: HTTPStatus.CONFLICT,
    errors.UnsupportedError: HTTPStatus.UNPROCESSABLE_ENTITY,
    errors.ProviderError: HTTPStatus.BAD_GATEWAY,
    errors.StorageError: HTTPStatus.SERVICE_UNAVAILABLE,
}


def status_for(error: errors.OkbError) -> HTTPStatus:
    """The HTTP status of a domain error; 500 for anything unexpected."""
    return next(
        (status for cls, status in _STATUS.items() if isinstance(error, cls)),
        HTTPStatus.INTERNAL_SERVER_ERROR,
    )


async def _handle(_request: Request, exc: Exception) -> JSONResponse:
    if not isinstance(exc, errors.OkbError):  # only registered for OkbError
        raise exc
    status = status_for(exc)
    if status >= HTTPStatus.INTERNAL_SERVER_ERROR:  # 5xx: our fault or a backend's
        log.error("request failed: %s", exc, exc_info=exc)
        # Internal details never leave the server, except a provider's own
        # message, which says what the admin must fix.
        message = exc.message if isinstance(exc, errors.ProviderError) else status.phrase
    else:
        message = exc.message
    return JSONResponse({"message": message}, status_code=status)


async def _handle_validation(_request: Request, exc: Exception) -> JSONResponse:
    """A body or parameter that does not fit the schema is a 400, like any other
    invalid input, with one line per problem."""
    if not isinstance(exc, RequestValidationError):  # only registered for it
        raise exc
    return JSONResponse(
        {"message": describe_validation_errors(exc.errors())},
        status_code=HTTPStatus.BAD_REQUEST,
    )


def describe_validation_errors(problems: Any) -> str:
    lines = []
    for problem in problems:
        # Drop the leading `body` / `path` / `query`, which says nothing useful.
        location = ".".join(str(part) for part in problem.get("loc", ())[1:])
        message = problem.get("msg", "invalid")
        lines.append(f"{location}: {message}" if location else message)
    return "; ".join(lines) or "invalid request"


def install(app: FastAPI) -> None:
    app.add_exception_handler(errors.OkbError, _handle)
    app.add_exception_handler(RequestValidationError, _handle_validation)
    _drop_default_validation_responses(app)


def _drop_default_validation_responses(app: FastAPI) -> None:
    """FastAPI documents a 422 `HTTPValidationError` on every route with a body or
    parameters; okb answers those with a 400 `ErrorBody` instead."""
    generate = app.openapi

    def openapi() -> dict[str, Any]:
        if app.openapi_schema is not None:
            return app.openapi_schema
        document = generate()
        for path in document.get("paths", {}).values():
            for operation in path.values():
                responses = operation.get("responses", {})
                if "HTTPValidationError" in str(responses.get("422", "")):
                    del responses["422"]
        schemas = document.get("components", {}).get("schemas", {})
        schemas.pop("HTTPValidationError", None)
        schemas.pop("ValidationError", None)
        app.openapi_schema = document
        return document

    app.openapi = openapi  # type: ignore[method-assign]
