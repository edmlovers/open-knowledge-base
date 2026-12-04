"""Maps domain errors to HTTP responses, in one place for every route."""

import logging
from http import HTTPStatus

from fastapi import FastAPI, Request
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
        # Internal details never leave the server.
        message = status.phrase
    else:
        message = exc.message
    return JSONResponse({"message": message}, status_code=status)


def install(app: FastAPI) -> None:
    app.add_exception_handler(errors.OkbError, _handle)
