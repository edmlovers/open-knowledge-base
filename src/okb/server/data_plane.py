"""Bedrock Agent Runtime routes: the official AWS SDK works against them with
only the endpoint changed.

Their errors take AWS's REST-JSON form, which the SDK turns into its own
exceptions: the error code in the `x-amzn-ErrorType` header, the text in a
`{"message": ...}` body.
"""

import logging
from collections.abc import Callable, Coroutine
from http import HTTPStatus
from typing import Annotated, Any, override

from fastapi import APIRouter, Depends, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.routing import APIRoute

from okb.control_plane.http import KnowledgeBaseIdParam, error_responses
from okb.core import errors
from okb.query.retrieve import RetrieveRequest, RetrieveResponse, RetrieveService
from okb.server.errors import describe_validation_errors

log = logging.getLogger(__name__)

TAG = "data-plane"

VALIDATION = ("ValidationException", HTTPStatus.BAD_REQUEST)
NOT_FOUND = ("ResourceNotFoundException", HTTPStatus.NOT_FOUND)
CONFLICT = ("ConflictException", HTTPStatus.CONFLICT)
DEPENDENCY_FAILED = ("DependencyFailedException", HTTPStatus.FAILED_DEPENDENCY)
INTERNAL = ("InternalServerException", HTTPStatus.INTERNAL_SERVER_ERROR)
"""Bedrock Agent Runtime's error codes, with their statuses."""

_CODES: dict[type[errors.OkbError], tuple[str, HTTPStatus]] = {
    errors.InvalidInputError: VALIDATION,
    errors.UnsupportedError: VALIDATION,
    errors.NotFoundError: NOT_FOUND,
    errors.ConflictError: CONFLICT,
    errors.ProviderError: DEPENDENCY_FAILED,
}


def aws_error(code: str, status: HTTPStatus, message: str) -> JSONResponse:
    return JSONResponse(
        {"message": message}, status_code=status, headers={"x-amzn-ErrorType": code}
    )


def error_response(exc: errors.OkbError) -> JSONResponse:
    code, status = next((code for cls, code in _CODES.items() if isinstance(exc, cls)), INTERNAL)
    if status >= HTTPStatus.INTERNAL_SERVER_ERROR:
        log.error("request failed: %s", exc, exc_info=exc)
        # Internal details (SQL, environment variable names) stay on the server.
        return aws_error(code, status, status.phrase)
    if isinstance(exc, errors.ProviderError):
        log.warning("request failed: %s", exc)
    return aws_error(code, status, exc.message)


class BedrockRoute(APIRoute):
    """A route answering errors as Bedrock does. Validation errors are raised
    inside the route handler, so they are caught here too."""

    @override
    def get_route_handler(self) -> Callable[[Request], Coroutine[Any, Any, Response]]:
        handle = super().get_route_handler()

        async def handler(request: Request) -> Response:
            try:
                return await handle(request)
            except RequestValidationError as e:
                return aws_error(*VALIDATION, describe_validation_errors(e.errors()))
            except errors.OkbError as e:
                return error_response(e)
            except Exception:
                # Anything else is our fault; the SDK still needs an AWS error.
                log.exception("request failed")
                return aws_error(*INTERNAL, INTERNAL[1].phrase)

        return handler


router = APIRouter(tags=[TAG], route_class=BedrockRoute)


def _retrieve_service(request: Request) -> RetrieveService:
    service: RetrieveService = request.app.state.retrieve
    return service


Retrieve = Annotated[RetrieveService, Depends(_retrieve_service)]


@router.post(
    "/knowledgebases/{knowledgeBaseId}/retrieve",
    operation_id="retrieve",
    summary="Retrieve",
    description="Bedrock Agent Runtime's `Retrieve`: the chunks most relevant to a query. "
    "Errors carry their code in the `x-amzn-ErrorType` header.",
    response_model_exclude_none=True,
    responses=error_responses(
        (HTTPStatus.BAD_REQUEST, "`ValidationException`: the request is not valid"),
        (HTTPStatus.NOT_FOUND, "`ResourceNotFoundException`: no such knowledge base"),
        (HTTPStatus.FAILED_DEPENDENCY, "`DependencyFailedException`: the embedding model failed"),
        (HTTPStatus.INTERNAL_SERVER_ERROR, "`InternalServerException`"),
    ),
)
async def retrieve(
    service: Retrieve, kb_id: KnowledgeBaseIdParam, body: RetrieveRequest
) -> RetrieveResponse:
    return await service.retrieve(kb_id, body)
