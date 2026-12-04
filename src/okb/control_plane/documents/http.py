"""HTTP routes of documents, under a data source.

Shaped after Bedrock's `ListKnowledgeBaseDocuments`: `maxResults` and an
opaque `nextToken`.
"""

import base64
import binascii
import uuid
from datetime import datetime
from http import HTTPStatus
from typing import Annotated

from fastapi import APIRouter, Depends, Query, Request
from pydantic import Field

from okb.control_plane.documents.service import DocumentService
from okb.control_plane.http import DataSourceIdParam, KnowledgeBaseIdParam, error_responses
from okb.core import model
from okb.core.errors import InvalidInputError
from okb.core.model import DocumentStatus
from okb.core.schema import ApiOutput

TAG = "documents"

router = APIRouter(tags=[TAG])


class Document(ApiOutput):
    knowledge_base_id: uuid.UUID
    data_source_id: uuid.UUID
    document_id: uuid.UUID
    uri: str = Field(description="Where the document is, as `s3://bucket/key`.")
    status: DocumentStatus
    status_reason: str | None = Field(description="Why the document failed.")
    updated_at: datetime

    @classmethod
    def of(cls, doc: model.Document) -> Document:
        return cls(
            knowledge_base_id=doc.knowledge_base_id,
            data_source_id=doc.data_source_id,
            document_id=doc.id,
            uri=doc.uri,
            status=doc.status,
            status_reason=doc.status_reason,
            updated_at=doc.updated_at,
        )


class DocumentList(ApiOutput):
    items: list[Document] = Field(description="By URI.")
    next_token: str | None = Field(description="Pass it back to get the next page.")


def _service(request: Request) -> DocumentService:
    service: DocumentService = request.app.state.documents
    return service


Service = Annotated[DocumentService, Depends(_service)]


def _encode(uri: str) -> str:
    return base64.urlsafe_b64encode(uri.encode()).decode()


def _decode(token: str) -> str:
    try:
        return base64.b64decode(token.encode(), altchars=b"-_", validate=True).decode()
    except binascii.Error, UnicodeError, ValueError:
        raise InvalidInputError("nextToken is not one this server returned") from None


@router.get(
    "/knowledge-bases/{knowledgeBaseId}/data-sources/{dataSourceId}/documents",
    operation_id="listDocuments",
    summary="Lists the documents syncs found in a data source, with their status.",
    response_description="One page of documents",
    responses=error_responses(
        (HTTPStatus.BAD_REQUEST, "Invalid paging parameters"),
        (HTTPStatus.NOT_FOUND, "No such knowledge base or data source"),
    ),
)
async def list_documents(
    kb_id: KnowledgeBaseIdParam,
    ds_id: DataSourceIdParam,
    service: Service,
    max_results: Annotated[int, Query(alias="maxResults", ge=1, le=1000)] = 100,
    next_token: Annotated[str | None, Query(alias="nextToken")] = None,
) -> DocumentList:
    after = _decode(next_token) if next_token else None
    page = await service.list(kb_id, ds_id, limit=max_results, after_uri=after)
    return DocumentList(
        items=[Document.of(d) for d in page.items],
        next_token=_encode(page.next_uri) if page.next_uri is not None else None,
    )
