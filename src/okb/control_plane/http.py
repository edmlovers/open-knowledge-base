"""HTTP pieces shared by the control-plane features."""

import uuid
from http import HTTPStatus
from typing import Annotated, Any

from fastapi import Depends, Path
from pydantic import Field

from okb.core.errors import NotFoundError
from okb.core.ids import DataSourceId, IngestionJobId, KnowledgeBaseId
from okb.core.schema import ApiOutput


class ErrorBody(ApiOutput):
    """The body of every error response."""

    message: str = Field(description="What went wrong, for a person to read.")


def error_responses(*statuses: tuple[HTTPStatus, str]) -> dict[int | str, dict[str, Any]]:
    """OpenAPI `responses` for the given error statuses and their descriptions."""
    return {int(s): {"model": ErrorBody, "description": d} for s, d in statuses}


def _parse_id(value: str, what: str) -> uuid.UUID:
    try:
        return uuid.UUID(value)
    except ValueError:
        # Something that is not an id names nothing.
        raise NotFoundError(f"{what} {value!r}") from None


def _knowledge_base_id(
    knowledge_base_id: Annotated[
        str, Path(alias="knowledgeBaseId", description="The knowledge base id")
    ],
) -> KnowledgeBaseId:
    return KnowledgeBaseId(_parse_id(knowledge_base_id, "knowledge base"))


def _data_source_id(
    data_source_id: Annotated[str, Path(alias="dataSourceId", description="The data source id")],
) -> DataSourceId:
    return DataSourceId(_parse_id(data_source_id, "data source"))


def _ingestion_job_id(
    ingestion_job_id: Annotated[
        str, Path(alias="ingestionJobId", description="The ingestion job id")
    ],
) -> IngestionJobId:
    return IngestionJobId(_parse_id(ingestion_job_id, "ingestion job"))


KnowledgeBaseIdParam = Annotated[KnowledgeBaseId, Depends(_knowledge_base_id)]
"""The `{knowledgeBaseId}` path parameter; a malformed one is a 404."""

DataSourceIdParam = Annotated[DataSourceId, Depends(_data_source_id)]
"""The `{dataSourceId}` path parameter; a malformed one is a 404."""

IngestionJobIdParam = Annotated[IngestionJobId, Depends(_ingestion_job_id)]
"""The `{ingestionJobId}` path parameter; a malformed one is a 404."""
