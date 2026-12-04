"""HTTP routes of data sources, under `/v1/knowledge-bases/{knowledgeBaseId}`.

Shaped after Bedrock's `CreateDataSource` / `UpdateDataSource`: the same
`dataSourceConfiguration` and `vectorIngestionConfiguration`, with an S3
connection id and a bucket name in place of a bucket ARN, and no IAM.
"""

import uuid
from datetime import datetime
from http import HTTPStatus
from typing import Annotated

from fastapi import APIRouter, Depends, Request
from pydantic import Field

from okb.control_plane.data_sources.service import DataSourceService, DataSourceSettings
from okb.control_plane.http import DataSourceIdParam, KnowledgeBaseIdParam, error_responses
from okb.core import model
from okb.core.model import (
    DataDeletionPolicy,
    DataSourceConfiguration,
    DataSourceName,
    DataSourceStatus,
    Description,
    VectorIngestionConfiguration,
)
from okb.core.schema import ApiModel, ApiOutput

TAG = "data-sources"

router = APIRouter(tags=[TAG])


# ------------------------------------------------------------------ request --


class DataSourceRequest(ApiModel):
    """Every setting of a data source. An update replaces all of them but
    `vectorIngestionConfiguration`, which is fixed at creation."""

    name: DataSourceName
    description: Description = None
    data_source_configuration: DataSourceConfiguration
    vector_ingestion_configuration: VectorIngestionConfiguration | None = Field(
        default=None,
        description="How documents are parsed and chunked; the defaults if left out. "
        "Fixed when the data source is created: an update may repeat it or leave it out. "
        "To change it, create a new data source and delete this one.",
    )
    data_deletion_policy: DataDeletionPolicy = Field(
        default=DataDeletionPolicy.DELETE,
        description="Whether deleting the data source also deletes its chunks from the "
        "vector store.",
    )

    def to_settings(self) -> DataSourceSettings:
        return DataSourceSettings(
            name=self.name,
            description=self.description,
            configuration=self.data_source_configuration,
            vector_ingestion=self.vector_ingestion_configuration,
            data_deletion_policy=self.data_deletion_policy,
        )


# ----------------------------------------------------------------- response --


class DataSource(ApiOutput):
    knowledge_base_id: uuid.UUID
    data_source_id: uuid.UUID
    name: str
    description: str | None
    status: DataSourceStatus
    data_source_configuration: DataSourceConfiguration
    vector_ingestion_configuration: VectorIngestionConfiguration
    data_deletion_policy: DataDeletionPolicy
    created_at: datetime
    updated_at: datetime

    @classmethod
    def of(cls, ds: model.DataSource) -> DataSource:
        return cls(
            knowledge_base_id=ds.knowledge_base_id,
            data_source_id=ds.id,
            name=ds.name,
            description=ds.description,
            status=ds.status,
            data_source_configuration=ds.configuration,
            vector_ingestion_configuration=ds.vector_ingestion,
            data_deletion_policy=ds.data_deletion_policy,
            created_at=ds.created_at,
            updated_at=ds.updated_at,
        )


class DataSourceList(ApiOutput):
    items: list[DataSource] = Field(description="Oldest first.")


# ----------------------------------------------------------------- handlers --


def _service(request: Request) -> DataSourceService:
    service: DataSourceService = request.app.state.data_sources
    return service


Service = Annotated[DataSourceService, Depends(_service)]


_COLLECTION = "/knowledge-bases/{knowledgeBaseId}/data-sources"
_ONE = _COLLECTION + "/{dataSourceId}"

_INVALID = (
    HTTPStatus.BAD_REQUEST,
    "Invalid request, or the bucket cannot be listed",
)


@router.post(
    _COLLECTION,
    operation_id="createDataSource",
    summary="Adds a data source to a knowledge base.",
    description="Checks that the bucket can be listed (under each prefix) through the chosen "
    "S3 connection. Nothing is synced until a sync is started.",
    status_code=HTTPStatus.CREATED,
    response_description="The data source",
    responses=error_responses(
        _INVALID,
        (HTTPStatus.NOT_FOUND, "No such knowledge base"),
        (
            HTTPStatus.CONFLICT,
            (
                "The knowledge base already has a data source of that name or covering an "
                "overlapping location, or is not active"
            ),
        ),
    ),
)
async def create_data_source(
    kb_id: KnowledgeBaseIdParam, body: DataSourceRequest, service: Service
) -> DataSource:
    return DataSource.of(await service.create(kb_id, body.to_settings()))


@router.get(
    _COLLECTION,
    operation_id="listDataSources",
    summary="Lists a knowledge base's data sources, oldest first.",
    response_description="The data sources",
    responses=error_responses((HTTPStatus.NOT_FOUND, "No such knowledge base")),
)
async def list_data_sources(kb_id: KnowledgeBaseIdParam, service: Service) -> DataSourceList:
    return DataSourceList(items=[DataSource.of(ds) for ds in await service.list(kb_id)])


@router.get(
    _ONE,
    operation_id="getDataSource",
    summary="Gets one data source.",
    response_description="The data source",
    responses=error_responses((HTTPStatus.NOT_FOUND, "No such knowledge base or data source")),
)
async def get_data_source(
    kb_id: KnowledgeBaseIdParam, ds_id: DataSourceIdParam, service: Service
) -> DataSource:
    return DataSource.of(await service.get(kb_id, ds_id))


@router.put(
    _ONE,
    operation_id="updateDataSource",
    summary="Replaces a data source's settings.",
    description="The new settings apply from the next sync. A changed connection, bucket or "
    "prefix is checked as on creation. The parsing and chunking configuration cannot "
    "change: create a new data source with the new one, then delete this one.",
    response_description="The updated data source",
    responses=error_responses(
        (
            HTTPStatus.BAD_REQUEST,
            (
                "Invalid request, a bucket that cannot be listed, or a changed parsing or "
                "chunking configuration"
            ),
        ),
        (HTTPStatus.NOT_FOUND, "No such knowledge base or data source"),
        (
            HTTPStatus.CONFLICT,
            (
                "The knowledge base already has a data source of that name or covering "
                "an overlapping location, or is not active, or the data source is being "
                "deleted"
            ),
        ),
    ),
)
async def update_data_source(
    kb_id: KnowledgeBaseIdParam, ds_id: DataSourceIdParam, body: DataSourceRequest, service: Service
) -> DataSource:
    return DataSource.of(await service.update(kb_id, ds_id, body.to_settings()))


@router.delete(
    _ONE,
    operation_id="deleteDataSource",
    summary="Deletes a data source.",
    description="Marks the data source `DELETING` and deletes it in the background: its "
    "chunks in the vector store (unless its `dataDeletionPolicy` is `RETAIN`), then the data "
    "source with its sync jobs and document list. Poll it: it is gone once deleted, or "
    "`DELETE_UNSUCCESSFUL` if the deletion failed, which a new delete retries. Refused while "
    "a sync runs.",
    status_code=HTTPStatus.ACCEPTED,
    response_description="The data source, `DELETING`",
    responses=error_responses(
        (HTTPStatus.NOT_FOUND, "No such knowledge base or data source"),
        (HTTPStatus.CONFLICT, "The data source is being synced"),
    ),
)
async def delete_data_source(
    kb_id: KnowledgeBaseIdParam, ds_id: DataSourceIdParam, service: Service
) -> DataSource:
    return DataSource.of(await service.delete(kb_id, ds_id))
