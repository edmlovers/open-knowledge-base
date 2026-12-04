"""HTTP routes of ingestion jobs, under a data source.

Shaped after Bedrock's `StartIngestionJob`, `GetIngestionJob`,
`ListIngestionJobs` and `StopIngestionJob`.
"""

import uuid
from datetime import datetime
from http import HTTPStatus
from typing import Annotated

from fastapi import APIRouter, Depends, Request
from pydantic import Field

from okb.control_plane.http import (
    DataSourceIdParam,
    IngestionJobIdParam,
    KnowledgeBaseIdParam,
    error_responses,
)
from okb.control_plane.ingestion_jobs.service import IngestionJobService
from okb.core import model
from okb.core.model import IngestionJobStatistics, IngestionJobStatus
from okb.core.schema import ApiOutput

TAG = "ingestion-jobs"

router = APIRouter(tags=[TAG])


class IngestionJob(ApiOutput):
    knowledge_base_id: uuid.UUID
    data_source_id: uuid.UUID
    ingestion_job_id: uuid.UUID
    status: IngestionJobStatus
    statistics: IngestionJobStatistics
    failure_reasons: list[str] = Field(
        description="Why the whole job failed. Why a document failed is on the document."
    )
    started_at: datetime
    updated_at: datetime

    @classmethod
    def of(cls, job: model.IngestionJob) -> IngestionJob:
        return cls(
            knowledge_base_id=job.knowledge_base_id,
            data_source_id=job.data_source_id,
            ingestion_job_id=job.id,
            status=job.status,
            statistics=job.statistics,
            failure_reasons=job.failure_reasons,
            started_at=job.started_at,
            updated_at=job.updated_at,
        )


class IngestionJobList(ApiOutput):
    items: list[IngestionJob] = Field(description="Newest first, the latest 100 at most.")


def _service(request: Request) -> IngestionJobService:
    service: IngestionJobService = request.app.state.ingestion_jobs
    return service


Service = Annotated[IngestionJobService, Depends(_service)]

_COLLECTION = "/knowledge-bases/{knowledgeBaseId}/data-sources/{dataSourceId}/ingestion-jobs"
_NOT_FOUND = (HTTPStatus.NOT_FOUND, "No such knowledge base or data source")


@router.post(
    _COLLECTION,
    operation_id="startIngestionJob",
    summary="Starts syncing a data source.",
    description="In the background, indexes the documents under the data source's location "
    "that are new or changed (or were indexed with another parsing or chunking configuration), "
    "and deletes those no longer there. Poll the job for its progress.",
    status_code=HTTPStatus.ACCEPTED,
    response_description="The job, starting",
    responses=error_responses(
        _NOT_FOUND,
        (
            HTTPStatus.CONFLICT,
            (
                "The data source is already being synced or deleted, or the knowledge base "
                "is not active"
            ),
        ),
    ),
)
async def start_ingestion_job(
    kb_id: KnowledgeBaseIdParam, ds_id: DataSourceIdParam, service: Service
) -> IngestionJob:
    return IngestionJob.of(await service.start(kb_id, ds_id))


@router.get(
    _COLLECTION,
    operation_id="listIngestionJobs",
    summary="Lists a data source's ingestion jobs, newest first.",
    response_description="The jobs",
    responses=error_responses(_NOT_FOUND),
)
async def list_ingestion_jobs(
    kb_id: KnowledgeBaseIdParam, ds_id: DataSourceIdParam, service: Service
) -> IngestionJobList:
    return IngestionJobList(items=[IngestionJob.of(j) for j in await service.list(kb_id, ds_id)])


@router.get(
    _COLLECTION + "/{ingestionJobId}",
    operation_id="getIngestionJob",
    summary="Gets one ingestion job.",
    response_description="The job",
    responses=error_responses((HTTPStatus.NOT_FOUND, "No such knowledge base, data source or job")),
)
async def get_ingestion_job(
    kb_id: KnowledgeBaseIdParam,
    ds_id: DataSourceIdParam,
    job_id: IngestionJobIdParam,
    service: Service,
) -> IngestionJob:
    return IngestionJob.of(await service.get(kb_id, ds_id, job_id))


@router.post(
    _COLLECTION + "/{ingestionJobId}/stop",
    operation_id="stopIngestionJob",
    summary="Stops a running ingestion job.",
    description="The job starts no new work and finishes the documents in progress, then "
    "ends as `STOPPED`. Documents removed from the source are deleted only by a job that "
    "completes.",
    response_description="The job, stopping",
    responses=error_responses(
        (HTTPStatus.NOT_FOUND, "No such knowledge base, data source or job"),
        (HTTPStatus.CONFLICT, "The job has ended"),
    ),
)
async def stop_ingestion_job(
    kb_id: KnowledgeBaseIdParam,
    ds_id: DataSourceIdParam,
    job_id: IngestionJobIdParam,
    service: Service,
) -> IngestionJob:
    return IngestionJob.of(await service.stop(kb_id, ds_id, job_id))
