"""Sync jobs as DBOS workflows.

A job is one workflow, whose id is the job id. Each document goes through
durable steps: track it, index it (fetch, parse, chunk, embed, upsert),
commit it as indexed, delete its old version. If the server stops, DBOS
resumes the workflow at its next start from the last completed step; if it
was upgraded in between, the job fails instead (see `reconcile`).

Step outputs are kept small (a listing page, a version), so vectors never go
into DBOS's tables. Retryable failures (`OkbError.retryable`) are retried
with backoff; any other failure of a document marks that document failed
and the job carries on.
"""

import logging
import uuid
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum
from typing import Any

from dbos import DBOS, DBOSConfiguredInstance, SetWorkflowID, WorkflowStatusString, error

from okb.core.chunk import Tokenizer
from okb.core.embedding import EmbeddingProvider
from okb.core.errors import ConfigError, InternalError, OkbError, ParseError
from okb.core.ids import DataSourceId, DocumentId, IngestionJobId, KnowledgeBaseId
from okb.core.model import (
    DataSource,
    Document,
    DocumentStatus,
    IngestionJob,
    IngestionJobStatistics,
    IngestionJobStatus,
    KnowledgeBase,
)
from okb.core.parse import ParserRegistry
from okb.core.repository import (
    DataSourceRepository,
    DocumentRepository,
    IngestionJobRepository,
    KnowledgeBaseRepository,
)
from okb.core.source import DocumentSources, ListPage, SourceObject
from okb.core.vector import IndexRef, VectorStore
from okb.ingest import pipeline
from okb.ingest.chunking import chunker_for
from okb.ingest.pipeline import DocumentRef, DocumentVersion

log = logging.getLogger(__name__)

INSTANCE_NAME = "okb-sync"
"""How DBOS finds the `SyncWorkflows` instance when it resumes a workflow."""

RESUMABLE = frozenset({WorkflowStatusString.PENDING.value, WorkflowStatusString.ENQUEUED.value})
"""DBOS statuses of a workflow that DBOS still runs or resumes."""


@dataclass(frozen=True, slots=True)
class SyncDeps:
    """Everything a sync reaches."""

    knowledge_bases: KnowledgeBaseRepository
    data_sources: DataSourceRepository
    documents: DocumentRepository
    jobs: IngestionJobRepository
    sources: DocumentSources
    parsers: ParserRegistry
    tokenizer: Tokenizer
    embedders: Mapping[str, EmbeddingProvider]
    vector_stores: Mapping[str, VectorStore]
    clock: Callable[[], datetime]


@dataclass(frozen=True, slots=True)
class JobRef:
    knowledge_base_id: KnowledgeBaseId
    data_source_id: DataSourceId
    job_id: IngestionJobId


@dataclass(frozen=True, slots=True)
class Plan:
    """The knowledge base and data source as the job found them when it began.
    Later edits to the data source apply from the next sync."""

    job: JobRef
    knowledge_base: KnowledgeBase
    data_source: DataSource

    @property
    def index(self) -> IndexRef:
        storage = self.knowledge_base.storage
        return IndexRef(
            knowledge_base_id=self.knowledge_base.id,
            index_name=storage.index_name,
            field_mapping=storage.field_mapping,
        )


_BEGINNABLE = frozenset({IngestionJobStatus.STARTING, IngestionJobStatus.IN_PROGRESS})
"""A job in progress already is one whose `begin` step ran but was not recorded."""


class Outcome(StrEnum):
    NEW = "NEW"
    MODIFIED = "MODIFIED"
    FAILED = "FAILED"


def _retryable(error: BaseException) -> bool:
    return isinstance(error, OkbError) and error.retryable


_RETRIES: dict[str, Any] = {
    "retries_allowed": True,
    "max_attempts": 4,
    "interval_seconds": 1.0,
    "backoff_rate": 3.0,
    "should_retry": _retryable,
}
"""For steps that call the network: 1, 3 then 9 seconds between attempts."""


def reason(failure: BaseException) -> str:
    """What to tell the user about a failure. Unexpected errors are logged and
    described only vaguely: their text may hold internals."""
    if isinstance(failure, error.DBOSMaxStepRetriesExceeded) and failure.errors:
        failure = failure.errors[-1]
    if isinstance(failure, OkbError):
        return failure.message
    log.error("ingestion failed unexpectedly", exc_info=failure)
    return "internal error; see the server log"


def count(stats: IngestionJobStatistics, outcome: Outcome) -> IngestionJobStatistics:
    """`stats` after one more scanned document."""
    update = {"number_of_documents_scanned": stats.number_of_documents_scanned + 1}
    match outcome:
        case Outcome.NEW:
            update["number_of_new_documents_indexed"] = stats.number_of_new_documents_indexed + 1
        case Outcome.MODIFIED:
            update["number_of_modified_documents_indexed"] = (
                stats.number_of_modified_documents_indexed + 1
            )
        case Outcome.FAILED:
            update["number_of_documents_failed"] = stats.number_of_documents_failed + 1
    return stats.model_copy(update=update)


@DBOS.dbos_class()
class SyncWorkflows(DBOSConfiguredInstance):
    """The `IngestionRunner`: runs sync jobs as DBOS workflows.

    DBOS is one per process and finds the instance of a resumed workflow by
    name, so there is one instance too, `sync_workflows`. The server binds
    what it reaches before launching DBOS.
    """

    def __init__(self) -> None:
        self._bound: SyncDeps | None = None
        super().__init__(INSTANCE_NAME)

    def bind(self, deps: SyncDeps) -> None:
        self._bound = deps

    @property
    def _deps(self) -> SyncDeps:
        if self._bound is None:
            raise InternalError("sync workflows ran before the server bound their dependencies")
        return self._bound

    async def start(self, job: IngestionJob) -> None:
        with SetWorkflowID(str(job.id)):
            await DBOS.start_workflow_async(
                self.sync, str(job.knowledge_base_id), str(job.data_source_id), str(job.id)
            )

    async def reconcile(self) -> None:
        """Fails the jobs left running that DBOS will not finish, so they do not
        block their data source forever. Run once DBOS is launched: the jobs
        DBOS resumes are left alone.

        A job is left over when the server stopped before queuing it, when its
        workflow ended without saving the job's status (the app database was
        unreachable), or when the server was upgraded mid-job: DBOS resumes
        only the workflows of the code version that started them.
        """
        d = self._deps
        for job in await d.jobs.list_running():
            workflow = await DBOS.get_workflow_status_async(str(job.id))
            if workflow is None:
                why = "the server stopped before the job began"
            elif workflow.status not in RESUMABLE:
                why = "the job ended unexpectedly; see the server log"
            elif workflow.app_version != DBOS.application_version:
                await DBOS.cancel_workflow_async(str(job.id))
                why = "the server was upgraded during the job; start it again"
            else:
                continue
            log.warning("ingestion job %s: %s", job.id, why)
            await d.jobs.update(
                job.model_copy(
                    update={
                        "status": IngestionJobStatus.FAILED,
                        "failure_reasons": [*job.failure_reasons, why],
                        "updated_at": d.clock(),
                    }
                )
            )

    # ------------------------------------------------------------ workflow --

    @DBOS.workflow()
    async def sync(self, kb_id: str, ds_id: str, job_id: str) -> None:
        job = JobRef(
            KnowledgeBaseId(uuid.UUID(kb_id)),
            DataSourceId(uuid.UUID(ds_id)),
            IngestionJobId(uuid.UUID(job_id)),
        )
        stats = IngestionJobStatistics()
        try:
            plan = await self.begin(job)
            if plan is None:  # deleted with its data source, or no longer starting
                return
            cursor: str | None = None
            while True:
                page = await self.list_page(plan, cursor)
                for obj in page.objects:
                    stats = count(stats, await self._document(plan, obj))
                    if not await self.save_progress(job, stats):
                        return  # the job was deleted with its data source
                cursor = page.next_cursor
                if cursor is None:
                    break
            await self.finish(job, IngestionJobStatus.COMPLETE, stats, None)
        except Exception as e:  # noqa: BLE001 (any failure ends the job, saying why)
            # Left running, the job would block every later sync of its data
            # source. If this fails too, `reconcile` ends it at the next start.
            await self.finish(job, IngestionJobStatus.FAILED, stats, reason(e))

    async def _document(self, plan: Plan, obj: SourceObject) -> Outcome:
        """One document, through every step. Not a step itself: its steps are."""
        try:
            doc = await self.track(plan, obj.uri)
        except Exception as e:  # noqa: BLE001 (the job carries on)
            log.warning("cannot track %s: %s", obj.uri, reason(e))
            return Outcome.FAILED
        try:
            version = await self.index(plan, doc.id, obj)
            await self.commit(doc.id, version)
        except Exception as e:  # noqa: BLE001 (the job carries on)
            await self.fail_document(doc.id, reason(e))
            return Outcome.FAILED
        try:
            await self.delete_old_versions(plan, doc.id, version)
        except Exception as e:  # noqa: BLE001 (indexed all the same)
            # Reconciliation removes them later; until then, searches may
            # return the old chunks too.
            log.warning("cannot delete old chunks of %s: %s", obj.uri, reason(e))
        return Outcome.NEW if doc.source_version is None else Outcome.MODIFIED

    # --------------------------------------------------------------- steps --

    @DBOS.step(**_RETRIES)
    async def begin(self, job: JobRef) -> Plan | None:
        """Reads what the job works with and marks it in progress."""
        d = self._deps
        stored = await d.jobs.get(job.knowledge_base_id, job.data_source_id, job.job_id)
        if stored is None or stored.status not in _BEGINNABLE:
            # Gone, or failed by the service when queuing it seemed to fail.
            return None
        kb = await d.knowledge_bases.get(job.knowledge_base_id)
        ds = await d.data_sources.get(job.knowledge_base_id, job.data_source_id)
        if kb is None or ds is None:
            return None
        if kb.embedding.model_id not in d.embedders:
            raise ConfigError(
                f"embedding model {kb.embedding.model_id!r} cannot be used by this server"
            )
        if kb.storage.vector_store_id not in d.vector_stores:
            raise ConfigError(f"vector store {kb.storage.vector_store_id!r} is not configured")
        await d.jobs.update(
            stored.model_copy(
                update={"status": IngestionJobStatus.IN_PROGRESS, "updated_at": d.clock()}
            )
        )
        return Plan(job=job, knowledge_base=kb, data_source=ds)

    @DBOS.step(**_RETRIES)
    async def list_page(self, plan: Plan, cursor: str | None) -> ListPage:
        async with self._deps.sources.open(plan.data_source.configuration) as source:
            return await source.list(cursor)

    @DBOS.step(**_RETRIES)
    async def track(self, plan: Plan, uri: str) -> Document:
        """The document's record, as it was before this job, now in progress."""
        d = self._deps
        doc = await d.documents.track(plan.knowledge_base.id, plan.data_source.id, uri, d.clock())
        await d.documents.set_status(doc.id, DocumentStatus.IN_PROGRESS, None, d.clock())
        return doc

    @DBOS.step(**_RETRIES)
    async def index(self, plan: Plan, doc_id: DocumentId, obj: SourceObject) -> DocumentVersion:
        """Fetch, parse, chunk, embed and upsert: the new version's chunks are in
        the store, next to the old version's."""
        d, kb, ds = self._deps, plan.knowledge_base, plan.data_source
        parser = d.parsers.parser_for(obj.uri)
        if parser is None:
            name = obj.uri.rsplit("/", 1)[-1]
            kind = (
                f".{name.rsplit('.', 1)[-1]} files" if "." in name else "files without an extension"
            )
            raise ParseError(f"unsupported format: {kind} cannot be parsed yet")
        chunker = chunker_for(ds.vector_ingestion.chunking_configuration, d.tokenizer)
        config_hash = pipeline.config_hash(ds.vector_ingestion, parser, chunker)

        async with d.sources.open(ds.configuration) as source:
            fetched = await pipeline.fetch(source, obj)
        version = DocumentVersion(fetched.version, config_hash)
        parsed = await pipeline.parse(parser, fetched)
        chunks = await pipeline.chunk(chunker, parsed)
        vectors = await pipeline.embed(
            d.embedders[kb.embedding.model_id], chunks, kb.embedding.dimensions
        )
        ref = DocumentRef(kb.id, ds.id, doc_id, obj.uri)
        await pipeline.upsert(
            d.vector_stores[kb.storage.vector_store_id],
            plan.index,
            pipeline.records(ref, version, chunks, vectors),
        )
        return version

    @DBOS.step(**_RETRIES)
    async def commit(self, doc_id: DocumentId, version: DocumentVersion) -> None:
        await self._deps.documents.mark_indexed(
            doc_id, version.source_version, version.config_hash, self._deps.clock()
        )

    @DBOS.step(**_RETRIES)
    async def delete_old_versions(
        self, plan: Plan, doc_id: DocumentId, version: DocumentVersion
    ) -> int:
        store = self._deps.vector_stores[plan.knowledge_base.storage.vector_store_id]
        return await pipeline.delete_old_versions(store, plan.index, doc_id, version)

    @DBOS.step(**_RETRIES)
    async def fail_document(self, doc_id: DocumentId, why: str) -> None:
        await self._deps.documents.set_status(
            doc_id, DocumentStatus.FAILED, why, self._deps.clock()
        )

    @DBOS.step(**_RETRIES)
    async def save_progress(self, job: JobRef, stats: IngestionJobStatistics) -> bool:
        """Returns whether the job still exists."""
        return await self._save(job, stats=stats)

    @DBOS.step(**_RETRIES)
    async def finish(
        self,
        job: JobRef,
        status: IngestionJobStatus,
        stats: IngestionJobStatistics,
        why: str | None,
    ) -> None:
        await self._save(job, status=status, stats=stats, why=why)
        log.info("ingestion job %s: %s, %s", job.job_id, status.value, stats.model_dump())

    async def _save(
        self,
        job: JobRef,
        *,
        stats: IngestionJobStatistics,
        status: IngestionJobStatus | None = None,
        why: str | None = None,
    ) -> bool:
        d = self._deps
        stored = await d.jobs.get(job.knowledge_base_id, job.data_source_id, job.job_id)
        if stored is None:
            return False
        update: dict[str, Any] = {"statistics": stats, "updated_at": d.clock()}
        if status is not None:
            update["status"] = status
        if why is not None:
            update["failure_reasons"] = [*stored.failure_reasons, why]
        return await d.jobs.update(stored.model_copy(update=update))


sync_workflows = SyncWorkflows()
"""The only instance."""
