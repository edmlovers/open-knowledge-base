"""Sync jobs as DBOS workflows.

A job is three levels of workflows, so that no workflow's history grows with
the size of the bucket and documents are indexed in parallel:

    sync (one per job, its id is the job id)
      list a page of the source, start `index_page` for it (a few at a time)
      once every page is done: delete the documents the job did not find,
      then the chunks that match no document's indexed version
    index_page (one per listing page)
      track the page's documents in one go; the unchanged ones are done
      enqueue `index_document` for each of the others on the documents queue
    index_document (one per new, modified or failed document)
      if modified: delete its chunks; then fetch, parse, chunk, embed, upsert;
      commit as indexed

Every step is idempotent: chunk ids derive from the document, its version and
the configuration, and a document is committed only after its chunks are
written, so a retried or resumed step rewrites the same rows. A modified
document's old chunks are deleted before it is indexed again, so its chunks
are never of two versions. Job statistics are counted from the documents
table, so they are exact after any retry.

If the server stops, DBOS resumes the workflows at its next start from their
last completed step; if it was upgraded in between, the job fails instead
(see `reconcile`). Stopping a job cancels its queued documents; documents
being indexed are finished.
"""

import logging
import uuid
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any

from dbos import (
    DBOS,
    DBOSConfiguredInstance,
    SetWorkflowID,
    SetWorkflowTimeout,
    WorkflowHandleAsync,
    WorkflowStatusString,
    error,
)

from okb.core.chunk import Chunker, Tokenizer
from okb.core.embedding import EmbeddingProvider
from okb.core.errors import ConfigError, InternalError, NotFoundError, OkbError, ParseError
from okb.core.ids import DataSourceId, DocumentId, IngestionJobId, KnowledgeBaseId
from okb.core.model import (
    DataSource,
    DocumentOutcome,
    IngestionJob,
    IngestionJobStatus,
    KnowledgeBase,
)
from okb.core.parse import Parser, ParserRegistry
from okb.core.repository import (
    DataSourceRepository,
    DocumentRepository,
    IngestionJobRepository,
    KnowledgeBaseRepository,
)
from okb.core.source import DocumentSources, ListPage, SourceObject, check_size
from okb.core.vector import DeleteDocument, IndexRef, VectorStore
from okb.ingest import pipeline
from okb.ingest.chunking import chunker_for
from okb.ingest.pipeline import DocumentRef, DocumentVersion

log = logging.getLogger(__name__)

INSTANCE_NAME = "okb-sync"
"""How DBOS finds the `SyncWorkflows` instance when it resumes a workflow."""

DOCUMENT_QUEUE = "okb-documents"
"""Where documents wait to be indexed. Its concurrency, per server, is the
config's `ingestion.concurrent_documents`."""

PAGES_IN_FLIGHT = 2
"""Listing pages a job works on at once: enough to keep the queue fed."""

DOCUMENT_TIMEOUT = timedelta(minutes=30)
"""How long indexing one document may take, from when it leaves the queue."""

BATCH = 500
"""Documents per step when deleting removed documents and stale chunks."""

RESUMABLE = frozenset({WorkflowStatusString.PENDING.value, WorkflowStatusString.ENQUEUED.value})
"""DBOS statuses of a workflow that DBOS still runs or resumes."""

UNFINISHED = "the sync ended before this document was indexed"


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

    @property
    def children(self) -> str:
        """The prefix of the ids of the job's page and document workflows."""
        return f"{self.job_id}:"


@dataclass(frozen=True, slots=True)
class Plan:
    """The knowledge base and data source as a step found them."""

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


@dataclass(frozen=True, slots=True)
class Task:
    """A document of a page that needs indexing."""

    position: int
    """In the page."""
    document_id: DocumentId
    outcome: DocumentOutcome
    """`NEW` or `MODIFIED`, once indexed."""


def _retryable(failure: BaseException) -> bool:
    return isinstance(failure, OkbError) and failure.retryable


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


def unsupported(uri: str) -> str:
    name = uri.rsplit("/", 1)[-1]
    kind = f".{name.rsplit('.', 1)[-1]} files" if "." in name else "files without an extension"
    return f"unsupported format: {kind} cannot be parsed yet"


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

    # ------------------------------------------------------------ runner --

    @staticmethod
    async def register_queue(concurrent_documents: int) -> None:
        """Declares the documents queue. Run once DBOS is launched."""
        await DBOS.register_queue_async(
            DOCUMENT_QUEUE,
            worker_concurrency=concurrent_documents,
            polling_interval_sec=0.25,
            on_conflict="always_update",
        )

    async def start(self, job: IngestionJob) -> None:
        with SetWorkflowID(str(job.id)):
            await DBOS.start_workflow_async(
                self.sync, str(job.knowledge_base_id), str(job.data_source_id), str(job.id)
            )

    async def stop(self, job: IngestionJob) -> None:
        """Cancels the job's queued documents. The job, already `STOPPING`,
        starts no new page and ends once its documents in progress are done."""
        await _cancel(f"{job.id}:", status=WorkflowStatusString.ENQUEUED.value)

    async def reconcile(self) -> None:
        """Fails the jobs left running that DBOS will not finish, so they do not
        block their data source forever. Run once DBOS is launched: the jobs
        DBOS resumes are left alone.

        A job is left over when the server stopped before queuing it, when its
        workflow ended without saving the job's status (the app database was
        unreachable), or when the server was upgraded mid-job: DBOS resumes
        only the workflows of the code version that started them.
        """
        for job in await self._deps.jobs.list_running():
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
            await _cancel(f"{job.id}:")
            ref = JobRef(job.knowledge_base_id, job.data_source_id, job.id)
            await self._finish(ref, IngestionJobStatus.FAILED, [why], deleted=0)

    # ----------------------------------------------------------- workflows --

    @DBOS.workflow()
    async def sync(self, kb_id: str, ds_id: str, job_id: str) -> None:
        job = JobRef(
            KnowledgeBaseId(uuid.UUID(kb_id)),
            DataSourceId(uuid.UUID(ds_id)),
            IngestionJobId(uuid.UUID(job_id)),
        )
        try:
            await self._sync(job)
        except Exception as e:  # noqa: BLE001 (any failure ends the job, saying why)
            # Left running, the job would block every later sync of its data
            # source. If this fails too, `reconcile` ends it at the next start.
            await _cancel(job.children)
            await self.finish(job, IngestionJobStatus.FAILED, [reason(e)], 0)

    async def _sync(self, job: JobRef) -> None:
        plan = await self.begin(job)
        if plan is None:  # stopped before it began, or deleted with its data source
            if await self.status(job) is IngestionJobStatus.STOPPING:
                await self.finish(job, IngestionJobStatus.STOPPED, [], 0)
            return
        failure = await self._index_pages(job, plan)
        if failure is not None:
            await self.finish(job, IngestionJobStatus.FAILED, [failure], 0)
        elif await self.status(job) is not IngestionJobStatus.IN_PROGRESS:
            await self.finish(job, IngestionJobStatus.STOPPED, [], 0)  # or deleted: no-op
        else:
            # Only now is every document of the source known to be tracked.
            deleted = 0
            while removed := await self.remove_missing(job):
                deleted += removed
            after: DocumentId | None = None
            while (after := await self.remove_stale_chunks(job, after)) is not None:
                pass
            await self.finish(job, IngestionJobStatus.COMPLETE, [], deleted)

    async def _index_pages(self, job: JobRef, plan: Plan) -> str | None:
        """Lists the source and indexes it page by page, until the last page or
        a stop. Returns why listing failed, if it did; the pages started are
        finished all the same."""
        pages: deque[WorkflowHandleAsync[None]] = deque()
        cursor: str | None = None
        failure: str | None = None
        more = True
        number = 0
        while more or pages:
            if not (more and len(pages) < PAGES_IN_FLIGHT):
                await pages.popleft().get_result()
                continue
            more = False
            if await self.status(job) is not IngestionJobStatus.IN_PROGRESS:
                continue  # stopping, or deleted
            try:
                page = await self.list_page(plan, cursor)
            except Exception as e:  # noqa: BLE001 (reported once the pages started are done)
                failure = reason(e)
                continue
            with SetWorkflowID(f"{job.children}{number}"):
                pages.append(
                    await DBOS.start_workflow_async(self.index_page, job, number, page.objects)
                )
            number += 1
            cursor = page.next_cursor
            more = cursor is not None
        return failure

    @DBOS.workflow()
    async def index_page(self, job: JobRef, number: int, objects: list[SourceObject]) -> None:
        tasks = await self.track_page(job, objects)
        handles: list[WorkflowHandleAsync[None]] = []
        for task in tasks:
            with (
                SetWorkflowID(f"{job.children}{number}:{task.position}"),
                SetWorkflowTimeout(DOCUMENT_TIMEOUT.total_seconds()),
            ):
                handles.append(
                    await DBOS.enqueue_workflow_async(
                        DOCUMENT_QUEUE, self.index_document, job, objects[task.position], task
                    )
                )
        for handle in handles:
            try:
                await handle.get_result()
            except error.DBOSAwaitedWorkflowCancelledError:
                pass  # stopped, or timed out: `finish` fails the document if it began
            except Exception:
                log.exception("indexing a document of job %s failed", job.job_id)

    @DBOS.workflow()
    async def index_document(self, job: JobRef, obj: SourceObject, task: Task) -> None:
        if await self.status(job) is not IngestionJobStatus.IN_PROGRESS:
            # Enqueued after the stop cancelled the queue: `finish` settles it.
            return
        try:
            await self.start_document(task.document_id)
            if task.outcome is DocumentOutcome.MODIFIED:
                # The old version goes first: a document never has chunks of
                # two versions. Searches miss it until it is indexed again.
                await self.clear_document(job, task.document_id)
            version = await self.index(job, task.document_id, obj)
            await self.commit(task.document_id, version, task.outcome)
        except Exception as e:  # noqa: BLE001 (the document fails, the job carries on)
            await self.fail_document(task.document_id, reason(e))

    # --------------------------------------------------------------- steps --

    @DBOS.step(**_RETRIES)
    async def begin(self, job: JobRef) -> Plan | None:
        """Checks what the job needs and marks it in progress. `None` if it is
        gone or no longer starting (stopped, or failed by the service)."""
        d = self._deps
        stored = await d.jobs.get(job.knowledge_base_id, job.data_source_id, job.job_id)
        if stored is None:
            return None
        if stored.status is IngestionJobStatus.STARTING:
            started = await d.jobs.transition(
                job.job_id,
                [IngestionJobStatus.STARTING],
                IngestionJobStatus.IN_PROGRESS,
                d.clock(),
            )
            if not started:
                return None
        elif stored.status is not IngestionJobStatus.IN_PROGRESS:
            return None
        plan = await self._plan(job)
        kb = plan.knowledge_base
        if kb.embedding.model_id not in d.embedders:
            raise ConfigError(
                f"embedding model {kb.embedding.model_id!r} cannot be used by this server"
            )
        if kb.storage.vector_store_id not in d.vector_stores:
            raise ConfigError(f"vector store {kb.storage.vector_store_id!r} is not configured")
        return plan

    @DBOS.step(**_RETRIES)
    async def status(self, job: JobRef) -> IngestionJobStatus | None:
        stored = await self._deps.jobs.get(job.knowledge_base_id, job.data_source_id, job.job_id)
        return None if stored is None else stored.status

    @DBOS.step(**_RETRIES)
    async def list_page(self, plan: Plan, cursor: str | None) -> ListPage:
        async with self._deps.sources.open(plan.data_source.configuration) as source:
            return await source.list(cursor)

    @DBOS.step(**_RETRIES)
    async def track_page(self, job: JobRef, objects: Sequence[SourceObject]) -> list[Task]:
        """Records that the job found these documents. Settles those it need
        not index: unchanged ones, and those it cannot (unsupported format,
        too large). Returns the others."""
        d = self._deps
        if not objects:
            return []
        plan = await self._plan(job)
        now = d.clock()
        tracked = await d.documents.track_many(
            plan.knowledge_base.id, plan.data_source.id, [o.uri for o in objects], job.job_id, now
        )
        by_uri = {doc.uri: doc for doc in tracked}
        tasks: list[Task] = []
        unchanged: list[DocumentId] = []
        for position, obj in enumerate(objects):
            doc = by_uri[obj.uri]
            recipe = self._recipe(plan.data_source, obj.uri)
            if isinstance(recipe, str):
                await d.documents.mark_failed(doc.id, recipe, now)
                continue
            try:
                check_size(obj.size, pipeline.MAX_DOCUMENT_BYTES)
            except ParseError as e:
                await d.documents.mark_failed(doc.id, e.message, now)
                continue
            if doc.is_current(obj.version, recipe[2]):
                unchanged.append(doc.id)
                continue
            outcome = (
                DocumentOutcome.NEW if doc.source_version is None else DocumentOutcome.MODIFIED
            )
            tasks.append(Task(position, doc.id, outcome))
        await d.documents.mark_unchanged(unchanged, now)
        return tasks

    @DBOS.step(**_RETRIES)
    async def start_document(self, doc_id: DocumentId) -> None:
        await self._deps.documents.start(doc_id, self._deps.clock())

    @DBOS.step(**_RETRIES)
    async def index(self, job: JobRef, doc_id: DocumentId, obj: SourceObject) -> DocumentVersion:
        """Fetch, parse, chunk, embed and upsert: the new version's chunks are in
        the store, next to the old version's."""
        d = self._deps
        plan = await self._plan(job)
        kb, ds = plan.knowledge_base, plan.data_source
        recipe = self._recipe(ds, obj.uri)
        if isinstance(recipe, str):  # the data source changed since the page was tracked
            raise ParseError(recipe)
        parser, chunker, config_hash = recipe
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
            self._store(plan), plan.index, pipeline.records(ref, version, chunks, vectors)
        )
        return version

    @DBOS.step(**_RETRIES)
    async def commit(
        self, doc_id: DocumentId, version: DocumentVersion, outcome: DocumentOutcome
    ) -> None:
        await self._deps.documents.mark_indexed(
            doc_id, version.source_version, version.config_hash, outcome, self._deps.clock()
        )

    @DBOS.step(**_RETRIES)
    async def clear_document(self, job: JobRef, doc_id: DocumentId) -> int:
        """Deletes every chunk of the document."""
        plan = await self._plan(job)
        return await self._store(plan).delete(
            plan.index, DeleteDocument(document_id=doc_id, keep_version=None)
        )

    @DBOS.step(**_RETRIES)
    async def fail_document(self, doc_id: DocumentId, why: str) -> None:
        await self._deps.documents.mark_failed(doc_id, why, self._deps.clock())

    @DBOS.step(**_RETRIES)
    async def remove_missing(self, job: JobRef) -> int:
        """Deletes up to `BATCH` documents the job did not find in the source,
        chunks first. Returns how many."""
        d = self._deps
        plan = await self._plan(job)
        gone = await d.documents.unseen(job.data_source_id, job.job_id, limit=BATCH)
        store = self._store(plan)
        for doc in gone:
            await store.delete(plan.index, DeleteDocument(document_id=doc.id, keep_version=None))
            await d.documents.delete(doc.id)
        return len(gone)

    @DBOS.step(**_RETRIES)
    async def remove_stale_chunks(self, job: JobRef, after: DocumentId | None) -> DocumentId | None:
        """Deletes the chunks of up to `BATCH` documents, by id after `after`,
        that match no document's indexed version: left by a crash between
        writing a version and committing it, or by a failed deletion. Returns
        where the next batch starts, `None` after the last."""
        d = self._deps
        plan = await self._plan(job)
        store = self._store(plan)
        stored = await store.document_versions(
            plan.index, job.data_source_id, after=after, limit=BATCH
        )
        versions: dict[DocumentId, set[str]] = {}
        for v in stored:
            versions.setdefault(v.document_id, set()).add(v.document_version)
        docs = {
            doc.id: doc for doc in await d.documents.get_many(job.data_source_id, list(versions))
        }
        for doc_id, found in versions.items():
            doc = docs.get(doc_id)
            keep = None if doc is None else doc.stored_version
            if found - {keep}:
                deleted = await store.delete(
                    plan.index, DeleteDocument(document_id=doc_id, keep_version=keep)
                )
                log.info("deleted %d stale chunks of document %s", deleted, doc_id)
        return list(versions)[-1] if len(versions) == BATCH else None

    @DBOS.step(**_RETRIES)
    async def finish(
        self, job: JobRef, status: IngestionJobStatus, reasons: list[str], deleted: int
    ) -> None:
        await self._finish(job, status, reasons, deleted=deleted)

    # ------------------------------------------------------------- helpers --

    async def _finish(
        self, job: JobRef, status: IngestionJobStatus, reasons: list[str], *, deleted: int
    ) -> None:
        """Ends the job: fails the documents it left unfinished, counts what it
        did, saves its final status."""
        d = self._deps
        now = d.clock()
        await d.documents.settle(job.job_id, UNFINISHED, now)
        stats = await d.documents.statistics(job.job_id)
        stored = await d.jobs.get(job.knowledge_base_id, job.data_source_id, job.job_id)
        if stored is None:  # deleted with its data source
            return
        await d.jobs.update(
            stored.model_copy(
                update={
                    "status": status,
                    "statistics": stats.model_copy(update={"number_of_documents_deleted": deleted}),
                    "failure_reasons": [*stored.failure_reasons, *reasons],
                    "updated_at": now,
                }
            )
        )
        log.info("ingestion job %s: %s, %s", job.job_id, status.value, stats.model_dump())

    async def _plan(self, job: JobRef) -> Plan:
        d = self._deps
        kb = await d.knowledge_bases.get(job.knowledge_base_id)
        ds = await d.data_sources.get(job.knowledge_base_id, job.data_source_id)
        if kb is None or ds is None:
            raise NotFoundError(f"data source {job.data_source_id}")
        return Plan(knowledge_base=kb, data_source=ds)

    def _recipe(self, ds: DataSource, uri: str) -> tuple[Parser, Chunker, str] | str:
        """How a document is parsed and chunked, and the hash of it; or why it
        cannot be."""
        parser = self._deps.parsers.parser_for(uri)
        if parser is None:
            return unsupported(uri)
        chunker = chunker_for(ds.vector_ingestion.chunking_configuration, self._deps.tokenizer)
        return parser, chunker, pipeline.config_hash(ds.vector_ingestion, parser, chunker)

    def _store(self, plan: Plan) -> VectorStore:
        return self._deps.vector_stores[plan.knowledge_base.storage.vector_store_id]


async def _cancel(prefix: str, *, status: str | None = None) -> None:
    """Cancels the workflows whose id starts with `prefix` that have not ended
    (only those in `status`, if given)."""
    active = [status] if status else sorted(RESUMABLE)
    workflows = await DBOS.list_workflows_async(
        workflow_id_prefix=prefix, status=active, load_input=False, load_output=False
    )
    if workflows:
        await DBOS.cancel_workflows_async([w.workflow_id for w in workflows])


sync_workflows = SyncWorkflows()
"""The only instance."""
