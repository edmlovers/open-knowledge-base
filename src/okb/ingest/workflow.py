"""Sync jobs and data source deletions as DBOS workflows.

The data source is the source of truth: after a sync, the vector store holds
chunks of exactly the documents the source has and okb could index. A sync
runs in three phases, so that what left the source leaves the vector store
before the slow work of embedding:

    sync (one per job, its id is the job id)
      1. scan: list the source page by page and track each page's documents in
         one go; unchanged ones are done, unsupported or too large ones fail
      2. delete: the documents the scan did not find, then every chunk that is
         not of an indexed document's current version (failed documents,
         crashes)
      3. index: start `index_batch` for each batch of the documents left (a
         few at a time)
    index_batch (one per batch of documents to index)
      enqueue `index_document` for each document on the documents queue
    index_document (one per new, modified or failed document)
      if modified: delete its chunks; then fetch, parse, chunk, embed, upsert;
      commit as indexed. If it fails, it is left with no chunks.

No workflow's history grows with the number of documents but `sync`'s, by two
steps per thousand. Every step is idempotent: chunk ids derive from the
document, its version and the configuration, and a document is committed only
after its chunks are written, so a retried or resumed step rewrites the same
rows. Job statistics are counted from the documents table, so they are exact
after any retry.

If the server stops, DBOS resumes the workflows at its next start from their
last completed step; if it was upgraded in between, the job fails instead
(see `reconcile`). Stopping a job ends the scan, skips the deletions and
cancels the queued documents; documents being indexed are finished.

Deleting a data source is a workflow too: its chunks (unless its policy is
`RETAIN`), then its record with its documents and jobs.
"""

import logging
import uuid
from collections import deque
from collections.abc import Callable, Mapping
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
    DataDeletionPolicy,
    DataSource,
    DataSourceStatus,
    DocumentOutcome,
    DocumentStatus,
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
from okb.core.source import DocumentSources, SourceObject, check_size
from okb.core.vector import DeleteDataSource, DeleteDocument, IndexRef, VectorStore
from okb.ingest import pipeline
from okb.ingest.chunking import chunker_for
from okb.ingest.pipeline import DocumentRef, DocumentVersion

log = logging.getLogger(__name__)

INSTANCE_NAME = "okb-sync"
"""How DBOS finds the `SyncWorkflows` instance when it resumes a workflow."""

DOCUMENT_QUEUE = "okb-documents"
"""Where documents wait to be indexed. Its concurrency, per server, is the
config's `ingestion.concurrent_documents`."""

BATCHES_IN_FLIGHT = 2
"""Batches of documents a job indexes at once: enough to keep the queue fed."""

DOCUMENT_TIMEOUT = timedelta(minutes=30)
"""How long indexing one document may take, from when it leaves the queue."""

BATCH = 500
"""Documents per step when deleting, and per `index_batch`."""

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
        """The prefix of the ids of the job's batch and document workflows."""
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
class Scanned:
    """What scanning one listing page found."""

    next_cursor: str | None
    stopping: bool = False
    """The job was no longer in progress: the page was not listed."""


@dataclass(frozen=True, slots=True)
class Task:
    """A document to index."""

    document_id: DocumentId
    uri: str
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


def _deletion_prefix(ds_id: DataSourceId) -> str:
    return f"delete:{ds_id}:"


@DBOS.dbos_class()
class SyncWorkflows(DBOSConfiguredInstance):
    """The `IngestionRunner`: runs sync jobs and data source deletions as DBOS
    workflows.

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
        lists, deletes and starts nothing more, and ends once its documents in
        progress are done."""
        await _cancel(f"{job.id}:", status=WorkflowStatusString.ENQUEUED.value)

    async def delete_data_source(self, ds: DataSource) -> None:
        with SetWorkflowID(f"{_deletion_prefix(ds.id)}{uuid.uuid4()}"):
            await DBOS.start_workflow_async(
                self.remove_data_source, str(ds.knowledge_base_id), str(ds.id)
            )

    async def reconcile(self) -> None:
        """Ends the work left over that DBOS will not finish. Run once DBOS is
        launched: the workflows DBOS resumes are left alone.

        A job is failed, so that it does not block its data source forever:
        it is left over when the server stopped before queuing it, when its
        workflow ended without saving the job's status (the app database was
        unreachable), or when the server was upgraded mid-job: DBOS resumes
        only the workflows of the code version that started them.

        A data source left `DELETING` is deleted again: the deletion is
        idempotent, and the user asked for it.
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
        for ds in await self._deps.data_sources.list_deleting():
            running = await DBOS.list_workflows_async(
                workflow_id_prefix=_deletion_prefix(ds.id),
                status=sorted(RESUMABLE),
                app_version=DBOS.application_version,
                load_input=False,
                load_output=False,
            )
            if not running:
                await _cancel(_deletion_prefix(ds.id))
                log.warning("data source %s: deleting it again", ds.id)
                await self.delete_data_source(ds)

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
        if plan is None:  # stopped before it began
            if await self.status(job) is IngestionJobStatus.STOPPING:
                await self.finish(job, IngestionJobStatus.STOPPED, [], 0)
            return
        # 1. Scan. Only a complete listing says which documents are gone.
        cursor: str | None = None
        while True:
            try:
                scanned = await self.scan_page(job, plan, cursor)
            except Exception as e:  # noqa: BLE001 (the source cannot be listed)
                await self.finish(job, IngestionJobStatus.FAILED, [reason(e)], 0)
                return
            if scanned.stopping:
                await self.finish(job, IngestionJobStatus.STOPPED, [], 0)
                return
            if (cursor := scanned.next_cursor) is None:
                break
        # 2. Delete what the source no longer has, before indexing anything.
        deleted = 0
        while removed := await self.remove_missing(job):
            deleted += removed
        if removed is None:  # stopping
            await self.finish(job, IngestionJobStatus.STOPPED, [], deleted)
            return
        after: DocumentId | None = None
        while (after := await self.remove_stale_chunks(job, after)) is not None:
            pass
        # 3. Index. A stop ends it early; `finish` then records `STOPPED`.
        await self._index(job)
        await self.finish(job, IngestionJobStatus.COMPLETE, [], deleted)

    async def _index(self, job: JobRef) -> None:
        """Indexes the documents the scan left, a batch at a time, until the
        last one or a stop."""
        batches: deque[WorkflowHandleAsync[None]] = deque()
        after: DocumentId | None = None
        more = True
        number = 0
        while more or batches:
            if not (more and len(batches) < BATCHES_IN_FLIGHT):
                await batches.popleft().get_result()
                continue
            tasks = await self.next_tasks(job, after)
            more = len(tasks) == BATCH
            if not tasks:
                continue
            with SetWorkflowID(f"{job.children}{number}"):
                batches.append(await DBOS.start_workflow_async(self.index_batch, job, tasks))
            number += 1
            after = tasks[-1].document_id

    @DBOS.workflow()
    async def index_batch(self, job: JobRef, tasks: list[Task]) -> None:
        handles: list[WorkflowHandleAsync[None]] = []
        for task in tasks:
            with (
                SetWorkflowID(f"{job.children}{task.document_id}"),
                SetWorkflowTimeout(DOCUMENT_TIMEOUT.total_seconds()),
            ):
                handles.append(
                    await DBOS.enqueue_workflow_async(
                        DOCUMENT_QUEUE, self.index_document, job, task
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
    async def index_document(self, job: JobRef, task: Task) -> None:
        if await self.status(job) is not IngestionJobStatus.IN_PROGRESS:
            # Enqueued after the stop cancelled the queue: `finish` settles it.
            return
        try:
            await self.start_document(task.document_id)
            if task.outcome is DocumentOutcome.MODIFIED:
                # The old version goes first: a document never has chunks of
                # two versions. Searches miss it until it is indexed again.
                await self.clear_document(job, task.document_id)
            version = await self.index(job, task)
            await self.commit(task.document_id, version, task.outcome)
        except Exception as e:  # noqa: BLE001 (the document fails, the job carries on)
            await self.fail_document(task.document_id, reason(e))
            try:
                # A failed document has no chunks, not even some of a version
                # written before the failure.
                await self.clear_document(job, task.document_id)
            except Exception as cleared:  # noqa: BLE001 (the next sync deletes them)
                log.warning("cannot delete the chunks of %s: %s", task.uri, reason(cleared))

    @DBOS.workflow()
    async def remove_data_source(self, kb_id: str, ds_id: str) -> None:
        kb, ds = KnowledgeBaseId(uuid.UUID(kb_id)), DataSourceId(uuid.UUID(ds_id))
        try:
            await self.delete_chunks(kb, ds)
            await self.delete_record(kb, ds)
        except Exception as e:  # noqa: BLE001 (the user can delete it again)
            log.warning("cannot delete data source %s: %s", ds, reason(e))
            await self.deletion_failed(ds)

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
    async def scan_page(self, job: JobRef, plan: Plan, cursor: str | None) -> Scanned:
        """Lists one page of the source and records that the job found its
        documents. Settles those it need not index: unchanged ones, and those
        it cannot (unsupported format, too large)."""
        d = self._deps
        if await self._stopping(job):
            return Scanned(next_cursor=None, stopping=True)
        async with d.sources.open(plan.data_source.configuration) as source:
            page = await source.list(cursor)
        if not page.objects:
            return Scanned(page.next_cursor)
        now = d.clock()
        tracked = await d.documents.track_many(
            plan.knowledge_base.id,
            plan.data_source.id,
            [o.uri for o in page.objects],
            job.job_id,
            now,
        )
        by_uri = {doc.uri: doc for doc in tracked}
        unchanged: list[DocumentId] = []
        for obj in page.objects:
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
        await d.documents.mark_unchanged(unchanged, now)
        return Scanned(page.next_cursor)

    @DBOS.step(**_RETRIES)
    async def remove_missing(self, job: JobRef) -> int | None:
        """Deletes up to `BATCH` documents the job did not find in the source,
        chunks first. Returns how many; `None` if the job is stopping."""
        d = self._deps
        if await self._stopping(job):
            return None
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
        that are not of an indexed document's current version: those of failed
        documents, and those a crash left behind. Returns where the next batch
        starts, `None` after the last."""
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
            indexed = doc is not None and doc.status is DocumentStatus.INDEXED
            keep = doc.stored_version if doc is not None and indexed else None
            if found - {keep}:
                deleted = await store.delete(
                    plan.index, DeleteDocument(document_id=doc_id, keep_version=keep)
                )
                log.info("deleted %d stale chunks of document %s", deleted, doc_id)
        return list(versions)[-1] if len(versions) == BATCH else None

    @DBOS.step(**_RETRIES)
    async def next_tasks(self, job: JobRef, after: DocumentId | None) -> list[Task]:
        """The next `BATCH` documents to index, by id after `after`; none if
        the job is stopping."""
        d = self._deps
        if await self._stopping(job):
            return []
        docs = await d.documents.pending(job.job_id, after=after, limit=BATCH)
        return [
            Task(
                doc.id,
                doc.uri,
                DocumentOutcome.NEW if doc.source_version is None else DocumentOutcome.MODIFIED,
            )
            for doc in docs
        ]

    @DBOS.step(**_RETRIES)
    async def start_document(self, doc_id: DocumentId) -> None:
        await self._deps.documents.start(doc_id, self._deps.clock())

    @DBOS.step(**_RETRIES)
    async def index(self, job: JobRef, task: Task) -> DocumentVersion:
        """Fetch, parse, chunk, embed and upsert: the new version's chunks are in
        the store."""
        d = self._deps
        plan = await self._plan(job)
        kb, ds = plan.knowledge_base, plan.data_source
        recipe = self._recipe(ds, task.uri)
        if isinstance(recipe, str):  # the server's parsers changed since the scan
            raise ParseError(recipe)
        parser, chunker, config_hash = recipe
        async with d.sources.open(ds.configuration) as source:
            # The size was checked when listed; the source checks it again.
            fetched = await pipeline.fetch(source, SourceObject(task.uri, version="", size=0))
        version = DocumentVersion(fetched.version, config_hash)
        attributes = pipeline.metadata(fetched)
        parsed = await pipeline.parse(parser, fetched)
        chunks = await pipeline.chunk(chunker, parsed)
        vectors = await pipeline.embed(
            d.embedders[kb.embedding.model_id], chunks, kb.embedding.dimensions
        )
        ref = DocumentRef(kb.id, ds.id, task.document_id, task.uri)
        await pipeline.upsert(
            self._store(plan),
            plan.index,
            pipeline.records(ref, version, chunks, vectors, attributes),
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
    async def finish(
        self, job: JobRef, status: IngestionJobStatus, reasons: list[str], deleted: int
    ) -> None:
        await self._finish(job, status, reasons, deleted=deleted)

    @DBOS.step(**_RETRIES)
    async def delete_chunks(self, kb_id: KnowledgeBaseId, ds_id: DataSourceId) -> None:
        """Deletes the data source's chunks, unless its policy keeps them."""
        d = self._deps
        kb = await d.knowledge_bases.get(kb_id)
        ds = await d.data_sources.get(kb_id, ds_id)
        if kb is None or ds is None or ds.data_deletion_policy is DataDeletionPolicy.RETAIN:
            return
        plan = Plan(knowledge_base=kb, data_source=ds)
        store = d.vector_stores.get(kb.storage.vector_store_id)
        if store is None:
            raise ConfigError(f"vector store {kb.storage.vector_store_id!r} is not configured")
        deleted = await store.delete(plan.index, DeleteDataSource(data_source_id=ds_id))
        log.info("deleted %d chunks of data source %s", deleted, ds_id)

    @DBOS.step(**_RETRIES)
    async def delete_record(self, kb_id: KnowledgeBaseId, ds_id: DataSourceId) -> None:
        await self._deps.data_sources.delete(kb_id, ds_id)
        log.info("data source %s deleted from knowledge base %s", ds_id, kb_id)

    @DBOS.step(**_RETRIES)
    async def deletion_failed(self, ds_id: DataSourceId) -> None:
        d = self._deps
        await d.data_sources.set_status(ds_id, DataSourceStatus.DELETE_UNSUCCESSFUL, d.clock())

    # ------------------------------------------------------------- helpers --

    async def _stopping(self, job: JobRef) -> bool:
        """Inside a step: whether the job is no longer in progress."""
        d = self._deps
        stored = await d.jobs.get(job.knowledge_base_id, job.data_source_id, job.job_id)
        return stored is None or stored.status is not IngestionJobStatus.IN_PROGRESS

    async def _finish(
        self, job: JobRef, status: IngestionJobStatus, reasons: list[str], *, deleted: int
    ) -> None:
        """Ends the job: fails the documents it left unfinished, counts what it
        did, saves its final status. A job asked to stop ends `STOPPED`, even
        if it got to the end."""
        d = self._deps
        now = d.clock()
        await d.documents.settle(job.job_id, UNFINISHED, now)
        stats = await d.documents.statistics(job.job_id)
        stored = await d.jobs.get(job.knowledge_base_id, job.data_source_id, job.job_id)
        if stored is None:  # deleted with its data source
            return
        if status is IngestionJobStatus.COMPLETE and stored.status is IngestionJobStatus.STOPPING:
            status = IngestionJobStatus.STOPPED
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
