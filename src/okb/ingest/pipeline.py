"""The ingestion steps, one function each.

Each is idempotent: chunk ids are derived from the document's version and the
configuration, so redoing a step after a crash rewrites the same rows. The
workflow (`okb.ingest.workflow`) decides which run as durable steps.
"""

import asyncio
import hashlib
import json
from dataclasses import dataclass
from datetime import timedelta

from okb.core.chunk import Chunker, TextChunk
from okb.core.embedding import EmbeddingProvider, InputType
from okb.core.errors import ParseError, ProviderError
from okb.core.ids import DataSourceId, DocumentId, KnowledgeBaseId, derive_chunk_id
from okb.core.metadata import metadata_uri, parse_metadata_file
from okb.core.model import VectorIngestionConfiguration, stored_version
from okb.core.parse import ParsedDocument, ParseInput, Parser
from okb.core.source import DocumentSource, FetchedObject, SourceObject, check_size
from okb.core.vector import ChunkRecord, IndexRef, VectorStore

MAX_DOCUMENT_BYTES = 50 * 1024 * 1024
"""Larger documents fail without being read, as in Bedrock."""

MAX_RATE_LIMIT_WAIT = timedelta(minutes=1)
"""The longest an embedding call waits when the provider asks it to slow down."""

PAGE_NUMBER_KEY = "x-amz-bedrock-kb-document-page-number"
"""Chunk metadata key for the page a chunk starts on, as Bedrock names it."""


@dataclass(frozen=True, slots=True)
class DocumentVersion:
    """What a document's chunks were made from."""

    source_version: str
    """The source's version of the content (S3 ETag)."""
    config_hash: str
    """See `config_hash`."""

    @property
    def stored(self) -> str:
        """The version written with each chunk, which old chunks are deleted by."""
        return stored_version(self.source_version, self.config_hash)


def config_hash(
    configuration: VectorIngestionConfiguration, parser: Parser, chunker: Chunker
) -> str:
    """Changes whenever the same bytes would give other chunks: a different
    parsing or chunking configuration, or a new parser or chunker version."""
    payload = json.dumps(
        {
            "configuration": configuration.model_dump(mode="json", by_alias=True),
            "parser": [parser.name, parser.version],
            "chunker": [chunker.name, chunker.version],
        },
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


async def fetch(source: DocumentSource, obj: SourceObject) -> FetchedObject:
    """Checks the size listed, then the source checks the size it finds: the
    object may have changed since it was listed."""
    check_size(obj.size, MAX_DOCUMENT_BYTES)
    return await source.fetch(obj.uri, max_bytes=MAX_DOCUMENT_BYTES)


async def parse(parser: Parser, fetched: FetchedObject) -> ParsedDocument:
    """Off the event loop: parsing is CPU work on untrusted input."""
    document = ParseInput(uri=fetched.uri, content_type=fetched.content_type, data=fetched.data)
    return await asyncio.to_thread(parser.parse, document)


async def chunk(chunker: Chunker, document: ParsedDocument) -> list[TextChunk]:
    chunks = await asyncio.to_thread(chunker.chunk, document)
    if not chunks:
        raise ParseError("the document has no text")
    return chunks


async def embed(
    embedder: EmbeddingProvider, chunks: list[TextChunk], dimensions: int
) -> list[list[float]]:
    try:
        vectors = await embedder.embed(InputType.DOCUMENT, [c.text for c in chunks])
    except ProviderError as e:
        if e.retry_after is not None:
            # The step's own backoff is seconds; a rate limit can need longer.
            # Waiting here makes its next attempt come after what was asked.
            await asyncio.sleep(min(e.retry_after, MAX_RATE_LIMIT_WAIT).total_seconds())
        raise
    wrong = next((v for v in vectors if len(v) != dimensions), None)
    if wrong is not None:
        raise ProviderError(
            f"the embedding model returned {len(wrong)} dimensions; the knowledge base "
            f"stores {dimensions}",
            retryable=False,
        )
    return vectors


@dataclass(frozen=True, slots=True)
class DocumentRef:
    knowledge_base_id: KnowledgeBaseId
    data_source_id: DataSourceId
    document_id: DocumentId
    uri: str


def metadata(fetched: FetchedObject) -> dict[str, object]:
    """The attributes of the document's metadata file, for each of its
    chunks. Checked before the slow steps: a bad file fails the document."""
    if fetched.metadata is None:
        return {}
    try:
        return parse_metadata_file(fetched.metadata)
    except ParseError as e:
        raise ParseError(f"{metadata_uri(fetched.uri)}: {e.message}") from None


def records(
    doc: DocumentRef,
    version: DocumentVersion,
    chunks: list[TextChunk],
    vectors: list[list[float]],
    attributes: dict[str, object],
) -> list[ChunkRecord]:
    """`attributes`: the document's metadata, on every chunk."""
    return [
        ChunkRecord(
            id=derive_chunk_id(
                doc.knowledge_base_id,
                doc.document_id,
                version.source_version,
                version.config_hash,
                c.index,
            ),
            document_id=doc.document_id,
            data_source_id=doc.data_source_id,
            document_version=version.stored,
            source_uri=doc.uri,
            text=c.text,
            embedding=vector,
            metadata=(
                attributes
                if c.page_start is None
                else {**attributes, PAGE_NUMBER_KEY: c.page_start}
            ),
        )
        for c, vector in zip(chunks, vectors, strict=True)
    ]


async def upsert(store: VectorStore, index: IndexRef, chunks: list[ChunkRecord]) -> None:
    await store.upsert(index, chunks)
