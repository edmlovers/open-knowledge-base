<h1 align="center">Open Knowledge Base</h1>

<p align="center">
  <strong>Self-hosted retrieval for RAG, written in Python.</strong><br>
  Point it at your documents in S3, and it parses, chunks, embeds and indexes them,<br>
  then serves a <code>Retrieve</code> API compatible with Amazon Bedrock Knowledge Bases.
</p>

<p align="center">
  <a href="LICENSE"><img alt="License: Apache-2.0" src="https://img.shields.io/badge/license-Apache--2.0-blue.svg"></a>
  <img alt="Status: pre-alpha" src="https://img.shields.io/badge/status-pre--alpha-orange.svg">
  <img alt="Python 3.14+" src="https://img.shields.io/badge/python-3.14%2B-3776ab.svg">
</p>

> [!WARNING]
> **Open Knowledge Base is in early development.** Syncing text and Markdown documents from S3 into pgvector works, incrementally; retrieval is not implemented yet. Nothing here is ready for production use. Star or watch the repository to follow progress.

---

## Why

Managed knowledge-base services make retrieval-augmented generation easy, but they tie your data, your embedding model and your vector database to one cloud. Open Knowledge Base gives you the same workflow on infrastructure you control:

- **Bring your own models.** Use any embedding or rerank provider: OpenAI, Cohere, or anything that speaks the OpenAI API, such as Ollama, vLLM or LM Studio.
- **Bring your own vector database.** Vector stores are pluggable; pgvector comes first.
- **Keep your client code.** The data plane follows the Bedrock Agent Runtime `Retrieve` API, so existing AWS SDK code works by changing only the endpoint.
- **Run it anywhere.** A single Python service with a web UI, plus Postgres.

## Features

The checklist tracks what the first release will contain.

**Ingestion**
- [ ] S3 and S3-compatible data sources (MinIO, Cloudflare R2), synced incrementally: only new, changed or deleted documents are processed
- [ ] Realtime ingestion and deletion of individual documents by S3 URI
- [ ] Built-in parsers for text, Markdown, HTML, CSV, DOCX and PDF (text layer)
- [ ] Structure-aware parsing (headings, lists, tables, page numbers), designed to support more formats and parsing strategies
- [ ] Fixed-size, token-based chunking with overlap
- [ ] Per-document metadata from `<file>.metadata.json` sidecar files

**Retrieval**
- [ ] `Retrieve` with the same request and response format as Bedrock Knowledge Bases
- [ ] Semantic and hybrid (keyword + vector, fused with Reciprocal Rank Fusion) search
- [ ] Metadata filters with the full Bedrock operator set (`equals`, `in`, `startsWith`, `andAll`, `orAll`, …)
- [ ] Optional reranking

**Operations**
- [ ] Many knowledge bases per instance, each with many data sources
- [ ] Admin-curated catalog of embedding models, rerank models and vector stores in one config file
- [ ] Web UI to manage knowledge bases and data sources, run and monitor syncs, and try queries in a retrieval playground
- [ ] Secrets read from environment variables, never stored in the config file or returned by the API

## How it works

```
                  ┌───────────────────────── okb ─────────────────────────┐
 S3 / MinIO ────▶ │ Ingestion   fetch → parse → chunk → embed → upsert ───┼──▶ ┌────────────┐
                  │                                                       │    │ Vector DB  │
 AWS SDK ───────▶ │ Retrieve    embed query → search → rerank → results ◀─┼─── │ (pgvector) │
                  │                                                       │    └────────────┘
 Web UI ────────▶ │ Control plane API                                     │
                  └───────────────────────────┬───────────────────────────┘
                                              ▼
                                      ┌───────────────┐
                                      │    App DB     │  knowledge bases, data sources,
                                      │  (Postgres)   │  documents, ingestion jobs
                                      └───────────────┘
```

- A **knowledge base** owns one index in a vector store and is bound to one embedding model for its whole life.
- A **data source** belongs to a knowledge base and says where documents come from and how to parse and chunk them.
- **Chunks live only in the vector database.** The app database holds configuration and state, never document content.
- Chunk ids are derived deterministically from the document, its version and the processing config, so retrying ingestion never duplicates data.
- **The data source is the source of truth.** After a sync, the vector store holds chunks of exactly the files under the data source's bucket and prefix that okb could index: a file deleted from S3, or one that cannot be indexed (unsupported, too large, failed), has no chunks. An empty prefix therefore empties the data source.
- A sync scans the whole prefix first, then deletes what left it, then indexes only what changed: files that are new or modified (by S3 ETag). A modified file's old chunks are deleted before it is indexed again, so searches miss it meanwhile. Running a sync again changes nothing.
- A data source covers one bucket and at most one prefix, and the data sources of a knowledge base cannot overlap. Its parsing and chunking configuration is fixed when it is created; to change it, delete the data source and create a new one.
- Deleting a data source runs in the background: it removes its chunks (unless its deletion policy is `RETAIN`), then its jobs and document list. It is refused while a sync of it runs.
- A sync runs in the background as durable [DBOS](https://github.com/dbos-inc/dbos-transact-py) workflows, which keep their state in the app database (in a `dbos` schema created at startup). Documents wait in a queue and are indexed several at a time (`[ingestion] concurrent_documents`, 8 by default). If the server stops mid-sync, the job resumes where it left off at the next start; if the server was upgraded in between, the job fails instead, and you start it again. A running sync can be stopped: it finishes the documents in progress first.
- For now, run one server per app database: a second one would not resume the first one's syncs.

## Getting started

### Prerequisites

- [uv](https://docs.astral.sh/uv/) (it installs Python 3.14 if needed)
- [Node.js](https://nodejs.org/) 24 and [pnpm](https://pnpm.io/)
- Docker with the Compose plugin

### Run from source

```sh
git clone https://github.com/edmlovers/open-knowledge-base.git
cd open-knowledge-base

# App database, vector database (pgvector) and MinIO
docker compose up -d

cp .env.example .env
cp okb.example.toml okb.toml

# Validate the configuration, create the app database schema, start the server
make install
uv run okb check-config
uv run okb migrate                      # run again after each upgrade
uv run okb serve                        # http://127.0.0.1:8080/healthz

# Before creating a knowledge base, create its table in the vector store
uv run okb vector-table sql --table docs --embedding-model local-nomic          # print the SQL
uv run okb vector-table sql --table docs --embedding-model local-nomic --apply  # or run it

# In another terminal: the web UI, proxying API calls to the server
cd ui && pnpm install && pnpm dev       # http://127.0.0.1:5173
```

## Configuration

The config file is where the operator decides **which options exist**. When users create a knowledge base, they pick from this catalog in the UI.

```toml
version = 1

[server]
bind = "127.0.0.1:8080"

[ingestion]
concurrent_documents = 8                # documents indexed at once, across all syncs

[app_db]
url_env = "APP_DATABASE_URL"            # name of the env var, never the value

[providers.openai]
kind = "openai_compatible"
base_url = "https://api.openai.com/v1"
api_key_env = "OPENAI_API_KEY"

[[embedding_models]]
id = "openai-small"                     # stable id that knowledge bases reference
provider = "openai"
model = "text-embedding-3-small"
dimensions = 1536

[vector_stores.main]
kind = "pgvector"
url_env = "VECTOR_DATABASE_URL"

[s3_connections.minio]                  # data sources read their bucket through one of these
endpoint_url = "http://127.0.0.1:9000"  # omit for AWS S3
access_key_id_env = "MINIO_ACCESS_KEY_ID"
secret_access_key_env = "MINIO_SECRET_ACCESS_KEY"
display_name = "Local MinIO"
```

`dimensions` is the length of the vectors the model returns; okb checks it when a knowledge base is created. Models that can shorten their vectors (OpenAI `text-embedding-3`, Gemini, Cohere v4, Voyage, Jina, Qwen3) return a smaller size when the entry sets `request_dimensions = true`. Models that need an instruction before queries or documents (nomic, e5, Qwen3) take `query_prefix` and `document_prefix`.

An S3 connection without key variables uses botocore's default chain (profiles, instance roles); `region`, `ca_bundle` and `session_token_env` (for temporary keys) are optional. Users pick a connection by its id and display name, and never see its endpoint or keys.

See [`okb.example.toml`](okb.example.toml) for a complete example with Ollama, Cohere and reranking.

### Vector tables

Like Bedrock with its own vector stores, Open Knowledge Base never creates or drops tables in your vector database. Each knowledge base uses one table that you create beforehand and name when you create the knowledge base (`table` or `schema.table`). `okb vector-table sql` prints the recommended schema for a model, so a DBA can review it, and `--apply` runs it.

A table needs the four mapped columns (primary key, `vector(n)` sized to the model, `text`, `jsonb` metadata), whose names you choose in the field mapping, plus fixed bookkeeping columns: `document_id`, `data_source_id`, `document_version`, `source_uri` and `text_search`. `text_search` must be a `tsvector` generated from the text column, since keyword search reads it. okb ranks by cosine distance, so the vector needs an HNSW or IVFFlat index with `vector_cosine_ops`. Creating a knowledge base checks all of this and explains what is missing. The table is recorded under its full name (`public.docs` for `docs`), and one table serves one knowledge base.

### Immutable model entries

An embedding model entry used by a knowledge base is **immutable**. Changing its `model` or `dimensions`, or removing it, would make the stored vectors meaningless, so the server refuses to start and names each changed entry and the knowledge bases using it. Other fields do not block startup, but some still change the vectors: a new `query_prefix` or `document_prefix`, or turning off `request_dimensions`, makes new embeddings differ from the stored ones, so avoid those edits on an entry in use too. `okb check-config` runs the same check when it can reach the app database, so you can test an edit before restarting. To move to a new model, add an entry with a new id and create a new knowledge base.

## Bedrock compatibility

| API | Status |
|---|---|
| `Retrieve` | Semantic and hybrid search (`overrideSearchType`) with metadata filters; reranking planned for v1. The keyword side of hybrid search parses the query with the config of the table's `text_search` column and leaves out English stopwords |
| `IngestKnowledgeBaseDocuments` / `DeleteKnowledgeBaseDocuments` / `GetKnowledgeBaseDocuments` | Planned for v1 (S3 locations) |
| `StartIngestionJob` / `StopIngestionJob` / `GetIngestionJob` / `ListIngestionJobs` equivalents | In the control-plane API |
| `RetrieveAndGenerate` (+ streaming) | Later |
| Control plane (`CreateKnowledgeBase`, IAM, ARNs) | Not planned: Open Knowledge Base has its own REST API |

Point the AWS SDK at the server; nothing else changes. Requests are not authenticated, so any credentials do:

```python
import boto3

client = boto3.client(
    "bedrock-agent-runtime",
    endpoint_url="http://127.0.0.1:8080",
    region_name="us-east-1",
    aws_access_key_id="unused",
    aws_secret_access_key="unused",
)
response = client.retrieve(
    knowledgeBaseId="<knowledge base id from the UI>",
    retrievalQuery={"text": "How do I rotate the keys?"},
    retrievalConfiguration={"vectorSearchConfiguration": {"numberOfResults": 5}},
)
for result in response["retrievalResults"]:
    print(result["score"], result["location"]["s3Location"]["uri"])
```

Scores are cosine similarities mapped to 0–1, as OpenSearch (Bedrock's default store) computes them. Request fields okb does not support yet are refused with a `ValidationException` rather than ignored.

To filter on metadata, put a `<file>.metadata.json` next to a document, as for Bedrock: `{"metadataAttributes": {"team": "search", "year": 2024}}` (strings, numbers, booleans or lists of strings, up to 10 KiB). A sync attaches the attributes to every chunk of the document, and re-indexes the document when the file changes. `vectorSearchConfiguration.filter` then takes Bedrock's `RetrievalFilter`, with every operator: `equals`, `notEquals`, `greaterThan(OrEquals)`, `lessThan(OrEquals)`, `in`, `notIn`, `startsWith`, `stringContains`, `listContains`, `andAll` and `orAll`. On pgvector, filtered searches use pgvector 0.8's iterative index scans, so they return `numberOfResults` chunks even when few chunks match; a filter matching very few chunks of a large table can still return fewer, once a scan reaches pgvector's limit (`hnsw.max_scan_tuples`). With an older pgvector, filtered searches often return fewer.

## Roadmap

After the first release, in rough order of priority:

- Authentication (API keys, SigV4 for AWS SDK clients) and multi-tenancy
- `RetrieveAndGenerate` with citations and streaming
- Ingestion that scales across replicas
- Hierarchical and semantic chunking
- External and LLM-based parsers, OCR
- More vector stores (Qdrant, OpenSearch) and data sources (local files, web crawler, Confluence, SharePoint)
- Metrics, tracing and production deployment guides

## Project layout

```
src/okb/
  core/                 domain types, errors and ports (Protocols); no I/O, no framework
  config.py             the config file (catalog of models, stores and S3 connections)
  control_plane/        one package per feature:
    catalog/              service.py (use cases)  http.py (FastAPI routes and schemas)
    knowledge_bases/      service.py  http.py  postgres.py (app database repository)
    data_sources/         service.py  http.py  postgres.py
    ingestion_jobs/       service.py  http.py  postgres.py
    documents/            service.py  http.py  postgres.py
    app_db.py             app database connection and migrations (migrations/*.sql)
  query/                retrieval: hybrid search, reranking, filters
  ingest/               ingestion: chunkers, pipeline steps, the DBOS sync workflow
  adapters/             implementations of the ports
    providers/            embedding and rerank providers
    vector_stores/        pgvector
    sources/              S3
    parsers/              built-in document parsers
  server/               composition root: builds adapters, wires services, serves HTTP
  cli.py                the `okb` command
tests/                  mirrors src/okb
ui/                     web UI (Vue 3, Naive UI)
  src/features/<name>/  one folder per feature: api, components, pages, rules, routes
  src/shared/           the typed API client generated from ui/openapi.json
```

Dependencies point inwards, and [import-linter](https://import-linter.readthedocs.io/) enforces it on every run:

```
cli  →  server  →  control_plane | query | ingest | adapters  →  config  →  core
```

- `core` knows nothing about HTTP, databases or vendors. Services in `control_plane` and `query` depend on its ports, never on an adapter or on FastAPI.
- Features and adapters do not import each other. Only `server` instantiates adapters and passes them to services.
- A new provider, vector store, data source or parser is a new module under `adapters/`, registered in `server`; the core does not change.

## Contributing

Contributions are welcome once the core lands. Until then, issues with questions, use cases and feedback on the design are the most helpful.

Set up once, which also installs the pre-commit hooks:

```sh
make install
```

Before opening a pull request:

```sh
make check            # ruff, mypy --strict, import-linter, deptry, pytest with coverage (needs Docker)
cd ui && pnpm build
```

`make fmt` formats and auto-fixes. After changing the control-plane API, run `make openapi` to regenerate `ui/openapi.json`; a test fails while it is out of date.

## License

Licensed under the [Apache License, Version 2.0](LICENSE).

Open Knowledge Base is an independent project. It is not affiliated with, endorsed by, or sponsored by Amazon Web Services. Amazon Bedrock and AWS are trademarks of Amazon.com, Inc. or its affiliates.
