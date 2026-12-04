<h1 align="center">Open Knowledge Base</h1>

<p align="center">
  <strong>Self-hosted retrieval for RAG, written in Rust.</strong><br>
  Point it at your documents in S3, and it parses, chunks, embeds and indexes them,<br>
  then serves a <code>Retrieve</code> API compatible with Amazon Bedrock Knowledge Bases.
</p>

<p align="center">
  <a href="LICENSE"><img alt="License: Apache-2.0" src="https://img.shields.io/badge/license-Apache--2.0-blue.svg"></a>
  <img alt="Status: pre-alpha" src="https://img.shields.io/badge/status-pre--alpha-orange.svg">
  <img alt="Rust 1.85+" src="https://img.shields.io/badge/rust-1.85%2B-dea584.svg">
</p>

> [!WARNING]
> **Open Knowledge Base is in early development.** The architecture and extension points are in place, but ingestion and retrieval are not implemented yet. Nothing here is ready for production use. Star or watch the repository to follow progress.

---

## Why

Managed knowledge-base services make retrieval-augmented generation easy, but they tie your data, your embedding model and your vector database to one cloud. Open Knowledge Base gives you the same workflow on infrastructure you control:

- **Bring your own models.** Use any embedding or rerank provider: OpenAI, Cohere, or anything that speaks the OpenAI API, such as Ollama, vLLM or LM Studio.
- **Bring your own vector database.** Vector stores are pluggable; pgvector comes first.
- **Keep your client code.** The data plane follows the Bedrock Agent Runtime `Retrieve` API, so existing AWS SDK code works by changing only the endpoint.
- **Run it anywhere.** A single Rust binary with an embedded web UI, plus Postgres.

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

## Getting started

### Prerequisites

- [Rust](https://rustup.rs/) 1.85 or newer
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
cargo run -p okb-cli -- check-config
cargo run -p okb-cli -- migrate         # run again after each upgrade
cargo run -p okb-cli -- serve           # http://127.0.0.1:8080/healthz

# Before creating a knowledge base, create its table in the vector store
cargo run -p okb-cli -- vector-table sql --table docs --embedding-model local-nomic          # print the SQL
cargo run -p okb-cli -- vector-table sql --table docs --embedding-model local-nomic --apply  # or run it

# In another terminal: the web UI, proxying API calls to the server
cd ui && pnpm install && pnpm dev       # http://127.0.0.1:5173
```

## Configuration

The config file is where the operator decides **which options exist**. When users create a knowledge base, they pick from this catalog in the UI.

```toml
version = 1

[server]
bind = "127.0.0.1:8080"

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
```

See [`okb.example.toml`](okb.example.toml) for a complete example with Ollama, Cohere and reranking.

### Vector tables

Like Bedrock with its own vector stores, Open Knowledge Base never creates or drops tables in your vector database. Each knowledge base uses one table that you create beforehand and name when you create the knowledge base (`table` or `schema.table`). `okb vector-table sql` prints the recommended schema for a model, so a DBA can review it, and `--apply` runs it.

A table needs the four mapped columns (primary key, `vector(n)` sized to the model, `text`, `jsonb` metadata), whose names you choose in the field mapping, plus fixed bookkeeping columns: `document_id`, `data_source_id`, `document_version`, `source_uri` and `text_search`. `text_search` must be a `tsvector` generated from the text column, since keyword search reads it. okb ranks by cosine distance, so the vector needs an HNSW or IVFFlat index with `vector_cosine_ops`. Creating a knowledge base checks all of this and explains what is missing. The table is recorded under its full name (`public.docs` for `docs`), and one table serves one knowledge base.

### Immutable model entries

An embedding model entry used by a knowledge base is **immutable**. Changing its `model` or `dimensions`, or removing it, would make the stored vectors meaningless, so the server refuses to start. To move to a new model, add an entry with a new id and create a new knowledge base.

## Bedrock compatibility

| API | Status |
|---|---|
| `Retrieve` | Planned for v1 |
| `IngestKnowledgeBaseDocuments` / `DeleteKnowledgeBaseDocuments` / `GetKnowledgeBaseDocuments` | Planned for v1 (S3 locations) |
| `StartIngestionJob` / `StopIngestionJob` equivalents | Planned for v1, in the control-plane API |
| `RetrieveAndGenerate` (+ streaming) | Later |
| Control plane (`CreateKnowledgeBase`, IAM, ARNs) | Not planned: Open Knowledge Base has its own REST API |

## Roadmap

After the first release, in rough order of priority:

- Authentication (API keys, SigV4 for AWS SDK clients) and multi-tenancy
- `RetrieveAndGenerate` with citations and streaming
- Durable, resumable ingestion that scales across replicas
- Hierarchical and semantic chunking
- External and LLM-based parsers, OCR
- More vector stores (Qdrant, OpenSearch) and data sources (local files, web crawler, Confluence, SharePoint)
- Metrics, tracing and production deployment guides

## Project layout

```
crates/
  okb-core              domain types and the ports adapters implement
  okb-control-plane     knowledge bases, catalog: use cases, REST API, app database
  okb-providers         embedding and rerank providers
  okb-vector-pgvector   pgvector vector store
  okb-source-s3         S3 data source
  okb-parsers           built-in document parsers
  okb-ingest            ingestion pipeline
  okb-query             retrieval: hybrid search, reranking, filters
  okb-server            builds the adapters from the config and serves everything
  okb-cli               the `okb` binary
ui/                     web UI (Vue 3, Naive UI)
  src/features/<name>/  one folder per feature: api, pages, rules, routes
  src/shared/           the typed API client generated from ui/openapi.json
```

Each adapter is its own crate behind a trait in `okb-core`, so a new provider, vector store, data source or parser does not touch the core.

Dependencies point inwards. `okb-core` does no I/O. `okb-core` also holds the ports, including the repositories the app database implements, so the data plane can read knowledge bases without depending on the control plane. `okb-control-plane` is split per feature into use cases (`service.rs`) and the adapters around them (`http.rs` for REST, `postgres.rs` for the app database). Use cases know neither HTTP nor SQL and are unit-tested with fakes, without Docker; handlers go through use cases, never straight to storage. Only `okb-server` reads the config file and decides which adapter implements which port; it hands the control plane a ready catalog. `crates/okb-control-plane/tests/architecture.rs` checks these rules.

## Contributing

Contributions are welcome once the core lands. Until then, issues with questions, use cases and feedback on the design are the most helpful.

Before opening a pull request:

```sh
cargo fmt --all
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace                  # integration tests need Docker
cd ui && pnpm build
```

## License

Licensed under the [Apache License, Version 2.0](LICENSE).

Open Knowledge Base is an independent project. It is not affiliated with, endorsed by, or sponsored by Amazon Web Services. Amazon Bedrock and AWS are trademarks of Amazon.com, Inc. or its affiliates.
