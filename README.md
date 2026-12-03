# open-knowledge-base

An open-source, self-hosted knowledge base service in Rust, in the spirit of
AWS Bedrock Knowledge Bases: point it at documents in S3, it parses, chunks,
embeds and indexes them, and serves a Bedrock-compatible `Retrieve` API with
hybrid search, metadata filters and reranking.

> Status: early development. Nothing works end to end yet.

## Layout

```
crates/
  okb-core              domain types and extension traits (providers, vector stores,
                        data sources, parsers, chunkers)
  okb-providers         embedding / rerank adapters (OpenAI-compatible, Cohere)
  okb-vector-pgvector   pgvector vector store
  okb-source-s3         S3 data source
  okb-parsers           built-in document parsers
  okb-ingest            ingestion pipeline
  okb-query             Retrieve: hybrid search (RRF), reranking, filters
  okb-server            HTTP server: control plane, Bedrock-compatible data plane, UI
  okb-cli               the `okb` binary
ui/                     web UI (Vue 3, Naive UI)
okb.example.toml        example configuration
```

## Development

Requirements: Rust (stable), Node 24 with pnpm, Docker.

```sh
docker compose up -d                 # app Postgres, vector Postgres (pgvector), MinIO
cp .env.example .env
cp okb.example.toml okb.toml

cargo run -p okb-cli -- check-config
cargo run -p okb-cli -- serve        # http://127.0.0.1:8080/healthz

cd ui && pnpm install && pnpm dev    # proxies API calls to the server
```

## License

Apache-2.0
