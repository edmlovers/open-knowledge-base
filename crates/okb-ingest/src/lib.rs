//! The ingestion pipeline:
//!
//! ```text
//! fetch -> parse -> chunk -> embed (batched) -> upsert -> commit state -> delete old version
//! ```
//!
//! Each step is a separate idempotent function so a durable workflow engine
//! can drive them later. The new version's chunks are written before the
//! document is marked indexed, and old versions are deleted last, so a crash
//! never leaves a document without chunks.
