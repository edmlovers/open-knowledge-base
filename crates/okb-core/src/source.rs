//! Where documents come from (S3 in v1).

use async_trait::async_trait;
use bytes::Bytes;
use serde_json::{Map, Value};

use crate::Result;

/// An object listed by a source, without its content.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SourceObject {
    /// e.g. `s3://bucket/key`.
    pub uri: String,
    /// Changes whenever the content changes (S3 ETag).
    pub version: String,
    pub size: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ListPage {
    pub objects: Vec<SourceObject>,
    /// Pass back to [`DocumentSource::list`] to get the next page.
    pub next_cursor: Option<String>,
}

#[derive(Debug, Clone)]
pub struct FetchedObject {
    pub uri: String,
    pub version: String,
    pub content_type: Option<String>,
    pub bytes: Bytes,
}

#[async_trait]
pub trait DocumentSource: Send + Sync {
    /// Lists documents one page at a time. Sidecar `*.metadata.json` files
    /// are not returned as documents.
    async fn list(&self, cursor: Option<String>) -> Result<ListPage>;

    async fn fetch(&self, uri: &str) -> Result<FetchedObject>;

    /// Reads the Bedrock-style sidecar (`<uri>.metadata.json`) and returns its
    /// `metadataAttributes`, if the sidecar exists.
    async fn fetch_metadata(&self, uri: &str) -> Result<Option<Map<String, Value>>>;
}
