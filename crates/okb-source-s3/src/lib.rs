//! `DocumentSource` over S3 and S3-compatible services (MinIO, R2).
//!
//! Lists by prefix page by page, uses the ETag as the document version and
//! reads Bedrock-style `<key>.metadata.json` sidecars.
