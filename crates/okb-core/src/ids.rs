//! Strongly typed identifiers.
//!
//! Entity ids are UUIDv7 (time-ordered). Chunk ids are deterministic so that
//! re-running ingestion upserts the same rows instead of duplicating them.

use std::fmt;

use serde::{Deserialize, Serialize};
use uuid::Uuid;

macro_rules! uuid_id {
    ($(#[$meta:meta])* $name:ident) => {
        $(#[$meta])*
        #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
        #[serde(transparent)]
        pub struct $name(pub Uuid);

        impl $name {
            pub fn new() -> Self {
                Self(Uuid::now_v7())
            }
        }

        impl Default for $name {
            fn default() -> Self {
                Self::new()
            }
        }

        impl fmt::Display for $name {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                self.0.fmt(f)
            }
        }
    };
}

uuid_id!(
    /// A knowledge base.
    KnowledgeBaseId
);
uuid_id!(
    /// A data source inside a knowledge base.
    DataSourceId
);
uuid_id!(
    /// A document tracked from a data source.
    DocumentId
);
uuid_id!(
    /// One sync run of a data source.
    IngestionJobId
);

/// Deterministic chunk id.
///
/// `hash(kb_id, doc_id, doc_version, config_hash, chunk_index)`: the same
/// document version, processed with the same config, always yields the same
/// ids. The app database and the vector store share no transaction, so
/// idempotent writes are what make retrying a failed ingestion safe.
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(transparent)]
pub struct ChunkId(pub String);

impl ChunkId {
    pub fn derive(
        kb_id: KnowledgeBaseId,
        doc_id: DocumentId,
        doc_version: &str,
        config_hash: &str,
        chunk_index: u32,
    ) -> Self {
        let mut hasher = blake3::Hasher::new();
        // Length-prefix every field so different splits never collide.
        for field in [
            kb_id.0.as_bytes().as_slice(),
            doc_id.0.as_bytes().as_slice(),
            doc_version.as_bytes(),
            config_hash.as_bytes(),
            &chunk_index.to_le_bytes(),
        ] {
            hasher.update(&(field.len() as u64).to_le_bytes());
            hasher.update(field);
        }
        // 128 bits is plenty and keeps ids short.
        Self(hasher.finalize().to_hex()[..32].to_string())
    }
}

impl fmt::Display for ChunkId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chunk_id_is_deterministic() {
        let kb = KnowledgeBaseId::new();
        let doc = DocumentId::new();
        assert_eq!(
            ChunkId::derive(kb, doc, "etag-1", "cfg", 3),
            ChunkId::derive(kb, doc, "etag-1", "cfg", 3)
        );
    }

    #[test]
    fn chunk_id_changes_with_each_input() {
        let kb = KnowledgeBaseId::new();
        let doc = DocumentId::new();
        let base = ChunkId::derive(kb, doc, "v1", "cfg", 0);
        assert_ne!(base, ChunkId::derive(kb, doc, "v2", "cfg", 0));
        assert_ne!(base, ChunkId::derive(kb, doc, "v1", "cfg2", 0));
        assert_ne!(base, ChunkId::derive(kb, doc, "v1", "cfg", 1));
        assert_ne!(base, ChunkId::derive(kb, DocumentId::new(), "v1", "cfg", 0));
    }

    #[test]
    fn chunk_id_fields_do_not_run_together() {
        let kb = KnowledgeBaseId::new();
        let doc = DocumentId::new();
        assert_ne!(
            ChunkId::derive(kb, doc, "ab", "c", 0),
            ChunkId::derive(kb, doc, "a", "bc", 0)
        );
    }
}
