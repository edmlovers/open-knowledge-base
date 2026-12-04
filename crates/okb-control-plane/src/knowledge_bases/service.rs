use std::sync::Arc;

use okb_core::embedding::{EmbeddingProvider, InputType};
use okb_core::ids::KnowledgeBaseId;
use okb_core::model::{
    EmbeddingSnapshot, FieldMapping, KnowledgeBase, KnowledgeBaseStatus, StorageConfiguration,
};
use okb_core::vector::{IndexRef, IndexSpec, SearchType};
use okb_core::{Error, Result};

use chrono::SubsecRound;
use okb_core::repository::KnowledgeBaseRepository;

use crate::catalog::Catalog;
use crate::clock::Clock;

/// Embedded once at creation to confirm the model returns vectors of the
/// declared size.
const DIMENSION_PROBE: &str = "okb dimension check";

/// What creating a knowledge base takes.
#[derive(Debug, Clone)]
pub struct CreateKnowledgeBase {
    pub name: String,
    pub description: Option<String>,
    /// A catalog id.
    pub embedding_model_id: String,
    /// A catalog id.
    pub vector_store_id: String,
    /// A table the user created in that store.
    pub table_name: String,
    pub field_mapping: FieldMapping,
    /// `SEMANTIC` when not given.
    pub default_search_type: Option<SearchType>,
}

/// The knowledge base use cases.
#[derive(Clone)]
pub struct KnowledgeBases {
    catalog: Arc<Catalog>,
    repository: Arc<dyn KnowledgeBaseRepository>,
    clock: Arc<dyn Clock>,
}

impl KnowledgeBases {
    pub fn new(
        catalog: Arc<Catalog>,
        repository: Arc<dyn KnowledgeBaseRepository>,
        clock: Arc<dyn Clock>,
    ) -> Self {
        Self {
            catalog,
            repository,
            clock,
        }
    }

    /// Checks the request, the table and the embedding model, then stores
    /// the knowledge base, already `ACTIVE`.
    ///
    /// Nothing is created in the vector store and the record is the only
    /// write, so a call abandoned at any point leaves either nothing or a
    /// complete knowledge base.
    pub async fn create(&self, request: CreateKnowledgeBase) -> Result<KnowledgeBase> {
        KnowledgeBase::validate_name(&request.name)?;
        let description = request.description.filter(|d| !d.trim().is_empty());
        if let Some(d) = &description {
            KnowledgeBase::validate_description(d)?;
        }

        let model_id = request.embedding_model_id;
        let model = self
            .catalog
            .embedding_model(&model_id)
            .ok_or_else(|| Error::InvalidInput(format!("unknown embedding model {model_id:?}")))?;
        let embedder = model.provider.as_deref().ok_or_else(|| {
            Error::Unsupported(format!(
                "embedding model {model_id:?} uses a provider this server cannot call yet"
            ))
        })?;

        let store_id = request.vector_store_id;
        let store = self
            .catalog
            .vector_store(&store_id)
            .ok_or_else(|| Error::InvalidInput(format!("unknown vector store {store_id:?}")))?;

        let search_type = request.default_search_type.unwrap_or_default();
        if search_type == SearchType::Hybrid && !store.store.capabilities().hybrid_search {
            return Err(Error::InvalidInput(format!(
                "vector store {store_id:?} does not support hybrid search"
            )));
        }

        let id = KnowledgeBaseId::new();
        let mut storage = StorageConfiguration {
            vector_store_id: store_id,
            index_name: request.table_name,
            field_mapping: request.field_mapping,
        };
        // Store the canonical name, so two spellings of one table collide.
        storage.index_name = store
            .store
            .check_index(&IndexSpec {
                index: IndexRef {
                    knowledge_base_id: id,
                    index_name: storage.index_name.clone(),
                    field_mapping: storage.field_mapping.clone(),
                },
                dimensions: model.dimensions,
            })
            .await?;
        check_dimensions(embedder, &model_id, model.dimensions).await?;

        // The app database keeps microseconds; match it so what create
        // returns equals what a later get reads.
        let now = self.clock.now().trunc_subsecs(6);
        let kb = KnowledgeBase {
            id,
            name: request.name,
            description,
            embedding: EmbeddingSnapshot {
                model_id,
                model: model.model.clone(),
                dimensions: model.dimensions,
            },
            storage,
            default_search_type: search_type,
            status: KnowledgeBaseStatus::Active,
            created_at: now,
            updated_at: now,
        };
        self.repository.insert(&kb).await?;
        tracing::info!(%id, name = kb.name, table = kb.storage.index_name, "knowledge base created");
        Ok(kb)
    }

    /// Newest first.
    pub async fn list(&self) -> Result<Vec<KnowledgeBase>> {
        self.repository.list().await
    }

    pub async fn get(&self, id: KnowledgeBaseId) -> Result<KnowledgeBase> {
        self.repository
            .get(id)
            .await?
            .ok_or_else(|| Error::NotFound(format!("knowledge base {id}")))
    }
}

async fn check_dimensions(
    embedder: &dyn EmbeddingProvider,
    model_id: &str,
    declared: u32,
) -> Result<()> {
    let vectors = embedder
        .embed(InputType::Document, &[DIMENSION_PROBE.to_owned()])
        .await?;
    let got = vectors.first().map(Vec::len);
    if got == Some(declared as usize) {
        return Ok(());
    }
    let got = got.map_or_else(
        || "no vector".to_owned(),
        |n| format!("vectors of {n} dimensions"),
    );
    Err(Error::InvalidInput(format!(
        "embedding model {model_id:?} returned {got}, but the catalog declares {declared}; \
         ask the admin to fix the model entry in the config file"
    )))
}

/// The rules, with every port faked: no database, no network.
#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::sync::Mutex;

    use async_trait::async_trait;
    use chrono::{DateTime, TimeZone, Utc};
    use okb_core::config::AppConfig;
    use okb_core::ids::DataSourceId;
    use okb_core::vector::{
        ChunkRecord, DeleteSelector, ScoredChunk, StoredDocumentVersion, VectorQuery, VectorStore,
        VectorStoreCapabilities,
    };

    use super::*;

    const CONFIG: &str = r#"
        version = 1
        [app_db]
        url_env = "APP_DATABASE_URL"
        [providers.p]
        kind = "openai_compatible"
        base_url = "http://localhost:1/v1"
        [[embedding_models]]
        id = "small"
        provider = "p"
        model = "m-small"
        dimensions = 8
        [[embedding_models]]
        id = "misdeclared"
        provider = "p"
        model = "m"
        dimensions = 16
        [[embedding_models]]
        id = "uncallable"
        provider = "p"
        model = "m"
        dimensions = 8
        [vector_stores.main]
        kind = "pgvector"
        url_env = "VECTOR_DATABASE_URL"
        [vector_stores.plain]
        kind = "pgvector"
        url_env = "VECTOR_DATABASE_URL"
    "#;

    fn noon() -> DateTime<Utc> {
        Utc.with_ymd_and_hms(2026, 12, 4, 12, 0, 0)
            .single()
            .expect("time")
    }

    /// Noon and some nanoseconds the app database cannot keep.
    struct FixedClock;
    impl Clock for FixedClock {
        fn now(&self) -> DateTime<Utc> {
            noon() + chrono::Duration::nanoseconds(123_456_789)
        }
    }

    /// Always returns vectors of 8 dimensions.
    struct Embedder;
    #[async_trait]
    impl EmbeddingProvider for Embedder {
        async fn embed(&self, _: InputType, texts: &[String]) -> Result<Vec<Vec<f32>>> {
            Ok(texts.iter().map(|_| vec![0.0; 8]).collect())
        }
    }

    /// Accepts the table `docs` only, under its canonical name.
    struct Store(VectorStoreCapabilities);
    #[async_trait]
    impl VectorStore for Store {
        fn capabilities(&self) -> &VectorStoreCapabilities {
            &self.0
        }
        async fn check_index(&self, spec: &IndexSpec) -> Result<String> {
            if spec.index.index_name == "docs" {
                Ok("public.docs".into())
            } else {
                Err(Error::InvalidInput("no such table".into()))
            }
        }
        async fn upsert(&self, _: &IndexRef, _: &[ChunkRecord]) -> Result<()> {
            unreachable!()
        }
        async fn delete(&self, _: &IndexRef, _: &DeleteSelector) -> Result<u64> {
            unreachable!()
        }
        async fn query(&self, _: &IndexRef, _: &VectorQuery) -> Result<Vec<ScoredChunk>> {
            unreachable!()
        }
        async fn document_versions(
            &self,
            _: &IndexRef,
            _: DataSourceId,
        ) -> Result<Vec<StoredDocumentVersion>> {
            unreachable!()
        }
    }

    #[derive(Default)]
    struct Repository(Mutex<Vec<KnowledgeBase>>);
    #[async_trait]
    impl KnowledgeBaseRepository for Repository {
        async fn insert(&self, kb: &KnowledgeBase) -> Result<()> {
            let mut all = self.0.lock().expect("lock");
            if all.iter().any(|k| k.name == kb.name) {
                return Err(Error::Conflict("name taken".into()));
            }
            all.push(kb.clone());
            Ok(())
        }
        async fn list(&self) -> Result<Vec<KnowledgeBase>> {
            Ok(self.0.lock().expect("lock").iter().rev().cloned().collect())
        }
        async fn get(&self, id: KnowledgeBaseId) -> Result<Option<KnowledgeBase>> {
            Ok(self
                .0
                .lock()
                .expect("lock")
                .iter()
                .find(|k| k.id == id)
                .cloned())
        }
    }

    fn service() -> (KnowledgeBases, Arc<Repository>) {
        let config = AppConfig::from_toml_str(CONFIG).expect("config");
        let embedder: Arc<dyn EmbeddingProvider> = Arc::new(Embedder);
        let embedders = BTreeMap::from([
            ("small".to_owned(), embedder.clone()),
            ("misdeclared".to_owned(), embedder),
        ]);
        let store = |hybrid_search| -> Arc<dyn VectorStore> {
            Arc::new(Store(VectorStoreCapabilities {
                hybrid_search,
                filter_ops: Default::default(),
            }))
        };
        let stores = BTreeMap::from([
            ("main".to_owned(), store(true)),
            ("plain".to_owned(), store(false)),
        ]);
        let catalog = Catalog::new(&config, embedders, stores).expect("catalog");
        let repository = Arc::new(Repository::default());
        let service =
            KnowledgeBases::new(Arc::new(catalog), repository.clone(), Arc::new(FixedClock));
        (service, repository)
    }

    fn request() -> CreateKnowledgeBase {
        CreateKnowledgeBase {
            name: "docs-kb".into(),
            description: Some("Product docs".into()),
            embedding_model_id: "small".into(),
            vector_store_id: "main".into(),
            table_name: "docs".into(),
            field_mapping: FieldMapping::default(),
            default_search_type: None,
        }
    }

    fn invalid(result: Result<KnowledgeBase>) -> String {
        match result {
            Err(Error::InvalidInput(m)) => m,
            other => panic!("expected InvalidInput, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn creates_an_active_knowledge_base_and_stores_it() {
        let (service, repository) = service();
        let kb = service.create(request()).await.expect("create");

        assert_eq!(kb.status, KnowledgeBaseStatus::Active);
        assert_eq!(kb.default_search_type, SearchType::Semantic);
        assert_eq!(kb.embedding.model, "m-small");
        assert_eq!(kb.embedding.dimensions, 8);
        assert_eq!(kb.storage.index_name, "public.docs");
        let micros = noon() + chrono::Duration::microseconds(123_456);
        assert_eq!((kb.created_at, kb.updated_at), (micros, micros));
        assert_eq!(repository.0.lock().expect("lock").len(), 1);
        assert_eq!(service.get(kb.id).await.expect("get").name, "docs-kb");
    }

    #[tokio::test]
    async fn drops_a_blank_description() {
        let (service, _) = service();
        let mut r = request();
        r.description = Some("  ".into());
        assert_eq!(service.create(r).await.expect("create").description, None);
    }

    #[tokio::test]
    async fn rejects_bad_requests_before_storing_anything() {
        let (service, repository) = service();
        type Change = fn(&mut CreateKnowledgeBase);
        let cases: [(&str, Change); 6] = [
            ("name", |r| r.name = "bad name".into()),
            ("description", |r| r.description = Some("x".repeat(201))),
            ("unknown embedding model", |r| {
                r.embedding_model_id = "nope".into()
            }),
            ("unknown vector store", |r| {
                r.vector_store_id = "nope".into()
            }),
            ("hybrid", |r| {
                r.vector_store_id = "plain".into();
                r.default_search_type = Some(SearchType::Hybrid);
            }),
            ("no such table", |r| r.table_name = "other".into()),
        ];
        for (expected, change) in cases {
            let mut r = request();
            change(&mut r);
            let m = invalid(service.create(r).await);
            assert!(m.contains(expected), "{expected}: {m}");
        }
        assert!(repository.0.lock().expect("lock").is_empty());
    }

    #[tokio::test]
    async fn rejects_a_model_the_server_cannot_call() {
        let (service, _) = service();
        let mut r = request();
        r.embedding_model_id = "uncallable".into();
        assert!(matches!(
            service.create(r).await,
            Err(Error::Unsupported(_))
        ));
    }

    #[tokio::test]
    async fn rejects_a_model_that_returns_another_size() {
        let (service, _) = service();
        let mut r = request();
        r.embedding_model_id = "misdeclared".into();
        let m = invalid(service.create(r).await);
        assert!(
            m.contains("8 dimensions") && m.contains("declares 16"),
            "{m}"
        );
    }

    #[tokio::test]
    async fn a_missing_knowledge_base_is_not_found() {
        let (service, _) = service();
        let err = service.get(KnowledgeBaseId::new()).await.unwrap_err();
        assert!(matches!(err, Error::NotFound(_)), "{err}");
    }
}
