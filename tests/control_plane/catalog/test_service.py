import pytest

from okb.config import AppConfig
from okb.control_plane.catalog.service import (
    CatalogService,
    EmbeddingModelOption,
    RerankModelOption,
    VectorStoreOption,
)
from okb.core.errors import ConfigError
from okb.core.vector import VectorStoreCapabilities

CAPS = VectorStoreCapabilities(hybrid_search=False, filter_ops=frozenset())


@pytest.fixture
def service(example_toml: str) -> CatalogService:
    return CatalogService(AppConfig.from_toml_str(example_toml), {"pgvector": CAPS})


def test_lists_options_in_config_order(service: CatalogService) -> None:
    assert [m.id for m in service.embedding_models()] == [
        "openai-small",
        "local-nomic",
        "cohere-embed-v4",
    ]
    assert service.rerank_models() == [
        RerankModelOption(id="cohere-rerank", display_name="Cohere rerank 3.5")
    ]


def test_vector_stores_carry_injected_capabilities(service: CatalogService) -> None:
    assert service.vector_stores() == [
        VectorStoreOption(
            id="main", display_name="Main pgvector", kind="pgvector", capabilities=CAPS
        )
    ]


def test_display_name_falls_back_to_id() -> None:
    config = AppConfig.from_dict(
        {
            "version": 1,
            "app_db": {"url_env": "APP_DATABASE_URL"},
            "providers": {"p": {"kind": "openai_compatible", "base_url": "http://x/v1"}},
            "embedding_models": [{"id": "plain", "provider": "p", "model": "m", "dimensions": 8}],
            "rerank_models": [{"id": "r", "provider": "p", "model": "m"}],
            "vector_stores": {"vs": {"kind": "pgvector", "url_env": "VECTOR_DATABASE_URL"}},
        }
    )
    service = CatalogService(config, {"pgvector": CAPS})
    assert service.embedding_models() == [
        EmbeddingModelOption(id="plain", display_name="plain", dimensions=8)
    ]
    assert service.rerank_models()[0].display_name == "r"
    assert service.vector_stores()[0].display_name == "vs"


def test_refuses_a_store_kind_without_adapter(example_toml: str) -> None:
    with pytest.raises(ConfigError, match="no adapter for vector store kind"):
        CatalogService(AppConfig.from_toml_str(example_toml), {})
