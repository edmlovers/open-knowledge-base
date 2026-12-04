"""Read-only catalog endpoints: the embedding models, rerank models and vector
stores the admin declared in the config file.

The response types are separate from the config types on purpose: they carry
only what a user needs to pick an option, never provider names, URLs, model
names or environment variable names.
"""

from typing import Annotated

from fastapi import APIRouter, Depends, Request
from pydantic import Field

from okb.core.config import AppConfig, PgvectorStoreConfig
from okb.core.schema import ApiModel
from okb.vector_stores import pgvector

TAG = "catalog"

router = APIRouter(tags=[TAG])


class EmbeddingModel(ApiModel):
    id: str
    display_name: str
    dimensions: int = Field(ge=0)


class RerankModel(ApiModel):
    id: str
    display_name: str


class VectorStoreCapabilities(ApiModel):
    hybrid_search: bool = Field(description="Whether the store can serve `HYBRID` searches.")


class VectorStore(ApiModel):
    id: str
    display_name: str
    kind: str = Field(description="The kind of store, such as `pgvector`.")
    capabilities: VectorStoreCapabilities


class EmbeddingModelList(ApiModel):
    items: list[EmbeddingModel]


class RerankModelList(ApiModel):
    items: list[RerankModel]


class VectorStoreList(ApiModel):
    items: list[VectorStore]


def _config(request: Request) -> AppConfig:
    config: AppConfig = request.app.state.config
    return config


ConfigDep = Annotated[AppConfig, Depends(_config)]


@router.get(
    "/embedding-models",
    operation_id="listEmbeddingModels",
    summary="Lists the embedding models a knowledge base can use.",
    response_description="The declared embedding models",
)
def list_embedding_models(config: ConfigDep) -> EmbeddingModelList:
    return EmbeddingModelList(
        items=[
            EmbeddingModel(
                id=m.id,
                display_name=m.display_name or m.id,
                dimensions=m.dimensions,
            )
            for m in config.embedding_models
        ]
    )


@router.get(
    "/rerank-models",
    operation_id="listRerankModels",
    summary="Lists the rerank models a retrieval can use.",
    response_description="The declared rerank models",
)
def list_rerank_models(config: ConfigDep) -> RerankModelList:
    return RerankModelList(
        items=[
            RerankModel(id=m.id, display_name=m.display_name or m.id) for m in config.rerank_models
        ]
    )


@router.get(
    "/vector-stores",
    operation_id="listVectorStores",
    summary="Lists the vector stores a knowledge base can live in.",
    response_description="The declared vector stores",
)
def list_vector_stores(config: ConfigDep) -> VectorStoreList:
    return VectorStoreList(
        items=[_vector_store(store_id, store) for store_id, store in config.vector_stores.items()]
    )


def _vector_store(store_id: str, store: PgvectorStoreConfig) -> VectorStore:
    match store:
        case PgvectorStoreConfig():
            return VectorStore(
                id=store_id,
                display_name=store.display_name or store_id,
                kind=store.kind,
                capabilities=VectorStoreCapabilities(
                    hybrid_search=pgvector.CAPABILITIES.hybrid_search
                ),
            )
