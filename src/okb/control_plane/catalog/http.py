"""HTTP routes of the catalog, under `/v1`."""

from typing import Annotated

from fastapi import APIRouter, Depends, Request
from pydantic import Field

from okb.control_plane.catalog.service import CatalogService
from okb.core.schema import ApiOutput

TAG = "catalog"

router = APIRouter(tags=[TAG])


class EmbeddingModel(ApiOutput):
    id: str
    display_name: str
    dimensions: int = Field(ge=0)


class RerankModel(ApiOutput):
    id: str
    display_name: str


class VectorStoreCapabilities(ApiOutput):
    hybrid_search: bool = Field(description="Whether the store can serve `HYBRID` searches.")


class VectorStore(ApiOutput):
    id: str
    display_name: str
    kind: str = Field(description="The kind of store, such as `pgvector`.")
    capabilities: VectorStoreCapabilities


class S3Connection(ApiOutput):
    id: str
    display_name: str


class S3ConnectionList(ApiOutput):
    items: list[S3Connection]


class EmbeddingModelList(ApiOutput):
    items: list[EmbeddingModel]


class RerankModelList(ApiOutput):
    items: list[RerankModel]


class VectorStoreList(ApiOutput):
    items: list[VectorStore]


def _service(request: Request) -> CatalogService:
    service: CatalogService = request.app.state.catalog
    return service


Service = Annotated[CatalogService, Depends(_service)]


@router.get(
    "/embedding-models",
    operation_id="listEmbeddingModels",
    summary="Lists the embedding models a knowledge base can use.",
    response_description="The declared embedding models",
)
def list_embedding_models(service: Service) -> EmbeddingModelList:
    return EmbeddingModelList(
        items=[
            EmbeddingModel(id=m.id, display_name=m.display_name, dimensions=m.dimensions)
            for m in service.embedding_models()
        ]
    )


@router.get(
    "/rerank-models",
    operation_id="listRerankModels",
    summary="Lists the rerank models a retrieval can use.",
    response_description="The declared rerank models",
)
def list_rerank_models(service: Service) -> RerankModelList:
    return RerankModelList(
        items=[RerankModel(id=m.id, display_name=m.display_name) for m in service.rerank_models()]
    )


@router.get(
    "/vector-stores",
    operation_id="listVectorStores",
    summary="Lists the vector stores a knowledge base can live in.",
    response_description="The declared vector stores",
)
def list_vector_stores(service: Service) -> VectorStoreList:
    return VectorStoreList(
        items=[
            VectorStore(
                id=s.id,
                display_name=s.display_name,
                kind=s.kind,
                capabilities=VectorStoreCapabilities(hybrid_search=s.capabilities.hybrid_search),
            )
            for s in service.vector_stores()
        ]
    )


@router.get(
    "/s3-connections",
    operation_id="listS3Connections",
    summary="Lists the S3 connections a data source can read from.",
    description="Only ids and names: endpoints and credentials stay in the config file.",
    response_description="The declared S3 connections",
)
def list_s3_connections(service: Service) -> S3ConnectionList:
    return S3ConnectionList(
        items=[S3Connection(id=c.id, display_name=c.display_name) for c in service.s3_connections()]
    )
