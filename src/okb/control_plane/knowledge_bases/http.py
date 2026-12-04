"""HTTP routes of knowledge bases, under `/v1`.

The request is shaped after Bedrock's `CreateKnowledgeBase`, with catalog ids in
place of ARNs and no IAM.
"""

import uuid
from datetime import datetime
from http import HTTPStatus
from typing import Annotated

from fastapi import APIRouter, Depends, Path, Request
from pydantic import Field

from okb.control_plane.http import error_responses
from okb.control_plane.knowledge_bases.service import CreateKnowledgeBase, KnowledgeBaseService
from okb.core import model
from okb.core.errors import NotFoundError
from okb.core.ids import KnowledgeBaseId
from okb.core.model import KnowledgeBaseStatus, SearchType
from okb.core.schema import ApiModel, ApiOutput

TAG = "knowledge-bases"

router = APIRouter(tags=[TAG])


# ------------------------------------------------------------------ request --


class FieldMapping(ApiModel):
    """The table's columns for okb's fields, as in Bedrock's RDS field mapping."""

    primary_key_field: str = Field(
        default="id",
        description="Primary key, holding the chunk id (`text` or `uuid`).",
    )
    vector_field: str = Field(
        default="embedding", description="`vector(n)` with the model's dimensions."
    )
    text_field: str = Field(default="text", description="`text`, the chunk text.")
    metadata_field: str = Field(
        default="metadata", description="`jsonb`, the chunk metadata that filters run on."
    )


class CreateVectorKnowledgeBaseConfiguration(ApiModel):
    embedding_model_id: str = Field(description="An id from `GET /v1/embedding-models`.")


class CreateKnowledgeBaseConfiguration(ApiModel):
    vector_knowledge_base_configuration: CreateVectorKnowledgeBaseConfiguration


class CreateStorageConfiguration(ApiModel):
    vector_store_id: str = Field(description="An id from `GET /v1/vector-stores`.")
    table_name: str = Field(
        description="A table you created in that store, as `table` or `schema.table`. "
        "It must have the mapped columns, okb's bookkeeping columns and a vector index; "
        "`okb vector-table sql` prints a matching schema. One table per knowledge base."
    )
    field_mapping: FieldMapping = Field(
        default_factory=FieldMapping,
        description="Which columns hold what. Each field defaults to the column name in "
        "the schema `okb vector-table sql` prints.",
    )


class CreateKnowledgeBaseRequest(ApiModel):
    name: str = Field(
        description="Letters and digits, each optionally followed by a single `-` or `_`; "
        "up to 100 letters and digits. Unique within the instance."
    )
    description: str | None = Field(default=None, description="Up to 200 characters.")
    knowledge_base_configuration: CreateKnowledgeBaseConfiguration
    storage_configuration: CreateStorageConfiguration
    default_search_type: SearchType = Field(
        default=SearchType.SEMANTIC,
        description="Used when a `Retrieve` request does not set `overrideSearchType`. "
        "`HYBRID` needs a store that supports it.",
    )

    def to_command(self) -> CreateKnowledgeBase:
        storage = self.storage_configuration
        return CreateKnowledgeBase(
            name=self.name,
            description=self.description,
            embedding_model_id=(
                self.knowledge_base_configuration.vector_knowledge_base_configuration.embedding_model_id
            ),
            vector_store_id=storage.vector_store_id,
            table_name=storage.table_name,
            field_mapping=model.FieldMapping.model_validate(storage.field_mapping.model_dump()),
            default_search_type=self.default_search_type,
        )


# ----------------------------------------------------------------- response --


class VectorKnowledgeBaseConfiguration(ApiOutput):
    """Fixed at creation."""

    embedding_model_id: str
    dimensions: int = Field(
        description="Length of the vectors, checked against the model at creation."
    )


class KnowledgeBaseConfiguration(ApiOutput):
    vector_knowledge_base_configuration: VectorKnowledgeBaseConfiguration


class StorageConfiguration(ApiOutput):
    """Fixed at creation."""

    vector_store_id: str
    table_name: str = Field(description="The knowledge base's table in the vector store.")
    field_mapping: FieldMapping


class KnowledgeBase(ApiOutput):
    knowledge_base_id: uuid.UUID
    name: str
    description: str | None
    knowledge_base_configuration: KnowledgeBaseConfiguration
    storage_configuration: StorageConfiguration
    default_search_type: SearchType
    status: KnowledgeBaseStatus
    created_at: datetime
    updated_at: datetime

    @classmethod
    def of(cls, kb: model.KnowledgeBase) -> KnowledgeBase:
        # The provider-side model name is deliberately left out.
        return cls(
            knowledge_base_id=kb.id,
            name=kb.name,
            description=kb.description,
            knowledge_base_configuration=KnowledgeBaseConfiguration(
                vector_knowledge_base_configuration=VectorKnowledgeBaseConfiguration(
                    embedding_model_id=kb.embedding.model_id,
                    dimensions=kb.embedding.dimensions,
                )
            ),
            storage_configuration=StorageConfiguration(
                vector_store_id=kb.storage.vector_store_id,
                table_name=kb.storage.index_name,
                field_mapping=FieldMapping.model_validate(kb.storage.field_mapping.model_dump()),
            ),
            default_search_type=kb.default_search_type,
            status=kb.status,
            created_at=kb.created_at,
            updated_at=kb.updated_at,
        )


class KnowledgeBaseList(ApiOutput):
    items: list[KnowledgeBase] = Field(description="Newest first.")


# ----------------------------------------------------------------- handlers --


def _service(request: Request) -> KnowledgeBaseService:
    service: KnowledgeBaseService = request.app.state.knowledge_bases
    return service


Service = Annotated[KnowledgeBaseService, Depends(_service)]


@router.post(
    "/knowledge-bases",
    operation_id="createKnowledgeBase",
    summary="Creates a knowledge base.",
    description="Checks that the embedding model returns vectors of the declared size and "
    "that the table exists and fits the model and field mapping.",
    status_code=HTTPStatus.CREATED,
    response_description="The knowledge base is ready",
    responses=error_responses(
        (
            HTTPStatus.BAD_REQUEST,
            (
                "Invalid request, the table is missing or does not fit, or the model "
                "returned vectors of another size"
            ),
        ),
        (HTTPStatus.CONFLICT, "The name or the table is taken"),
        (HTTPStatus.UNPROCESSABLE_ENTITY, "The server cannot use this model or store yet"),
        (HTTPStatus.BAD_GATEWAY, "The embedding provider failed"),
    ),
)
async def create_knowledge_base(
    body: CreateKnowledgeBaseRequest, service: Service
) -> KnowledgeBase:
    return KnowledgeBase.of(await service.create(body.to_command()))


@router.get(
    "/knowledge-bases",
    operation_id="listKnowledgeBases",
    summary="Lists the knowledge bases, newest first.",
    response_description="The knowledge bases",
)
async def list_knowledge_bases(service: Service) -> KnowledgeBaseList:
    return KnowledgeBaseList(items=[KnowledgeBase.of(kb) for kb in await service.list()])


@router.get(
    "/knowledge-bases/{knowledgeBaseId}",
    operation_id="getKnowledgeBase",
    summary="Gets one knowledge base.",
    response_description="The knowledge base",
    responses=error_responses((HTTPStatus.NOT_FOUND, "No such knowledge base")),
)
async def get_knowledge_base(
    knowledge_base_id: Annotated[
        str, Path(alias="knowledgeBaseId", description="The knowledge base id")
    ],
    service: Service,
) -> KnowledgeBase:
    try:
        kb_id = KnowledgeBaseId(uuid.UUID(knowledge_base_id))
    except ValueError:
        # Something that is not a knowledge base id names no knowledge base.
        raise NotFoundError(f"knowledge base {knowledge_base_id!r}") from None
    return KnowledgeBase.of(await service.get(kb_id))
