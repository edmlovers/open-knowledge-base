"""Metadata filters, in Bedrock's `RetrievalFilter` JSON shape.

```json
{ "andAll": [
    { "equals": { "key": "team", "value": "search" } },
    { "greaterThan": { "key": "year", "value": 2023 } }
] }
```

Each vector store adapter translates this tree into its own filter
expression and advertises which operators it supports.
"""

from collections.abc import Iterator
from enum import StrEnum

from pydantic import Field, JsonValue, TypeAdapter

from okb.core.schema import ApiModel


class FilterOp(StrEnum):
    """Leaf operators, used by stores to declare what they support."""

    EQUALS = "equals"
    NOT_EQUALS = "notEquals"
    GREATER_THAN = "greaterThan"
    GREATER_THAN_OR_EQUALS = "greaterThanOrEquals"
    LESS_THAN = "lessThan"
    LESS_THAN_OR_EQUALS = "lessThanOrEquals"
    IN = "in"
    NOT_IN = "notIn"
    STARTS_WITH = "startsWith"
    STRING_CONTAINS = "stringContains"
    LIST_CONTAINS = "listContains"


class FilterAttribute(ApiModel):
    key: str
    value: JsonValue


class Equals(ApiModel):
    equals: FilterAttribute


class NotEquals(ApiModel):
    not_equals: FilterAttribute


class GreaterThan(ApiModel):
    greater_than: FilterAttribute


class GreaterThanOrEquals(ApiModel):
    greater_than_or_equals: FilterAttribute


class LessThan(ApiModel):
    less_than: FilterAttribute


class LessThanOrEquals(ApiModel):
    less_than_or_equals: FilterAttribute


class In(ApiModel):
    in_: FilterAttribute = Field(alias="in")


class NotIn(ApiModel):
    not_in: FilterAttribute


class StartsWith(ApiModel):
    starts_with: FilterAttribute


class StringContains(ApiModel):
    string_contains: FilterAttribute


class ListContains(ApiModel):
    list_contains: FilterAttribute


class AndAll(ApiModel):
    and_all: list[RetrievalFilter]


class OrAll(ApiModel):
    or_all: list[RetrievalFilter]


type LeafFilter = (
    Equals
    | NotEquals
    | GreaterThan
    | GreaterThanOrEquals
    | LessThan
    | LessThanOrEquals
    | In
    | NotIn
    | StartsWith
    | StringContains
    | ListContains
)

type RetrievalFilter = LeafFilter | AndAll | OrAll

_LEAF_OPS: dict[type[ApiModel], FilterOp] = {
    Equals: FilterOp.EQUALS,
    NotEquals: FilterOp.NOT_EQUALS,
    GreaterThan: FilterOp.GREATER_THAN,
    GreaterThanOrEquals: FilterOp.GREATER_THAN_OR_EQUALS,
    LessThan: FilterOp.LESS_THAN,
    LessThanOrEquals: FilterOp.LESS_THAN_OR_EQUALS,
    In: FilterOp.IN,
    NotIn: FilterOp.NOT_IN,
    StartsWith: FilterOp.STARTS_WITH,
    StringContains: FilterOp.STRING_CONTAINS,
    ListContains: FilterOp.LIST_CONTAINS,
}

retrieval_filter_adapter: TypeAdapter[RetrievalFilter] = TypeAdapter(RetrievalFilter)
"""Parses and serializes `RetrievalFilter` JSON."""


def filter_ops(f: RetrievalFilter) -> Iterator[FilterOp]:
    """Yields every leaf operator in the tree, depth first."""
    match f:
        case AndAll(and_all=children) | OrAll(or_all=children):
            for child in children:
                yield from filter_ops(child)
        case _:
            yield _LEAF_OPS[type(f)]
