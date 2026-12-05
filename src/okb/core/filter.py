"""Metadata filters, in Bedrock's `RetrievalFilter` JSON shape.

```json
{ "andAll": [
    { "equals": { "key": "team", "value": "search" } },
    { "greaterThan": { "key": "year", "value": 2023 } }
] }
```

Each vector store adapter translates this tree into its own filter
expression and advertises which operators it supports.

A filter names exactly one operator. Values are checked against the operator
when the request is parsed: comparisons take numbers, `in` and `notIn` a list,
`startsWith` and `stringContains` a string. A chunk whose attribute has
another type, or that lacks it, does not match (except under `notEquals` and
`notIn`, which match what lacks the key, as in Bedrock).
"""

from collections.abc import Iterator
from enum import StrEnum
from typing import Annotated, Any

from pydantic import (
    Discriminator,
    Field,
    StrictBool,
    StrictFloat,
    StrictInt,
    StrictStr,
    Tag,
    TypeAdapter,
    ValidationError,
    ValidatorFunctionWrapHandler,
    WrapValidator,
)
from pydantic_core import PydanticCustomError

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


MAX_KEY_LENGTH = 100
"""Bedrock's limit for a filter key."""

MIN_CHILDREN, MAX_CHILDREN = 2, 5
"""Bedrock's limits for the filters of `andAll` and `orAll`."""


def _one_error(expected: str) -> WrapValidator:
    """Reports a value of the wrong type once, rather than once per type of
    the union."""

    def validate(value: Any, handler: ValidatorFunctionWrapHandler) -> Any:
        try:
            return handler(value)
        except ValidationError:
            raise PydanticCustomError("filter_value", f"must be {expected}") from None

    return WrapValidator(validate)


type FilterNumber = Annotated[StrictInt | StrictFloat, _one_error("a number")]
type FilterScalar = Annotated[
    StrictStr | StrictBool | StrictInt | StrictFloat, _one_error("a string, number or boolean")
]
"""A metadata value that is not a list. Strict: `true` is never 1, `"1"` never 1."""

type FilterKey = Annotated[str, Field(min_length=1, max_length=MAX_KEY_LENGTH)]


class ScalarAttribute(ApiModel, frozen=True):
    key: FilterKey
    value: FilterScalar


class NumberAttribute(ApiModel, frozen=True):
    key: FilterKey
    value: FilterNumber


class StringAttribute(ApiModel, frozen=True):
    key: FilterKey
    value: StrictStr


class ListAttribute(ApiModel, frozen=True):
    key: FilterKey
    value: Annotated[
        list[FilterScalar],
        Field(min_length=1),
        _one_error("a non-empty list of strings, numbers or booleans"),
    ]


class Equals(ApiModel, frozen=True):
    equals: ScalarAttribute


class NotEquals(ApiModel, frozen=True):
    not_equals: ScalarAttribute


class GreaterThan(ApiModel, frozen=True):
    greater_than: NumberAttribute


class GreaterThanOrEquals(ApiModel, frozen=True):
    greater_than_or_equals: NumberAttribute


class LessThan(ApiModel, frozen=True):
    less_than: NumberAttribute


class LessThanOrEquals(ApiModel, frozen=True):
    less_than_or_equals: NumberAttribute


class In(ApiModel, frozen=True):
    in_: ListAttribute = Field(alias="in")


class NotIn(ApiModel, frozen=True):
    not_in: ListAttribute


class StartsWith(ApiModel, frozen=True):
    starts_with: StringAttribute


class StringContains(ApiModel, frozen=True):
    """A string attribute containing the value, or a list attribute with a
    string member containing it."""

    string_contains: StringAttribute


class ListContains(ApiModel, frozen=True):
    """A list attribute with a member equal to the value."""

    list_contains: ScalarAttribute


type FilterList = Annotated[
    list[RetrievalFilter], Field(min_length=MIN_CHILDREN, max_length=MAX_CHILDREN)
]


class AndAll(ApiModel, frozen=True):
    and_all: FilterList


class OrAll(ApiModel, frozen=True):
    or_all: FilterList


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

_TAGS: dict[type[ApiModel], str] = {**_LEAF_OPS, AndAll: "andAll", OrAll: "orAll"}


def _tag(value: Any) -> str | None:
    """The operator a filter names: its only key in JSON, its class in Python.
    `None` (an error) for anything else."""
    if isinstance(value, dict):
        if len(value) == 1:
            [key] = value
            return key if key in _TAGS.values() else None
        return None
    return _TAGS.get(type(value))


type RetrievalFilter = Annotated[
    Annotated[Equals, Tag(FilterOp.EQUALS)]
    | Annotated[NotEquals, Tag(FilterOp.NOT_EQUALS)]
    | Annotated[GreaterThan, Tag(FilterOp.GREATER_THAN)]
    | Annotated[GreaterThanOrEquals, Tag(FilterOp.GREATER_THAN_OR_EQUALS)]
    | Annotated[LessThan, Tag(FilterOp.LESS_THAN)]
    | Annotated[LessThanOrEquals, Tag(FilterOp.LESS_THAN_OR_EQUALS)]
    | Annotated[In, Tag(FilterOp.IN)]
    | Annotated[NotIn, Tag(FilterOp.NOT_IN)]
    | Annotated[StartsWith, Tag(FilterOp.STARTS_WITH)]
    | Annotated[StringContains, Tag(FilterOp.STRING_CONTAINS)]
    | Annotated[ListContains, Tag(FilterOp.LIST_CONTAINS)]
    | Annotated[AndAll, Tag("andAll")]
    | Annotated[OrAll, Tag("orAll")],
    Discriminator(
        _tag,
        custom_error_type="filter_operator",
        custom_error_message=(
            "a filter must have exactly one of the keys " + ", ".join(_TAGS.values())
        ),
    ),
]

retrieval_filter_adapter: TypeAdapter[RetrievalFilter] = TypeAdapter(RetrievalFilter)
"""Parses and serializes `RetrievalFilter` JSON."""


type Attribute = ScalarAttribute | NumberAttribute | StringAttribute | ListAttribute


def leaf(f: LeafFilter) -> tuple[FilterOp, Attribute]:
    """A leaf filter's operator and attribute."""
    [name] = type(f).model_fields
    attribute: Attribute = getattr(f, name)
    return _LEAF_OPS[type(f)], attribute


def filter_ops(f: RetrievalFilter) -> Iterator[FilterOp]:
    """Yields every leaf operator in the tree, depth first."""
    match f:
        case AndAll(and_all=children) | OrAll(or_all=children):
            for child in children:
                yield from filter_ops(child)
        case _:
            yield _LEAF_OPS[type(f)]
