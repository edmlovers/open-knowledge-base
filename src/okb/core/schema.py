"""Base classes for types serialized as JSON in the API (camelCase on the wire)."""

from typing import Annotated

from pydantic import BaseModel, ConfigDict, StrictFloat
from pydantic.alias_generators import to_camel
from pydantic.types import AllowInfNan


class ApiModel(BaseModel):
    """Snake_case in Python, camelCase in JSON, like the Bedrock API.

    Use it for anything parsed from clients: JSON input is accepted only under
    its camelCase names, so `{"in_": ...}` or `chunking_strategy` are errors,
    as in Bedrock. Build instances in Python with `model_validate` or the
    camelCase keywords.
    """

    model_config = ConfigDict(
        alias_generator=to_camel,
        validate_by_name=False,
        validate_by_alias=True,
        serialize_by_alias=True,
        extra="forbid",
    )


class ApiOutput(ApiModel):
    """An `ApiModel` that server code also builds by field name.

    For responses and stored entities, never for request bodies.
    """

    model_config = ConfigDict(validate_by_name=True)


type FiniteFloat = Annotated[StrictFloat, AllowInfNan(allow_inf_nan=False)]
"""A JSON float. Python's JSON parser accepts `NaN` and `Infinity`, which JSON
(and Postgres' `jsonb`) do not have."""
