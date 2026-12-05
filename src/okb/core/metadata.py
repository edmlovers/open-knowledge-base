"""Document metadata, from Bedrock-style `<document>.metadata.json` files.

A document's metadata file sits next to it, under its name with
`.metadata.json` appended, and is never a document itself:

```json
{ "metadataAttributes": { "team": "search", "year": 2024, "tags": ["a", "b"] } }
```

Its attributes are attached to every chunk of the document, where `Retrieve`
filters read them. A document's version covers its metadata file too, so a
changed, added or removed file re-indexes the document.
"""

import json
from typing import Annotated, Any

from pydantic import (
    Field,
    StrictBool,
    StrictFloat,
    StrictInt,
    StrictStr,
    ValidationError,
    ValidatorFunctionWrapHandler,
    WrapValidator,
)
from pydantic_core import PydanticCustomError

from okb.core.errors import ParseError
from okb.core.schema import ApiModel

METADATA_SUFFIX = ".metadata.json"

MAX_METADATA_BYTES = 10 * 1024
"""Bedrock's limit for a metadata file."""

SYSTEM_KEY_PREFIX = "x-amz-bedrock-kb-"
"""Keys okb (and Bedrock) set on every chunk; a metadata file cannot."""


def _attribute_value(value: Any, handler: ValidatorFunctionWrapHandler) -> Any:
    try:
        return handler(value)
    except ValidationError:
        raise PydanticCustomError(
            "metadata_value", "must be a string, number, boolean or list of strings"
        ) from None


type AttributeValue = Annotated[
    StrictStr | StrictBool | StrictInt | StrictFloat | list[StrictStr],
    WrapValidator(_attribute_value),
]
"""What Bedrock takes: a string, number, boolean or list of strings."""


class MetadataFile(ApiModel):
    metadata_attributes: dict[
        Annotated[str, Field(min_length=1, max_length=100)], AttributeValue
    ] = Field(default_factory=dict)


def metadata_uri(document_uri: str) -> str:
    return document_uri + METADATA_SUFFIX


def is_metadata_file(uri: str) -> bool:
    return uri.endswith(METADATA_SUFFIX)


def document_version(content_version: str, metadata_version: str | None) -> str:
    """The version of a document with its metadata file: it changes when
    either changes, or when the file appears or goes."""
    return content_version if metadata_version is None else f"{content_version}+{metadata_version}"


def parse_metadata_file(data: bytes) -> dict[str, object]:
    """The attributes of a metadata file. Fails with `ParseError`, saying
    why, if it is not valid: the document then fails rather than being
    indexed without its metadata."""
    if len(data) > MAX_METADATA_BYTES:
        raise ParseError(
            f"the metadata file is {len(data) / 1024:.1f} KiB; the limit is "
            f"{MAX_METADATA_BYTES // 1024} KiB"
        )
    try:
        parsed = MetadataFile.model_validate(json.loads(data))
    except (ValueError, ValidationError) as e:
        raise ParseError(f"the metadata file is not valid: {_describe(e)}") from None
    reserved = sorted(k for k in parsed.metadata_attributes if k.startswith(SYSTEM_KEY_PREFIX))
    if reserved:
        raise ParseError(
            f"the metadata file sets {', '.join(reserved)}; keys starting with "
            f"{SYSTEM_KEY_PREFIX} are reserved"
        )
    return dict(parsed.metadata_attributes)


def _describe(e: ValueError | ValidationError) -> str:
    if not isinstance(e, ValidationError):
        return "it is not JSON"
    # One line per problem, without pydantic's links.
    problems = []
    for err in e.errors():
        location = ".".join(str(p) for p in err["loc"])
        problems.append(f"{location}: {err['msg']}" if location else err["msg"])
    return "; ".join(problems)
