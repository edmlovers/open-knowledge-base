"""S3 and S3-compatible services (MinIO, R2), through aiobotocore.

Each data source names one of the `[s3_connections.*]` the admin declared;
the connection holds the endpoint, region, CA bundle and the names of the
environment variables with its keys. Without keys, botocore's default chain
finds credentials (profiles, instance roles, ...).

A sync lists the data source's prefix page by page and uses the ETag as the
document version, with the ETag of the document's `<key>.metadata.json`
file if it has one; metadata files are never documents. Pairing them relies
on S3 listing keys in order, which general purpose buckets and S3-compatible
services do; directory buckets (S3 Express One Zone) do not, and there a
document whose metadata file is listed on another page is indexed again at
every sync.
"""

import asyncio
import logging
from collections.abc import AsyncIterator, Awaitable, Mapping
from contextlib import asynccontextmanager
from dataclasses import dataclass
from http import HTTPStatus
from typing import TYPE_CHECKING, Any

from aiobotocore.config import AioConfig
from aiobotocore.session import ClientCreatorContext, get_session
from botocore.exceptions import BotoCoreError, ClientError, NoCredentialsError

from okb.config import AppConfig, S3ConnectionConfig
from okb.core.errors import InvalidInputError, OkbError, ParseError, StorageError
from okb.core.metadata import (
    MAX_METADATA_BYTES,
    METADATA_SUFFIX,
    document_version,
    is_metadata_file,
    metadata_uri,
)
from okb.core.model import DataSourceConfiguration, S3Configuration
from okb.core.source import DocumentSource, FetchedObject, ListPage, SourceObject, check_size

if TYPE_CHECKING:
    from types_aiobotocore_s3 import S3Client
    from types_aiobotocore_s3.type_defs import ObjectTypeDef

log = logging.getLogger(__name__)

DEFAULT_REGION = "us-east-1"
"""When neither the connection nor the environment names one. S3-compatible
services accept it whatever their own setting."""


@dataclass(frozen=True, slots=True)
class S3Credentials:
    access_key_id: str
    secret_access_key: str
    session_token: str | None = None


@dataclass(frozen=True, slots=True)
class S3Connection:
    """A configured connection, with its keys read from the environment."""

    id: str
    endpoint_url: str | None
    region: str
    credentials: S3Credentials | None
    """`None`: botocore's default chain."""
    ca_bundle: str | None = None
    missing_env: str | None = None
    """A key variable the config names but the environment does not set. Using
    the connection then fails with a clear error, rather than the server
    refusing to start."""

    @classmethod
    def from_config(
        cls, connection_id: str, config: S3ConnectionConfig, env: Mapping[str, str]
    ) -> S3Connection:
        """Reads the variables from `env` rather than leaving them to botocore:
        okb's environment includes `.env`, which never reaches `os.environ`."""
        region = (
            config.region
            or env.get("AWS_REGION")
            or env.get("AWS_DEFAULT_REGION")
            or DEFAULT_REGION
        )
        credentials, missing = None, None
        if config.access_key_id_env is not None and config.secret_access_key_env is not None:
            names = [config.access_key_id_env, config.secret_access_key_env]
            if config.session_token_env is not None:
                names.append(config.session_token_env)
            missing = next((name for name in names if not env.get(name)), None)
            if missing is None:
                credentials = S3Credentials(
                    env[config.access_key_id_env],
                    env[config.secret_access_key_env],
                    env[config.session_token_env] if config.session_token_env else None,
                )
        return cls(
            id=connection_id,
            endpoint_url=config.endpoint_url,
            region=region,
            credentials=credentials,
            ca_bundle=config.ca_bundle,
            missing_env=missing,
        )


class S3Access:
    """`SourceAccess` for S3 data sources."""

    def __init__(
        self,
        connections: Mapping[str, S3Connection],
        *,
        timeout_seconds: float = 5,
        deadline_seconds: float = 15,
        sync_timeout_seconds: float = 60,
    ) -> None:
        """`timeout_seconds` bounds each connect and read of a check;
        `deadline_seconds` the whole check, across prefixes and retries.
        `sync_timeout_seconds` bounds each read of a sync, which fetches whole
        documents."""
        self._connections = dict(connections)
        self.page_size = 1000
        """Objects per listing page in a sync; S3 returns at most 1000."""
        self._deadline = deadline_seconds
        # One session: creating one loads botocore's models, which blocks.
        self._session = get_session()
        self._config = AioConfig(
            connect_timeout=timeout_seconds,
            read_timeout=timeout_seconds,
            retries={"max_attempts": 2, "mode": "standard"},
        )
        # A sync reads whole documents and may wait out a busy service.
        self._sync_config = AioConfig(
            connect_timeout=min(10, sync_timeout_seconds),
            read_timeout=sync_timeout_seconds,
            retries={"max_attempts": 5, "mode": "standard"},
        )

    @classmethod
    def from_config(cls, config: AppConfig, env: Mapping[str, str]) -> S3Access:
        """Nothing connects yet."""
        return cls(
            {
                connection_id: S3Connection.from_config(connection_id, connection, env)
                for connection_id, connection in config.s3_connections.items()
            }
        )

    async def check(self, configuration: DataSourceConfiguration) -> None:
        """Lists at most one object under the prefix (or the bucket): the same
        permission a sync needs.

        Messages name the connection, never its endpoint or variables: users
        know connections by id only.
        """
        s3 = configuration.s3_configuration
        connection = self._connection(s3.connection_id)
        where = f"bucket {s3.bucket_name!r} on S3 connection {connection.id!r}"
        try:
            async with asyncio.timeout(self._deadline), self._client(connection) as client:
                await client.list_objects_v2(Bucket=s3.bucket_name, Prefix=s3.prefix, MaxKeys=1)
        except ClientError as e:
            raise _client_error(where, e) from None
        except NoCredentialsError:
            raise InvalidInputError(
                f"S3 connection {connection.id!r} has no credentials; ask the admin to "
                "configure them"
            ) from None
        except TimeoutError:
            log.warning("S3 connection %r: checking %s timed out", connection.id, where)
            raise InvalidInputError(f"cannot reach {where}") from None
        except BotoCoreError as e:
            log.warning("S3 connection %r: cannot reach %s: %s", connection.id, where, e)
            raise InvalidInputError(f"cannot reach {where}") from None

    @asynccontextmanager
    async def open(self, configuration: DataSourceConfiguration) -> AsyncIterator[DocumentSource]:
        s3 = configuration.s3_configuration
        connection = self._connection(s3.connection_id)
        async with self._client(connection, self._sync_config) as client:
            yield S3Source(client, s3, connection.id, page_size=self.page_size)

    def _connection(self, connection_id: str) -> S3Connection:
        connection = self._connections.get(connection_id)
        if connection is None:
            raise InvalidInputError(f"unknown S3 connection {connection_id!r}")
        if connection.missing_env is not None:
            log.error(
                "S3 connection %r: environment variable %s is not set",
                connection_id,
                connection.missing_env,
            )
            raise InvalidInputError(
                f"S3 connection {connection_id!r} is missing its credentials; ask the admin "
                "to set them"
            )
        return connection

    def _client(
        self, connection: S3Connection, config: AioConfig | None = None
    ) -> ClientCreatorContext[S3Client]:
        config = config or self._config
        if connection.endpoint_url is not None:
            # MinIO and most S3-compatible services want bucket-in-path URLs.
            config = config.merge(AioConfig(s3={"addressing_style": "path"}))
        creds = connection.credentials
        return self._session.create_client(
            "s3",
            endpoint_url=connection.endpoint_url,
            region_name=connection.region,
            aws_access_key_id=creds.access_key_id if creds else None,
            aws_secret_access_key=creds.secret_access_key if creds else None,
            aws_session_token=creds.session_token if creds else None,
            verify=connection.ca_bundle,
            config=config,
        )


class S3Source:
    """The documents under a data source's prefix (or the whole bucket), one
    listing page at a time. The cursor is S3's continuation token."""

    def __init__(
        self, client: S3Client, s3: S3Configuration, connection_id: str, *, page_size: int = 1000
    ) -> None:
        self._client = client
        self._page_size = page_size
        self._bucket = s3.bucket_name
        self._prefix = s3.prefix
        self._where = f"bucket {s3.bucket_name!r} on S3 connection {connection_id!r}"

    async def list(self, cursor: str | None) -> ListPage:
        request: dict[str, Any] = {
            "Bucket": self._bucket,
            "Prefix": self._prefix,
            "MaxKeys": self._page_size,
        }
        if cursor is not None:
            request["ContinuationToken"] = cursor
        response = await self._call(self._client.list_objects_v2(**request), "list")
        items = response.get("Contents", [])
        documents: dict[str, ObjectTypeDef] = {}
        metadata: dict[str, str] = {}
        """Metadata file ETags, by document key."""
        for item in items:
            key = item["Key"]
            if key.endswith("/"):  # a folder marker
                continue
            if is_metadata_file(key):
                metadata[key.removesuffix(METADATA_SUFFIX)] = _etag(item)
            else:
                documents[key] = item
        truncated = response.get("IsTruncated", False)
        if truncated and items:
            # Keys come in order, and a document's metadata file comes after
            # it. Every key between the two starts with the document's key,
            # so the file may be on a later page only if the page's last key
            # does: usually only the last document's. Those are looked up.
            last = items[-1]["Key"]
            later = [
                key
                for key in documents
                if key not in metadata and last.startswith(key) and metadata_uri(key) > last
            ]
            for key in later:
                if (version := await self._metadata_version(key)) is not None:
                    metadata[key] = version
        objects = [
            SourceObject(
                uri=f"s3://{self._bucket}/{key}",
                version=document_version(_etag(item), metadata.get(key)),
                size=item.get("Size", 0),
            )
            for key, item in documents.items()
        ]
        next_cursor = response.get("NextContinuationToken") if truncated else None
        return ListPage(objects=objects, next_cursor=next_cursor)

    async def fetch(self, uri: str, *, max_bytes: int) -> FetchedObject:
        key = self._key(uri)
        response = await self._call(self._client.get_object(Bucket=self._bucket, Key=key), _READ)
        async with response["Body"] as body:
            check_size(response.get("ContentLength", 0), max_bytes)
            data = await self._call(body.read(), _READ)
        metadata_version, metadata = await self._metadata_file(key) or (None, None)
        return FetchedObject(
            uri=uri,
            version=document_version(_etag(response), metadata_version),
            content_type=response.get("ContentType"),
            data=data,
            metadata=metadata,
        )

    async def _metadata_version(self, key: str) -> str | None:
        """The ETag of a document's metadata file; `None` if it has none."""
        try:
            response = await self._client.head_object(Bucket=self._bucket, Key=metadata_uri(key))
        except ClientError as e:
            if _is_absent(e):
                return None
            raise self._failure(e, _READ) from None
        except (NoCredentialsError, BotoCoreError, OSError) as e:
            raise self._failure(e, _READ) from None
        return _etag(response)

    async def _metadata_file(self, key: str) -> tuple[str, bytes] | None:
        """The ETag and content of a document's metadata file; `None` if it
        has none."""
        try:
            response = await self._client.get_object(Bucket=self._bucket, Key=metadata_uri(key))
        except ClientError as e:
            if _is_absent(e):
                return None
            raise self._failure(e, _READ) from None
        except (NoCredentialsError, BotoCoreError, OSError) as e:
            raise self._failure(e, _READ) from None
        async with response["Body"] as body:
            size = response.get("ContentLength", 0)
            if size > MAX_METADATA_BYTES:
                raise ParseError(
                    f"the metadata file is {size / 1024:.1f} KiB; the limit is "
                    f"{MAX_METADATA_BYTES // 1024} KiB"
                )
            data = await self._call(body.read(), _READ)
        return _etag(response), data

    def _key(self, uri: str) -> str:
        prefix = f"s3://{self._bucket}/"
        if not uri.startswith(prefix):
            raise InvalidInputError(f"{uri} is not in {self._where}")
        return uri.removeprefix(prefix)

    async def _call[T](self, call: Awaitable[T], verb: str) -> T:
        """`verb`: what the call does to the bucket, for messages."""
        try:
            return await call
        except (ClientError, NoCredentialsError, BotoCoreError, OSError) as e:
            raise self._failure(e, verb) from None

    def _failure(self, e: Exception, verb: str) -> OkbError:
        if isinstance(e, ClientError):
            if _is_transient(e):
                # botocore already retried it; the sync retries it later.
                log.warning("%s is unavailable: %s", self._where, e)
                return StorageError(f"{self._where} is unavailable", retryable=True)
            return _client_error(self._where, e, verb)
        if isinstance(e, NoCredentialsError):
            return InvalidInputError(
                f"{self._where}: the connection has no credentials; ask the admin to configure them"
            )
        log.warning("cannot reach %s: %s", self._where, e)
        return StorageError(f"cannot reach {self._where}", retryable=True)


def _etag(item: Mapping[str, Any]) -> str:
    return str(item.get("ETag", "")).strip('"')


def _is_absent(error: ClientError) -> bool:
    """A missing key: HEAD answers a bare 404."""
    code = str(error.response.get("Error", {}).get("Code", ""))
    return code in {"NoSuchKey", "NotFound", "404"}


_READ = "read objects in"

_MESSAGES = {
    "NoSuchKey": "the document is no longer in {where}",
    "NoSuchBucket": "{where} does not exist",
    "AccessDenied": "the connection's credentials may not {verb} {where}",
    "AllAccessDisabled": "the connection's credentials may not {verb} {where}",
    "InvalidAccessKeyId": "the connection's access key is not valid for {where}",
    "SignatureDoesNotMatch": "the connection's secret key is not valid for {where}",
    "PermanentRedirect": "{where} is in another region than the connection's",
    "AuthorizationHeaderMalformed": "{where} is in another region than the connection's",
}


_TRANSIENT_CODES = frozenset(
    {"SlowDown", "Throttling", "ThrottlingException", "RequestTimeout", "InternalError"}
)


def _is_transient(error: ClientError) -> bool:
    """Throttling and server-side failures, which may pass."""
    code = str(error.response.get("Error", {}).get("Code", ""))
    status = error.response.get("ResponseMetadata", {}).get("HTTPStatusCode", 0)
    return code in _TRANSIENT_CODES or status >= HTTPStatus.INTERNAL_SERVER_ERROR


def _client_error(where: str, error: ClientError, verb: str = "list") -> InvalidInputError:
    code = str(error.response.get("Error", {}).get("Code", ""))
    template = _MESSAGES.get(code)
    if template is None:
        return InvalidInputError(f"cannot {verb} {where}: {code or 'unknown error'}")
    return InvalidInputError(template.format(where=where, verb=verb))
