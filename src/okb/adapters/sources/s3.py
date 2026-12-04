"""S3 and S3-compatible services (MinIO, R2), through aiobotocore.

Each data source names one of the `[s3_connections.*]` the admin declared;
the connection holds the endpoint, region, CA bundle and the names of the
environment variables with its keys. Without keys, botocore's default chain
finds credentials (profiles, instance roles, ...).

A sync lists each inclusion prefix page by page and uses the ETag as the
document version. Bedrock-style `<key>.metadata.json` sidecars are never
documents.
"""

import asyncio
import json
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
from okb.core.errors import InvalidInputError, StorageError
from okb.core.model import DataSourceConfiguration, S3Configuration
from okb.core.source import DocumentSource, FetchedObject, ListPage, SourceObject, check_size

if TYPE_CHECKING:
    from types_aiobotocore_s3 import S3Client

log = logging.getLogger(__name__)

METADATA_SUFFIX = ".metadata.json"
"""Bedrock's sidecar files, which hold a document's metadata."""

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
        """Lists at most one object under each prefix (or the bucket): the same
        permission a sync needs.

        Messages name the connection, never its endpoint or variables: users
        know connections by id only.
        """
        s3 = configuration.s3_configuration
        connection = self._connection(s3.connection_id)
        where = f"bucket {s3.bucket_name!r} on S3 connection {connection.id!r}"
        try:
            async with asyncio.timeout(self._deadline), self._client(connection) as client:
                for prefix in s3.inclusion_prefixes or [""]:
                    await client.list_objects_v2(Bucket=s3.bucket_name, Prefix=prefix, MaxKeys=1)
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
    """The documents under a data source's inclusion prefixes (or the whole
    bucket), one listing page at a time.

    The cursor says which prefix is being listed and S3's continuation token
    within it. A key under two prefixes (`docs/` and `docs/faq/`) is listed
    only under the first.
    """

    def __init__(
        self, client: S3Client, s3: S3Configuration, connection_id: str, *, page_size: int = 1000
    ) -> None:
        self._client = client
        self._page_size = page_size
        self._bucket = s3.bucket_name
        self._prefixes = s3.inclusion_prefixes or [""]
        self._where = f"bucket {s3.bucket_name!r} on S3 connection {connection_id!r}"

    async def list(self, cursor: str | None) -> ListPage:
        index, token = _parse_cursor(cursor, len(self._prefixes))
        prefix = self._prefixes[index]
        request: dict[str, Any] = {
            "Bucket": self._bucket,
            "Prefix": prefix,
            "MaxKeys": self._page_size,
        }
        if token is not None:
            request["ContinuationToken"] = token
        response = await self._call(self._client.list_objects_v2(**request), "list")
        objects = [
            SourceObject(
                uri=f"s3://{self._bucket}/{item['Key']}",
                version=item.get("ETag", "").strip('"'),
                size=item.get("Size", 0),
            )
            for item in response.get("Contents", [])
            if self._is_document(item["Key"], index)
        ]
        if response.get("IsTruncated") and response.get("NextContinuationToken"):
            next_cursor: str | None = json.dumps([index, response["NextContinuationToken"]])
        elif index + 1 < len(self._prefixes):
            next_cursor = json.dumps([index + 1, None])
        else:
            next_cursor = None
        return ListPage(objects=objects, next_cursor=next_cursor)

    def _is_document(self, key: str, index: int) -> bool:
        if key.endswith(("/", METADATA_SUFFIX)):  # folder markers and sidecars
            return False
        return not any(key.startswith(p) for p in self._prefixes[:index])

    async def fetch(self, uri: str, *, max_bytes: int) -> FetchedObject:
        key = self._key(uri)
        response = await self._call(self._client.get_object(Bucket=self._bucket, Key=key), _READ)
        async with response["Body"] as body:
            check_size(response.get("ContentLength", 0), max_bytes)
            data = await self._call(body.read(), _READ)
        return FetchedObject(
            uri=uri,
            version=response.get("ETag", "").strip('"'),
            content_type=response.get("ContentType"),
            data=data,
        )

    def _key(self, uri: str) -> str:
        prefix = f"s3://{self._bucket}/"
        if not uri.startswith(prefix):
            raise InvalidInputError(f"{uri} is not in {self._where}")
        return uri.removeprefix(prefix)

    async def _call[T](self, call: Awaitable[T], verb: str) -> T:
        """`verb`: what the call does to the bucket, for messages."""
        try:
            return await call
        except ClientError as e:
            if _is_transient(e):
                # botocore already retried it; the sync retries it later.
                log.warning("%s is unavailable: %s", self._where, e)
                raise StorageError(f"{self._where} is unavailable", retryable=True) from None
            raise _client_error(self._where, e, verb) from None
        except NoCredentialsError:
            raise InvalidInputError(
                f"{self._where}: the connection has no credentials; ask the admin to configure them"
            ) from None
        except (BotoCoreError, OSError) as e:
            log.warning("cannot reach %s: %s", self._where, e)
            raise StorageError(f"cannot reach {self._where}", retryable=True) from None


def _parse_cursor(cursor: str | None, prefixes: int) -> tuple[int, str | None]:
    if cursor is None:
        return 0, None
    try:
        index, token = json.loads(cursor)
    except ValueError, TypeError:
        raise InvalidInputError("not a listing cursor") from None
    if not isinstance(index, int) or not 0 <= index < prefixes:
        raise InvalidInputError("not a listing cursor")
    return index, token if isinstance(token, str) else None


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
