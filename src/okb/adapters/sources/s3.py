"""S3 and S3-compatible services (MinIO, R2), through aiobotocore.

Each data source names one of the `[s3_connections.*]` the admin declared;
the connection holds the endpoint, region, CA bundle and the names of the
environment variables with its keys. Without keys, botocore's default chain
finds credentials (profiles, instance roles, ...).

Planned (sync): list by prefix page by page, the ETag as the document version,
Bedrock-style `<key>.metadata.json` sidecars.
"""

import asyncio
import logging
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING

from aiobotocore.config import AioConfig
from aiobotocore.session import ClientCreatorContext, get_session
from botocore.exceptions import BotoCoreError, ClientError, NoCredentialsError

from okb.config import AppConfig, S3ConnectionConfig
from okb.core.errors import InvalidInputError
from okb.core.model import DataSourceConfiguration

if TYPE_CHECKING:
    from types_aiobotocore_s3 import S3Client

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
    ) -> None:
        """`timeout_seconds` bounds each connect and read; `deadline_seconds`
        the whole check, across prefixes and retries."""
        self._connections = dict(connections)
        self._deadline = deadline_seconds
        # One session: creating one loads botocore's models, which blocks.
        self._session = get_session()
        self._config = AioConfig(
            connect_timeout=timeout_seconds,
            read_timeout=timeout_seconds,
            retries={"max_attempts": 2, "mode": "standard"},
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

    def _client(self, connection: S3Connection) -> ClientCreatorContext[S3Client]:
        config = self._config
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


_MESSAGES = {
    "NoSuchBucket": "{where} does not exist",
    "AccessDenied": "the connection's credentials may not list {where}",
    "AllAccessDisabled": "the connection's credentials may not list {where}",
    "InvalidAccessKeyId": "the connection's access key is not valid for {where}",
    "SignatureDoesNotMatch": "the connection's secret key is not valid for {where}",
    "PermanentRedirect": "{where} is in another region than the connection's",
    "AuthorizationHeaderMalformed": "{where} is in another region than the connection's",
}


def _client_error(where: str, error: ClientError) -> InvalidInputError:
    code = str(error.response.get("Error", {}).get("Code", ""))
    template = _MESSAGES.get(code)
    if template is None:
        return InvalidInputError(f"cannot list {where}: {code or 'unknown error'}")
    return InvalidInputError(template.format(where=where))
