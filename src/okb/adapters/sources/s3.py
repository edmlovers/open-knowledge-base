"""S3 and S3-compatible services (MinIO, R2), through aiobotocore.

Credentials are the server's own: `AWS_ACCESS_KEY_ID` / `AWS_SECRET_ACCESS_KEY`
(and `AWS_SESSION_TOKEN`) from the environment okb was given, else botocore's
default chain (profiles, instance roles, ...). A data source never stores them.
`AWS_CA_BUNDLE` names extra CA certificates to trust, for a self-hosted service
behind a private CA.

Planned (sync): list by prefix page by page, the ETag as the document version,
Bedrock-style `<key>.metadata.json` sidecars.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING

from aiobotocore.config import AioConfig
from aiobotocore.session import ClientCreatorContext, get_session
from botocore.exceptions import BotoCoreError, ClientError, NoCredentialsError

from okb.core.errors import InvalidInputError
from okb.core.model import DataSourceConfiguration, S3Configuration

if TYPE_CHECKING:
    from types_aiobotocore_s3 import S3Client

DEFAULT_REGION = "us-east-1"
"""When neither the data source nor the environment names one. MinIO accepts
it whatever its own setting."""


@dataclass(frozen=True, slots=True)
class S3Credentials:
    access_key_id: str
    secret_access_key: str
    session_token: str | None = None

    @classmethod
    def from_env(cls, env: Mapping[str, str]) -> S3Credentials | None:
        """Keys set in `env`, or `None` to let botocore find them."""
        key, secret = env.get("AWS_ACCESS_KEY_ID"), env.get("AWS_SECRET_ACCESS_KEY")
        if not key or not secret:
            return None
        return cls(key, secret, env.get("AWS_SESSION_TOKEN") or None)


class S3Access:
    """`SourceAccess` for S3 data sources."""

    def __init__(
        self,
        *,
        credentials: S3Credentials | None,
        default_region: str | None,
        ca_bundle: str | None = None,
        timeout_seconds: float = 5,
    ) -> None:
        self._credentials = credentials
        self._default_region = default_region
        self._ca_bundle = ca_bundle
        self._config = AioConfig(
            connect_timeout=timeout_seconds,
            read_timeout=timeout_seconds,
            retries={"max_attempts": 2, "mode": "standard"},
        )

    @classmethod
    def from_env(cls, env: Mapping[str, str]) -> S3Access:
        """Reads the standard AWS variables from `env` rather than leaving them
        to botocore: okb's environment includes `.env`, which never reaches
        `os.environ`, and tests pass their own."""
        return cls(
            credentials=S3Credentials.from_env(env),
            default_region=env.get("AWS_REGION") or env.get("AWS_DEFAULT_REGION"),
            ca_bundle=env.get("AWS_CA_BUNDLE") or None,
        )

    async def check(self, configuration: DataSourceConfiguration) -> None:
        """Lists at most one object under each prefix (or the bucket): the same
        permission a sync needs."""
        s3 = configuration.s3_configuration
        try:
            async with self._client(s3) as client:
                for prefix in s3.inclusion_prefixes or [""]:
                    await client.list_objects_v2(Bucket=s3.bucket_name, Prefix=prefix, MaxKeys=1)
        except ClientError as e:
            raise _client_error(s3, e) from None
        except NoCredentialsError:
            raise InvalidInputError(
                "the server has no S3 credentials; the admin must set "
                "AWS_ACCESS_KEY_ID and AWS_SECRET_ACCESS_KEY"
            ) from None
        except BotoCoreError as e:
            raise InvalidInputError(f"cannot reach {_where(s3)}: {e}") from None

    def _client(self, s3: S3Configuration) -> ClientCreatorContext[S3Client]:
        """An S3 client for one data source's endpoint and region."""
        config = self._config
        if s3.endpoint_url is not None:
            # MinIO and most S3-compatible services want bucket-in-path URLs.
            config = config.merge(AioConfig(s3={"addressing_style": "path"}))
        creds = self._credentials
        return get_session().create_client(
            "s3",
            endpoint_url=s3.endpoint_url,
            region_name=s3.region or self._default_region or DEFAULT_REGION,
            aws_access_key_id=creds.access_key_id if creds else None,
            aws_secret_access_key=creds.secret_access_key if creds else None,
            aws_session_token=creds.session_token if creds else None,
            verify=self._ca_bundle,
            config=config,
        )


def _where(s3: S3Configuration) -> str:
    return f"bucket {s3.bucket_name!r}" + (f" at {s3.endpoint_url}" if s3.endpoint_url else "")


_MESSAGES = {
    "NoSuchBucket": "{where} does not exist",
    "AccessDenied": "the server's credentials may not list {where}",
    "AllAccessDisabled": "the server's credentials may not list {where}",
    "InvalidAccessKeyId": "the server's S3 access key is not valid for {where}",
    "SignatureDoesNotMatch": "the server's S3 secret key is not valid for {where}",
    "PermanentRedirect": "{where} is in another region; set the region",
    "AuthorizationHeaderMalformed": "{where} is in another region; set the region",
}


def _client_error(s3: S3Configuration, error: ClientError) -> InvalidInputError:
    code = str(error.response.get("Error", {}).get("Code", ""))
    template = _MESSAGES.get(code)
    if template is None:
        return InvalidInputError(f"cannot list {_where(s3)}: {code or error}")
    return InvalidInputError(template.format(where=_where(s3)))
