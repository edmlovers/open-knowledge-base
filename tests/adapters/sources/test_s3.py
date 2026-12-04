"""The S3 access check against AWS Emulator, which checks signatures like S3."""

import socket
from typing import Any

import pytest
from botocore.exceptions import ClientError

from okb.adapters.sources.s3 import S3Access, S3Credentials
from okb.core.errors import InvalidInputError
from okb.core.model import DataSourceConfiguration
from tests.conftest import S3Server


def configuration(bucket: str, endpoint_url: str | None, **s3: Any) -> DataSourceConfiguration:
    return DataSourceConfiguration.model_validate(
        {"type": "S3", "s3Configuration": {"bucketName": bucket, "endpointUrl": endpoint_url, **s3}}
    )


def access(s3_server: S3Server, **env: str) -> S3Access:
    return S3Access.from_env(s3_server.env | env)


async def test_accepts_a_bucket_it_can_list(s3_server: S3Server, bucket: str) -> None:
    await access(s3_server).check(configuration(bucket, s3_server.endpoint_url))
    await access(s3_server).check(
        configuration(bucket, s3_server.endpoint_url, inclusionPrefixes=["docs/", "faq/"])
    )


async def test_a_missing_bucket(s3_server: S3Server) -> None:
    with pytest.raises(
        InvalidInputError, match=r"bucket 'no-such-bucket' at http.* does not exist"
    ):
        await access(s3_server).check(configuration("no-such-bucket", s3_server.endpoint_url))


async def test_wrong_keys(s3_server: S3Server, bucket: str) -> None:
    wrong_key = access(s3_server, AWS_ACCESS_KEY_ID="nobody")
    with pytest.raises(InvalidInputError, match="S3 access key is not valid"):
        await wrong_key.check(configuration(bucket, s3_server.endpoint_url))
    wrong_secret = access(s3_server, AWS_SECRET_ACCESS_KEY="wrong-secret")  # noqa: S106
    with pytest.raises(InvalidInputError, match="S3 secret key is not valid"):
        await wrong_secret.check(configuration(bucket, s3_server.endpoint_url))


async def test_an_unreachable_endpoint(s3_server: S3Server) -> None:
    with socket.socket() as s:  # a port nothing listens on
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    with pytest.raises(
        InvalidInputError, match=r"cannot reach bucket 'docs' at http://127\.0\.0\.1"
    ):
        await access(s3_server).check(configuration("docs", f"http://127.0.0.1:{port}"))


@pytest.mark.parametrize(
    ("code", "message"),
    [
        ("AccessDenied", "the server's credentials may not list bucket 'docs'"),
        ("PermanentRedirect", "bucket 'docs' is in another region; set the region"),
        ("SlowDown", "cannot list bucket 'docs': SlowDown"),
    ],
)
async def test_maps_other_s3_errors(
    monkeypatch: pytest.MonkeyPatch, code: str, message: str
) -> None:
    class Client:
        async def __aenter__(self) -> Client:
            return self

        async def __aexit__(self, *_: object) -> None:
            pass

        async def list_objects_v2(self, **_: object) -> None:
            raise ClientError({"Error": {"Code": code}}, "ListObjectsV2")

    s3 = S3Access(credentials=None, default_region=None)
    monkeypatch.setattr(s3, "_client", lambda _s3: Client())
    with pytest.raises(InvalidInputError) as raised:
        await s3.check(configuration("docs", None))
    assert raised.value.message == message


def test_credentials_come_from_the_environment() -> None:
    assert S3Credentials.from_env({}) is None
    assert S3Credentials.from_env({"AWS_ACCESS_KEY_ID": "k"}) is None
    assert S3Credentials.from_env(
        {"AWS_ACCESS_KEY_ID": "k", "AWS_SECRET_ACCESS_KEY": "s", "AWS_SESSION_TOKEN": "t"}
    ) == S3Credentials("k", "s", "t")


async def test_no_credentials_at_all(monkeypatch: pytest.MonkeyPatch, s3_server: S3Server) -> None:
    for name in ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_PROFILE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", "/nonexistent")
    monkeypatch.setenv("AWS_CONFIG_FILE", "/nonexistent")
    monkeypatch.setenv("AWS_EC2_METADATA_DISABLED", "true")
    s3 = S3Access(credentials=None, default_region=None)
    with pytest.raises(InvalidInputError, match="the server has no S3 credentials"):
        await s3.check(configuration("docs", s3_server.endpoint_url))
