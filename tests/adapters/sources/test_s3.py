"""The S3 access check against AWS Emulator, which checks signatures like S3."""

import asyncio
import socket
from typing import Any

import pytest
from botocore.exceptions import ClientError

from okb.adapters.sources.s3 import S3Access, S3Connection, S3Credentials
from okb.config import AppConfig, S3ConnectionConfig
from okb.core.errors import InvalidInputError
from okb.core.model import DataSourceConfiguration
from tests.conftest import S3Server


def configuration(bucket: str, connection: str = "test", **s3: Any) -> DataSourceConfiguration:
    return DataSourceConfiguration.model_validate(
        {"s3Configuration": {"connectionId": connection, "bucketName": bucket, **s3}}
    )


def access(s3_server: S3Server, **env: str) -> S3Access:
    config = AppConfig.from_toml_str(
        'version = 1\n[app_db]\nurl_env = "X"\n' + s3_server.connection_toml()
    )
    return S3Access.from_config(config, s3_server.env | env)


async def test_accepts_a_bucket_it_can_list(s3_server: S3Server, bucket: str) -> None:
    await access(s3_server).check(configuration(bucket))
    await access(s3_server).check(configuration(bucket, inclusionPrefixes=["docs/", "faq/"]))


async def test_a_missing_bucket(s3_server: S3Server) -> None:
    with pytest.raises(InvalidInputError) as raised:
        await access(s3_server).check(configuration("no-such-bucket"))
    assert raised.value.message == (
        "bucket 'no-such-bucket' on S3 connection 'test' does not exist"
    )


async def test_wrong_keys(s3_server: S3Server, bucket: str) -> None:
    wrong_key = access(s3_server, S3_TEST_ACCESS_KEY_ID="nobody")
    with pytest.raises(InvalidInputError, match="access key is not valid"):
        await wrong_key.check(configuration(bucket))
    wrong_secret = access(s3_server, S3_TEST_SECRET_ACCESS_KEY="wrong-secret")
    with pytest.raises(InvalidInputError, match="secret key is not valid"):
        await wrong_secret.check(configuration(bucket))


async def test_unset_keys_are_reported_without_naming_the_variable(
    s3_server: S3Server, caplog: pytest.LogCaptureFixture
) -> None:
    unset = access(s3_server, S3_TEST_SECRET_ACCESS_KEY="")
    with pytest.raises(InvalidInputError) as raised:
        await unset.check(configuration("docs"))
    assert raised.value.message == (
        "S3 connection 'test' is missing its credentials; ask the admin to set them"
    )
    assert "S3_TEST_SECRET_ACCESS_KEY is not set" in caplog.text


async def test_an_unknown_connection() -> None:
    with pytest.raises(InvalidInputError, match="unknown S3 connection 'nope'"):
        await S3Access({}).check(configuration("docs", "nope"))


async def test_an_unreachable_endpoint_does_not_reveal_it() -> None:
    with socket.socket() as s:  # a port nothing listens on
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    config = S3ConnectionConfig(
        endpoint_url=f"http://127.0.0.1:{port}", access_key_id_env="K", secret_access_key_env="S"
    )
    connection = S3Connection.from_config("down", config, {"K": "k", "S": "s"})
    with pytest.raises(InvalidInputError) as raised:
        await S3Access({"down": connection}).check(configuration("docs", "down"))
    assert raised.value.message == "cannot reach bucket 'docs' on S3 connection 'down'"


@pytest.mark.parametrize(
    ("code", "message"),
    [
        ("AccessDenied", "the connection's credentials may not list bucket 'docs' on S3"),
        ("PermanentRedirect", "bucket 'docs' on S3 connection 'aws' is in another region"),
        ("SlowDown", "cannot list bucket 'docs' on S3 connection 'aws': SlowDown"),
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

    s3 = S3Access({"aws": S3Connection.from_config("aws", S3ConnectionConfig(), {})})
    monkeypatch.setattr(s3, "_client", lambda _connection: Client())
    with pytest.raises(InvalidInputError) as raised:
        await s3.check(configuration("docs", "aws"))
    assert raised.value.message.startswith(message)


async def test_a_check_that_takes_too_long_gives_up(monkeypatch: pytest.MonkeyPatch) -> None:
    class Client:
        async def __aenter__(self) -> Client:
            return self

        async def __aexit__(self, *_: object) -> None:
            pass

        async def list_objects_v2(self, **_: object) -> None:
            await asyncio.sleep(10)

    connection = S3Connection.from_config("slow", S3ConnectionConfig(), {})
    s3 = S3Access({"slow": connection}, deadline_seconds=0.05)
    monkeypatch.setattr(s3, "_client", lambda _connection: Client())
    with pytest.raises(InvalidInputError) as raised:
        await s3.check(configuration("docs", "slow"))
    assert raised.value.message == "cannot reach bucket 'docs' on S3 connection 'slow'"


def test_reads_the_connection_from_config_and_environment() -> None:
    config = S3ConnectionConfig(
        endpoint_url="https://s3.example.com/",
        access_key_id_env="K",
        secret_access_key_env="S",
        session_token_env="T",
    )
    connection = S3Connection.from_config("c", config, {"K": "k", "S": "s", "T": "t"})
    assert connection == S3Connection(
        id="c",
        endpoint_url="https://s3.example.com",
        region="us-east-1",
        credentials=S3Credentials("k", "s", "t"),
    )
    no_keys = S3Connection.from_config("aws", S3ConnectionConfig(), {"AWS_REGION": "eu-west-1"})
    assert (no_keys.credentials, no_keys.region) == (None, "eu-west-1")
    no_token = S3Connection.from_config("c", config, {"K": "k", "S": "s"})
    assert (no_token.credentials, no_token.missing_env) == (None, "T")
    explicit = S3Connection.from_config("r", S3ConnectionConfig(region="ap-1"), {"AWS_REGION": "x"})
    assert explicit.region == "ap-1"


async def test_no_credentials_at_all(monkeypatch: pytest.MonkeyPatch, s3_server: S3Server) -> None:
    for name in ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_PROFILE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", "/nonexistent")
    monkeypatch.setenv("AWS_CONFIG_FILE", "/nonexistent")
    monkeypatch.setenv("AWS_EC2_METADATA_DISABLED", "true")
    connection = S3Connection.from_config(
        "anon", S3ConnectionConfig(endpoint_url=s3_server.endpoint_url), {}
    )
    with pytest.raises(InvalidInputError, match="S3 connection 'anon' has no credentials"):
        await S3Access({"anon": connection}).check(configuration("docs", "anon"))
