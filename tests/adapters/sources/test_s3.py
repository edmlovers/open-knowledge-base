"""The S3 access check against AWS Emulator, which checks signatures like S3."""

import asyncio
import hashlib
import socket
from typing import Any

import pytest
from botocore.exceptions import ClientError

from okb.adapters.sources.s3 import S3Access, S3Connection, S3Credentials, S3Source
from okb.config import AppConfig, S3ConnectionConfig
from okb.core.errors import InvalidInputError, ParseError, StorageError
from okb.core.model import DataSourceConfiguration
from okb.core.source import DocumentSource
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
    await access(s3_server).check(configuration(bucket, inclusionPrefixes=["docs/"]))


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


# ------------------------------------------------------------------ sync --


async def listing(source: DocumentSource) -> list[list[str]]:
    """Keys per page."""
    pages, cursor = [], None
    while True:
        page = await source.list(cursor)
        pages.append([o.uri.split("/", 3)[3] for o in page.objects])
        if page.next_cursor is None:
            return pages
        cursor = page.next_cursor


async def test_lists_documents_page_by_page(s3_server: S3Server, bucket: str) -> None:
    s3_server.put(
        bucket,
        {
            "docs/a.txt": "a",
            "docs/b.md": "b",
            "docs/a.txt.metadata.json": "{}",
            "docs/folder/": "",
            "docs/faq/c.txt": "c",
            "faq/d.txt": "d",
            "other/e.txt": "e",
        },
    )
    s3 = access(s3_server)
    s3.page_size = 2
    async with s3.open(configuration(bucket, inclusionPrefixes=["docs/"])) as source:
        # The sidecar and the folder marker take room in the pages.
        assert await listing(source) == [["docs/a.txt"], ["docs/b.md", "docs/faq/c.txt"], []]
    async with s3.open(configuration(bucket)) as source:
        everything = [key for page in await listing(source) for key in page]
    assert sorted(everything) == [
        "docs/a.txt",
        "docs/b.md",
        "docs/faq/c.txt",
        "faq/d.txt",
        "other/e.txt",
    ]


async def test_the_etag_is_the_version(s3_server: S3Server, bucket: str) -> None:
    s3_server.put(bucket, {"a.txt": "hello"})
    async with access(s3_server).open(configuration(bucket)) as source:
        listed = (await source.list(None)).objects[0]
        fetched = await source.fetch(listed.uri, max_bytes=1000)
    assert listed.version == fetched.version == hashlib.md5(b"hello").hexdigest()  # noqa: S324
    assert (listed.uri, listed.size) == (f"s3://{bucket}/a.txt", 5)
    assert fetched.data == b"hello"


def md5(data: str) -> str:
    return hashlib.md5(data.encode()).hexdigest()  # noqa: S324 (S3's ETag)


@pytest.mark.parametrize("page_size", [1, 2, 3, 1000])
async def test_a_metadata_file_counts_in_its_documents_version(
    s3_server: S3Server, bucket: str, page_size: int
) -> None:
    s3_server.put(
        bucket,
        {
            "a.txt": "a",
            "a.txt.bak": "bak",  # between a.txt and its metadata file
            "a.txt.metadata.json": "{}",
            "b.txt": "b",
            "orphan.txt.metadata.json": "{}",
            "z.txt": "z",
            "z.txt.metadata.json": '{"metadataAttributes": {}}',
        },
    )
    s3 = access(s3_server)
    s3.page_size = page_size
    async with s3.open(configuration(bucket)) as source:
        versions: dict[str, str] = {}
        cursor: str | None = None
        while True:
            page = await source.list(cursor)
            versions |= {o.uri.rsplit("/", 1)[1]: o.version for o in page.objects}
            if (cursor := page.next_cursor) is None:
                break
        fetched = await source.fetch(f"s3://{bucket}/a.txt", max_bytes=1000)
        plain = await source.fetch(f"s3://{bucket}/b.txt", max_bytes=1000)

    # Whichever page a metadata file is on.
    assert versions == {
        "a.txt": f"{md5('a')}+{md5('{}')}",
        "a.txt.bak": md5("bak"),
        "b.txt": md5("b"),
        "z.txt": f"{md5('z')}+{md5('{"metadataAttributes": {}}')}",
    }
    assert (fetched.version, fetched.data, fetched.metadata) == (versions["a.txt"], b"a", b"{}")
    assert (plain.version, plain.metadata) == (md5("b"), None)


async def test_a_metadata_file_larger_than_the_limit_is_not_read(
    s3_server: S3Server, bucket: str
) -> None:
    s3_server.put(bucket, {"a.txt": "a", "a.txt.metadata.json": " " * (10 * 1024 + 1)})
    async with access(s3_server).open(configuration(bucket)) as source:
        with pytest.raises(ParseError, match=r"metadata file is 10\.0 KiB; the limit is 10 KiB"):
            await source.fetch(f"s3://{bucket}/a.txt", max_bytes=1000)


async def test_fetch_errors(s3_server: S3Server, bucket: str) -> None:
    async with access(s3_server).open(configuration(bucket)) as source:
        with pytest.raises(InvalidInputError, match="no longer in bucket"):
            await source.fetch(f"s3://{bucket}/gone.txt", max_bytes=1000)
        with pytest.raises(InvalidInputError, match="is not in bucket"):
            await source.fetch("s3://elsewhere/a.txt", max_bytes=1000)
    with pytest.raises(InvalidInputError, match="unknown S3 connection"):
        async with access(s3_server).open(configuration(bucket, "nope")):
            pass


async def test_a_document_larger_than_the_limit_is_not_read(
    s3_server: S3Server, bucket: str
) -> None:
    s3_server.put(bucket, {"big.txt": "x" * 2000})
    async with access(s3_server).open(configuration(bucket)) as source:
        with pytest.raises(ParseError, match="the limit is"):
            await source.fetch(f"s3://{bucket}/big.txt", max_bytes=1000)


def failing_source() -> S3Source:
    s3 = configuration("docs").s3_configuration
    return S3Source(None, s3, "test")  # type: ignore[arg-type]  # no call reaches it


async def raising(code: str, status: int) -> None:
    response: Any = {"Error": {"Code": code}, "ResponseMetadata": {"HTTPStatusCode": status}}
    raise ClientError(response, "GetObject")


@pytest.mark.parametrize(
    ("code", "status"),
    [("SlowDown", 503), ("InternalError", 500), ("ServiceUnavailable", 503), ("Throttling", 400)],
)
async def test_throttling_and_server_failures_are_retryable(code: str, status: int) -> None:
    with pytest.raises(StorageError, match="is unavailable") as raised:
        await failing_source()._call(raising(code, status), "list")
    assert raised.value.retryable


async def test_a_failed_read_says_read() -> None:
    with pytest.raises(InvalidInputError) as raised:
        await failing_source()._call(raising("AccessDenied", 403), "read objects in")
    assert raised.value.message == (
        "the connection's credentials may not read objects in bucket 'docs' on S3 connection 'test'"
    )
    assert not raised.value.retryable


async def test_an_unreachable_endpoint_is_retryable() -> None:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    config = S3ConnectionConfig(
        endpoint_url=f"http://127.0.0.1:{port}", access_key_id_env="K", secret_access_key_env="S"
    )
    connection = S3Connection.from_config("down", config, {"K": "k", "S": "s"})
    async with S3Access({"down": connection}, sync_timeout_seconds=1).open(
        configuration("docs", "down")
    ) as source:
        with pytest.raises(StorageError) as raised:
            await source.list(None)
    assert raised.value.retryable
