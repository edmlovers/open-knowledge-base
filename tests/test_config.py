import pytest

from okb.config import AppConfig
from okb.core.errors import ConfigError

MINIMAL = """
version = 1
[app_db]
url_env = "APP_DATABASE_URL"
"""


def test_example_config_is_valid(example_toml: str) -> None:
    config = AppConfig.from_toml_str(example_toml)
    assert config.embedding_model("openai-small") is not None
    assert (config.server.host, config.server.port) == ("127.0.0.1", 8080)


def test_rejects_unknown_fields() -> None:
    with pytest.raises(ConfigError, match="surprise"):
        AppConfig.from_toml_str("surprise = true\n" + MINIMAL)


def test_rejects_unknown_provider_reference() -> None:
    with pytest.raises(ConfigError, match="unknown provider"):
        AppConfig.from_toml_str(
            MINIMAL
            + """
            [[embedding_models]]
            id = "m"
            provider = "missing"
            model = "x"
            dimensions = 8
            """
        )


def test_rejects_unsupported_version() -> None:
    with pytest.raises(ConfigError, match="unsupported config version 2"):
        AppConfig.from_toml_str(MINIMAL.replace("version = 1", "version = 2"))


@pytest.mark.parametrize("bind", ["localhost:8080", "127.0.0.1", "127.0.0.1:99999", "::1:80"])
def test_rejects_invalid_bind(bind: str) -> None:
    with pytest.raises(ConfigError, match=r"server\.bind"):
        AppConfig.from_toml_str(MINIMAL + f'[server]\nbind = "{bind}"\n')


def test_accepts_ipv6_bind() -> None:
    config = AppConfig.from_toml_str(MINIMAL + '[server]\nbind = "[::1]:9000"\n')
    assert (config.server.host, config.server.port) == ("::1", 9000)


@pytest.mark.parametrize("value", ["true", '"1536"', "8.0"])
def test_rejects_wrongly_typed_values_instead_of_coercing(value: str) -> None:
    with pytest.raises(ConfigError, match=r"embedding_models\.0\.dimensions"):
        AppConfig.from_toml_str(
            MINIMAL
            + f"""
            [providers.p]
            kind = "openai_compatible"
            base_url = "http://x/v1"
            [[embedding_models]]
            id = "m"
            provider = "p"
            model = "x"
            dimensions = {value}
            """
        )


def test_rejects_version_as_string() -> None:
    with pytest.raises(ConfigError, match="version"):
        AppConfig.from_toml_str(MINIMAL.replace("version = 1", 'version = "1"'))


def test_reads_s3_connections() -> None:
    config = AppConfig.from_toml_str(
        MINIMAL
        + """
[s3_connections.minio]
endpoint_url = "http://127.0.0.1:9000/"
access_key_id_env = "K"
secret_access_key_env = "S"
"""
    )
    minio = config.s3_connections["minio"]
    assert (minio.endpoint_url, minio.access_key_id_env, minio.region) == (
        "http://127.0.0.1:9000",
        "K",
        None,
    )


@pytest.mark.parametrize(
    ("entry", "message"),
    [
        ('endpoint_url = "minio:9000"', "must be an http:// or https:// URL"),
        ('endpoint_url = "http://user:pw@minio:9000"', "must not carry"),
        ('access_key_id_env = "K"', "set both access_key_id_env and secret_access_key_env"),
        ('session_token_env = "T"', "session_token_env needs access_key_id_env"),
        ('url = "http://x"', "Extra inputs are not permitted"),
    ],
)
def test_rejects_bad_s3_connections(entry: str, message: str) -> None:
    with pytest.raises(ConfigError, match=message):
        AppConfig.from_toml_str(MINIMAL + f"[s3_connections.bad]\n{entry}\n")
