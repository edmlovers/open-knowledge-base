import asyncio
import json
from pathlib import Path

import pytest

from okb.cli import main
from tests.conftest import store_a_knowledge_base


@pytest.fixture(autouse=True)
def no_app_database(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """No app database unless a test names one: not from the developer's
    environment, nor from a `.env` in the working directory."""
    monkeypatch.delenv("APP_DATABASE_URL", raising=False)
    monkeypatch.chdir(tmp_path)


def test_check_config(repo_root: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["-c", str(repo_root / "okb.example.toml"), "check-config"]) == 0
    out = capsys.readouterr().out
    assert "ok (3 embedding models, 1 rerank models, 1 vector stores)" in out
    assert "app database: not checked: environment variable APP_DATABASE_URL is not set" in out


def test_check_config_skips_an_unreachable_app_database(
    repo_root: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("APP_DATABASE_URL", "postgresql://okb@127.0.0.1:1/x")
    assert main(["-c", str(repo_root / "okb.example.toml"), "check-config"]) == 0
    assert "app database: not checked: cannot reach it: " in capsys.readouterr().out


def test_check_config_skips_an_unmigrated_app_database(
    repo_root: Path,
    app_db_url: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("APP_DATABASE_URL", app_db_url)
    assert main(["-c", str(repo_root / "okb.example.toml"), "check-config"]) == 0
    assert "app database: not checked: the app database has not been migrated" in (
        capsys.readouterr().out
    )


def test_check_config_checks_the_stored_knowledge_bases(
    repo_root: Path,
    tmp_path: Path,
    app_db_url: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    asyncio.run(store_a_knowledge_base(app_db_url))
    monkeypatch.setenv("APP_DATABASE_URL", app_db_url)
    example = (repo_root / "okb.example.toml").read_text(encoding="utf-8")
    assert main(["-c", str(repo_root / "okb.example.toml"), "check-config"]) == 0
    assert "app database: ok, 1 knowledge base matches the config" in capsys.readouterr().out

    changed = tmp_path / "okb.toml"
    changed.write_text(example.replace('"text-embedding-3-small"', '"text-embedding-3-large"'))
    assert main(["-c", str(changed), "check-config"]) == 1
    assert (
        "model changed from 'text-embedding-3-small' to 'text-embedding-3-large'"
        in capsys.readouterr().err
    )


def test_bad_config_fails_with_a_message(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "okb.toml"
    path.write_text("version = 2\n[app_db]\nurl_env = 'X'\n")
    assert main(["-c", str(path), "check-config"]) == 1
    assert "unsupported config version 2" in capsys.readouterr().err


def test_missing_config_fails_with_a_message(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["-c", str(tmp_path / "nope.toml"), "check-config"]) == 1
    assert "cannot read" in capsys.readouterr().err


def test_prints_openapi(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["openapi"]) == 0
    assert json.loads(capsys.readouterr().out)["info"]["title"] == "okb control plane"


@pytest.mark.parametrize(
    "argv",
    [
        ["check-config", "-c", "{config}"],
        ["check-config", "--config", "{config}", "--log-json"],
        ["--log-json", "check-config", "-c", "{config}"],
    ],
)
def test_options_are_accepted_after_the_command(
    repo_root: Path, capsys: pytest.CaptureFixture[str], argv: list[str]
) -> None:
    config = str(repo_root / "okb.example.toml")
    assert main([a.format(config=config) for a in argv]) == 0
    assert ": ok (" in capsys.readouterr().out


def test_option_before_the_command_is_kept(
    repo_root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["-c", str(repo_root / "okb.example.toml"), "check-config"]) == 0
    assert "okb.example.toml: ok" in capsys.readouterr().out


# Not "trace": uvicorn registers that level when a server is configured in this process.
@pytest.mark.parametrize("level", ["loud", "okb=debug"])
def test_unknown_log_level_falls_back_to_info(
    repo_root: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    level: str,
) -> None:
    monkeypatch.setenv("OKB_LOG", level)
    assert main(["-c", str(repo_root / "okb.example.toml"), "check-config"]) == 0
    assert f"unknown OKB_LOG level {level!r}, using info" in capsys.readouterr().err


def test_check_config_runs_the_wiring_checks(
    repo_root: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr("okb.server.VECTOR_STORE_CAPABILITIES", {})
    assert main(["-c", str(repo_root / "okb.example.toml"), "check-config"]) == 1
    assert "no adapter for vector store kind(s): pgvector" in capsys.readouterr().err


def test_migrate_needs_the_app_database_url(
    repo_root: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.delenv("APP_DATABASE_URL", raising=False)
    monkeypatch.chdir(tmp_path)  # no .env here
    assert main(["-c", str(repo_root / "okb.example.toml"), "migrate"]) == 1
    assert "environment variable APP_DATABASE_URL is not set" in capsys.readouterr().err


def test_reads_a_dotenv_file_in_the_working_directory(
    repo_root: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.delenv("APP_DATABASE_URL", raising=False)
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".env").write_text("APP_DATABASE_URL=postgresql://okb@127.0.0.1:1/x\n")
    assert main(["-c", str(repo_root / "okb.example.toml"), "migrate"]) == 1
    # Got past the missing variable, to the connection.
    assert "storage error: app database" in capsys.readouterr().err


def test_vector_table_sql_prints_the_schema(
    repo_root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    config = str(repo_root / "okb.example.toml")
    argv = ["-c", config, "vector-table", "sql", "--table", "kb.docs"]
    assert main([*argv, "--embedding-model", "local-nomic", "--text-field", "body"]) == 0
    out = capsys.readouterr().out
    assert out.startswith("-- Knowledge base table for vector store 'main' (768 dimensions).")
    assert '"embedding" vector(768) NOT NULL' in out
    assert "to_tsvector('simple', \"body\")" in out
    assert out.rstrip().endswith("COMMIT;")


@pytest.mark.parametrize(
    ("args", "message"),
    [
        (["--embedding-model", "nope"], "unknown embedding model 'nope'"),
        (["--dimensions", "8", "--store", "nope"], "unknown vector store 'nope'"),
        (["--dimensions", "3000"], "pgvector can index 1 to 2000 dimensions"),
    ],
)
def test_vector_table_sql_rejects_bad_options(
    repo_root: Path, capsys: pytest.CaptureFixture[str], args: list[str], message: str
) -> None:
    config = str(repo_root / "okb.example.toml")
    assert main(["-c", config, "vector-table", "sql", "--table", "docs", *args]) == 1
    assert message in capsys.readouterr().err


@pytest.mark.parametrize(
    ("stores", "message"),
    [
        ("", "the config declares no vector store"),
        (
            (
                '[vector_stores.a]\nkind = "pgvector"\nurl_env = "A"\n'
                '[vector_stores.b]\nkind = "pgvector"\nurl_env = "B"\n'
            ),
            "choose one with --store",
        ),
    ],
)
def test_vector_table_sql_needs_one_store(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], stores: str, message: str
) -> None:
    path = tmp_path / "okb.toml"
    path.write_text(f"version = 1\n[app_db]\nurl_env = 'X'\n{stores}")
    assert main(["-c", str(path), "vector-table", "sql", "--table", "t", "--dimensions", "8"]) == 1
    assert message in capsys.readouterr().err


def test_vector_table_sql_apply_creates_a_usable_table(
    repo_root: Path,
    vector_db_url: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("VECTOR_DATABASE_URL", vector_db_url)
    config = str(repo_root / "okb.example.toml")
    argv = ["-c", config, "vector-table", "sql", "--table", "docs", "--dimensions", "8"]
    assert main([*argv, "--apply"]) == 0
    assert "created table public.docs in vector store 'main' (8 dimensions)" in (
        capsys.readouterr().out
    )
    # Running it again fails: the table exists.
    assert main([*argv, "--apply"]) == 1
    assert "already exists" in capsys.readouterr().err
