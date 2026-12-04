import json
from pathlib import Path

import pytest

from okb.cli import main


def test_check_config(repo_root: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["-c", str(repo_root / "okb.example.toml"), "check-config"]) == 0
    assert "ok (3 embedding models, 1 rerank models, 1 vector stores)" in capsys.readouterr().out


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


@pytest.mark.parametrize("level", ["trace", "okb=debug"])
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
