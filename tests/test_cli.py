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
