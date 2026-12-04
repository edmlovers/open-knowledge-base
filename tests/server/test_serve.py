"""Runs the real `okb` process."""

import signal
import subprocess
import sys
from pathlib import Path

import pytest

from okb.control_plane.app_db import migrations
from tests.conftest import store_a_knowledge_base


def write_config(repo_root: Path, tmp_path: Path) -> Path:
    config = tmp_path / "okb.toml"
    config.write_text(
        (repo_root / "okb.example.toml")
        .read_text(encoding="utf-8")
        .replace('bind = "127.0.0.1:8080"', 'bind = "127.0.0.1:0"')
    )
    return config


def okb(config: Path, *args: str) -> list[str]:
    return [sys.executable, "-m", "okb", "-c", str(config), *args]


@pytest.mark.parametrize("stop", [signal.SIGTERM, signal.SIGINT])
def test_graceful_stop_exits_zero(
    repo_root: Path, tmp_path: Path, app_db_url: str, stop: signal.Signals
) -> None:
    config = write_config(repo_root, tmp_path)
    env = {"APP_DATABASE_URL": app_db_url, "VECTOR_DATABASE_URL": app_db_url}
    run_env = {"PATH": "/usr/bin:/bin", **env}
    migrated = subprocess.run(  # noqa: S603 (fixed arguments)
        okb(config, "migrate"), env=run_env, capture_output=True, text=True, check=False
    )
    assert migrated.returncode == 0, migrated.stderr
    assert f"{len(migrations())} migration(s) applied" in migrated.stdout

    with subprocess.Popen(  # noqa: S603 (fixed arguments)
        okb(config, "serve"), env=run_env, stderr=subprocess.PIPE, text=True
    ) as proc:
        try:
            assert proc.stderr is not None
            for line in proc.stderr:
                if "Application startup complete" in line:
                    break
            else:
                pytest.fail(f"server did not start, exit {proc.wait()}")
            proc.send_signal(stop)
            assert proc.wait(timeout=10) == 0
        finally:
            proc.kill()


def test_refuses_to_serve_an_unmigrated_app_database(
    repo_root: Path, tmp_path: Path, app_db_url: str
) -> None:
    config = write_config(repo_root, tmp_path)
    env = {"PATH": "/usr/bin:/bin", "APP_DATABASE_URL": app_db_url, "VECTOR_DATABASE_URL": "x"}
    result = subprocess.run(  # noqa: S603 (fixed arguments)
        okb(config, "serve"), env=env, capture_output=True, text=True, check=False
    )
    assert result.returncode == 1
    assert "the app database has not been migrated; run `okb migrate`" in result.stderr


async def test_refuses_to_serve_when_a_model_in_use_changed(
    repo_root: Path, tmp_path: Path, app_db_url: str
) -> None:
    await store_a_knowledge_base(app_db_url)
    config = write_config(repo_root, tmp_path)
    config.write_text(config.read_text().replace("dimensions = 1536", "dimensions = 512"))
    env = {"PATH": "/usr/bin:/bin", "APP_DATABASE_URL": app_db_url, "VECTOR_DATABASE_URL": "x"}
    result = subprocess.run(  # noqa: S603 (fixed arguments)
        okb(config, "serve"), env=env, capture_output=True, text=True, check=False
    )
    assert result.returncode == 1
    assert (
        "  - 'openai-small', used by 1 knowledge base (docs): dimensions changed from 1536 to 512"
        in result.stderr
    )
