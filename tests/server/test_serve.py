"""Runs the real `okb serve` process."""

import signal
import subprocess
import sys
from pathlib import Path

import pytest


@pytest.mark.parametrize("stop", [signal.SIGTERM, signal.SIGINT])
def test_graceful_stop_exits_zero(repo_root: Path, tmp_path: Path, stop: signal.Signals) -> None:
    config = tmp_path / "okb.toml"
    config.write_text(
        (repo_root / "okb.example.toml")
        .read_text(encoding="utf-8")
        .replace('bind = "127.0.0.1:8080"', 'bind = "127.0.0.1:0"')
    )
    with subprocess.Popen(  # noqa: S603 (fixed arguments)
        [sys.executable, "-m", "okb", "-c", str(config), "serve"],
        stderr=subprocess.PIPE,
        text=True,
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
