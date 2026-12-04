from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture
def repo_root() -> Path:
    return ROOT


@pytest.fixture
def example_toml() -> str:
    return (ROOT / "okb.example.toml").read_text(encoding="utf-8")
