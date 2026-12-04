from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent

SECRETS_AND_INTERNALS = [
    "OPENAI_API_KEY",
    "COHERE_API_KEY",
    "VECTOR_DATABASE_URL",
    "APP_DATABASE_URL",
    "_env",
    "http",
    "localhost",
    '"provider"',
    "search_query",
]
"""Strings from the example config that must never leave the server."""


def assert_no_leak(path: str, body: str) -> None:
    for s in SECRETS_AND_INTERNALS:
        assert s not in body, f"GET {path} leaks {s!r}: {body}"


@pytest.fixture
def repo_root() -> Path:
    return ROOT


@pytest.fixture
def example_toml() -> str:
    return (ROOT / "okb.example.toml").read_text(encoding="utf-8")
