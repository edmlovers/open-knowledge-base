# Developer tasks. Every check here also runs in CI.

.PHONY: install fmt lint typecheck arch deps test openapi check serve

install:  ## Install dependencies and the git hooks
	uv sync
	uv run pre-commit install

fmt:  ## Format and auto-fix
	uv run ruff format .
	uv run ruff check --fix .

lint:
	uv run ruff format --check .
	uv run ruff check .

typecheck:
	uv run mypy

arch:  ## Layering rules, see [tool.importlinter] in pyproject.toml
	uv run lint-imports

deps:  ## Unused, missing or misplaced dependencies
	uv run deptry src

test:
	uv run pytest --cov

openapi:  ## Regenerate ui/openapi.json from the server code
	uv run okb openapi > ui/openapi.json.tmp && mv ui/openapi.json.tmp ui/openapi.json

check: lint typecheck arch deps test

serve:
	uv run okb serve
