.PHONY: install test lint format build
install:
	uv sync --locked
test:
	uv run --locked pytest --cov=quakecoord --cov-report=term-missing
lint:
	uv run --locked ruff check .
	uv run --locked ruff format --check .
format:
	uv run --locked ruff format .
build:
	uv build
