.PHONY: install test lint format demo

install:
	uv sync --extra dev --extra tuning --extra tracking

test:
	uv run pytest

lint:
	uv run ruff check .

format:
	uv run ruff format .

demo:
	uv run tsml train-demo --config configs/experiments/demo.yaml
