.PHONY: install lint typecheck test run web web-build demo

install:
	uv sync
	cd web && npm install

lint:
	uv run ruff check src tests
	uv run ruff format --check src tests

typecheck:
	uv run mypy

test:
	uv run pytest

run:
	uv run uvicorn kaavali.main:app --reload --port 8004

web:
	cd web && npm run dev

web-build:
	cd web && npm run build

demo:
	uv run kaavali demo
