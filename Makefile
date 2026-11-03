.PHONY: install lint typecheck test test-live coverage secret-scan validate check run web web-build demo

install:
	uv sync
	cd web && npm install

lint:
	uv run ruff check src tests
	uv run ruff format --check src tests

typecheck:
	uv run mypy

# Every non-live test, network blocked. Live tests need --live (see test-live).
test:
	uv run pytest

# Real model calls: only with an agreed budget, e.g. KAAVALI_LIVE_HARD_LIMIT=<ledger + n>.
test-live:
	uv run pytest --live -m live

coverage:
	uv run pytest --cov=kaavali.core --cov-report=term-missing:skip-covered --cov-fail-under=80

SECRET_ENV ?= ../.env.azure
secret-scan:
	uv run python -m kaavali.core.secret_scan --env-file $(SECRET_ENV)

# Experiment records (ENGINEERING.md §11) are validated with runlog once it is adopted.
validate:
	@if [ -d results ]; then uv run runlog validate results/*/*; \
	else echo "validate: no committed results yet (runlog adoption waits for 00-runlog v0.1.0)"; fi

check: lint typecheck coverage validate secret-scan
	@echo "make check: all passed"

run:
	uv run kaavali serve

web:
	cd web && npm run dev

web-build:
	cd web && npm run build

demo:
	uv run kaavali demo
