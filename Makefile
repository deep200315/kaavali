SECRET_ENV ?= ../.env.azure

.PHONY: install lint typecheck test test-live coverage secret-scan validate eval-gate check run web web-build demo baselines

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

secret-scan:
	uv run python -m kaavali.core.secret_scan --env-file $(SECRET_ENV)

# Every committed experiment record (ENGINEERING.md §11), with the Azure keys as canaries.
validate:
	RUNLOG_ENV_AZURE_PATH=$(SECRET_ENV) uv run runlog validate-all results

# EVALS.md's regression gate (evals/thresholds.yaml): re-score the committed runs with the
# current checkers, re-run the offline suites (fakes only) against their pinned numbers.
eval-gate:
	uv run kaavali eval-gate

check: lint typecheck coverage validate eval-gate secret-scan
	@echo "make check: all passed"

run:
	uv run kaavali serve

web:
	cd web && npm run dev

web-build:
	cd web && npm run build

demo:
	uv run kaavali demo

baselines:
	uv run kaavali baselines
