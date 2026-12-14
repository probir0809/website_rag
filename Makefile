.DEFAULT_GOAL := help
UV ?= uv

.PHONY: help install fmt lint type test check ci

help: ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-10s\033[0m %s\n", $$1, $$2}'

install: ## Install deps + git hooks
	$(UV) sync
	$(UV) run pre-commit install

fmt: ## Auto-format and fix lint
	$(UV) run ruff format src tests
	$(UV) run ruff check --fix src tests

lint: ## Lint (no changes)
	$(UV) run ruff format --check src tests
	$(UV) run ruff check src tests

type: ## Strict type-check
	$(UV) run mypy src

test: ## Unit tests (offline)
	$(UV) run pytest -m "not integration"

check: ## Pre-flight: verify Qdrant / Gemini / Logfire credentials
	$(UV) run ragingest check

ci: lint type test ## Everything CI runs
