# dealerflow — common tasks
# `make help` lists everything.

PYTHON ?= python3
VENV   ?= .venv
BIN     = $(VENV)/bin

.DEFAULT_GOAL := help
.PHONY: help venv install install-all test test-fast lint format typecheck check clean \
        analyze snapshot watch calendar report coverage strategy serve web-assets \
        docker-build docker-up docker-down docker-logs diagram

help:  ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) \
	  | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-14s\033[0m %s\n", $$1, $$2}'

venv:  ## Create the virtualenv
	$(PYTHON) -m venv $(VENV)
	$(BIN)/python -m pip install --upgrade pip

install: venv  ## Install the package plus dev tools (editable)
	$(BIN)/python -m pip install -e ".[dev]"

install-all: venv  ## Install with every optional extra (incl. the web app)
	$(BIN)/python -m pip install -e ".[all]"
	$(BIN)/dealerflow vendor-assets

test:  ## Run the full test suite
	$(BIN)/pytest -q

test-fast:  ## Run tests, stopping at the first failure
	$(BIN)/pytest -x -q

coverage:  ## Run tests with a coverage report
	$(BIN)/pytest --cov=dealerflow --cov-report=term-missing --cov-report=html -q
	@echo "HTML report: htmlcov/index.html"

lint:  ## Lint with ruff
	$(BIN)/ruff check src tests

format:  ## Auto-format and fix imports
	$(BIN)/ruff format src tests
	$(BIN)/ruff check --fix src tests

typecheck:  ## Type-check with mypy (strict)
	$(BIN)/mypy

check: lint typecheck test  ## Lint + typecheck + test (what CI runs)

analyze:  ## Analyze a symbol: make analyze SYM=SPX
	$(BIN)/dealerflow analyze $(or $(SYM),SPX)

diagram:  ## Regenerate docs/architecture.{vsdx,svg,png}
	$(BIN)/python scripts/generate_architecture.py

serve:  ## Run the interactive web app at localhost:8765
	$(BIN)/dealerflow serve --open

web-assets:  ## Download the web UI's front-end libraries
	$(BIN)/dealerflow vendor-assets

docker-build:  ## Build the deployment image
	docker compose build

docker-up:  ## Start web + watch + nginx
	docker compose up -d

docker-down:  ## Stop the stack
	docker compose down

docker-logs:  ## Follow the app logs
	docker compose logs -f web watch

strategy:  ## Candidate structures for a symbol: make strategy SYM=SPX
	$(BIN)/dealerflow strategy $(or $(SYM),SPX)

snapshot:  ## Store chains for the whole watchlist
	$(BIN)/dealerflow snapshot

watch:  ## Start the monitoring loop
	$(BIN)/dealerflow watch

calendar:  ## Print the expiration calendar
	$(BIN)/dealerflow calendar

report:  ## Write an HTML report: make report SYM=SPX
	$(BIN)/dealerflow report $(or $(SYM),SPX) --format html

clean:  ## Remove caches and build artifacts (leaves data/ and output/ alone)
	rm -rf build dist .pytest_cache .mypy_cache .ruff_cache htmlcov .coverage
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
	find . -type d -name '*.egg-info' -prune -exec rm -rf {} +
