#!/bin/sh
# Run the same checks as CI: lockfile freshness, lint, formatting, strict type
# checking, and the offline test suite with coverage.
#
#   scripts/check.sh
set -eu

uv lock --check
uv run --frozen --extra trace --extra dev ruff check .
uv run --frozen --extra trace --extra dev ruff format --check .
uv run --frozen --extra trace --extra dev mypy src
uv run --frozen --extra trace --extra dev pytest --cov=canyonbench --cov-report=term-missing
