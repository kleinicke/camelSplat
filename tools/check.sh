#!/bin/sh
# Lint, format and type checks; run before every commit. Any finding fails.
set -e
cd "$(dirname "$0")/.."
uv run ruff check .
uv run ruff format --check .
uv run ty check
