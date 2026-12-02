#!/usr/bin/env bash
#
# Run linters
#
set -x
uv lock --check
uv run ruff check --fix
uv run ruff format src/
uv run ty check src
uv run ty check tests
#uv run pylint src
