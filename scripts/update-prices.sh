#!/usr/bin/env bash
set -euo pipefail

# Manual/local price refresh. The scheduled GitHub Actions workflow is the
# normal path; this script is useful for a first run or debugging.

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

uv run strata-stats prices
uv run strata-stats export
