#!/usr/bin/env bash
set -euo pipefail

# Local benchmark update. Prices are refreshed separately by the GitHub Actions
# workflow. Run this from the repository root, ideally from launchd/cron.

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

git pull --rebase --autostash origin main

uv run strata-stats github --limit 100
if [[ -n "${OPENAI_BASE_URL:-}" ]]; then
  # A missing local model must not block the deterministic docs/price pipeline.
  if ! uv run strata-stats extract; then
    echo "LLM extraction failed; continuing with deterministic benchmark updates." >&2
  fi
else
  echo "OPENAI_BASE_URL is not set; skipping LLM extraction (deterministic issue parsing only)."
fi

uv run strata-stats benchmarks
uv run strata-stats registry
uv run strata-stats export

if [[ -z "$(git status --porcelain -- data/benchmarks data/registry config/gpus.yml web/static/data)" ]]; then
  echo "No benchmark changes."
  exit 0
fi

git add data/benchmarks data/registry config/gpus.yml web/static/data
git commit -m "data(benchmarks): update $(date -u +%F)"
git push origin main
