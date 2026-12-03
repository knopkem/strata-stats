.PHONY: install prices benchmarks export site dev test check update

install:
	uv sync --extra dev
	cd web && pnpm install

prices:
	uv run strata-stats prices

benchmarks:
	uv run strata-stats benchmarks

export:
	uv run strata-stats export

site: export
	cd web && pnpm build

dev:
	cd web && pnpm dev

test:
	uv run pytest

check:
	uv run ruff check src tests
	cd web && pnpm check

update: benchmarks prices export
