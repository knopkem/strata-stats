from __future__ import annotations

import argparse
import sys

from .config import load_settings


def _benchmarks(args: argparse.Namespace) -> None:
    from .benchmark.docs import fetch_docs_reports
    from .benchmark.registry import build_registry

    settings = load_settings()
    fetch_docs_reports(settings, force=args.force, limit=args.limit)
    if args.registry:
        build_registry(settings)


def _registry(args: argparse.Namespace) -> None:
    from .benchmark.registry import build_registry

    build_registry(
        load_settings(),
        llm=getattr(args, "llm", False),
        check=getattr(args, "check", False),
        llm_threshold=getattr(args, "threshold", 0.9),
    )


def _prices(args: argparse.Namespace) -> None:
    from .prices.hwindex import update_prices

    update_prices(load_settings(), force=not getattr(args, "cached", False))


def _export(_: argparse.Namespace) -> None:
    from .benchmark.aggregate import build_site_data

    build_site_data(load_settings())


def _github(args: argparse.Namespace) -> None:
    from .benchmark.github import collect_issues, collect_issues_search

    settings = load_settings()
    if args.all or args.search:
        collect_issues_search(settings, limit=0 if args.all else args.limit)
    else:
        collect_issues(settings, limit=args.limit, force=args.force)


def _extract(args: argparse.Namespace) -> None:
    from .benchmark.llm import extract_cached_issues

    extract_cached_issues(
        load_settings(),
        limit=args.limit,
        only_missing=not args.all,
        force=args.force,
        benchmark_only=not args.any_issue,
        dry_run=args.dry_run,
    )


def _all(args: argparse.Namespace) -> None:
    _benchmarks(args)
    _registry(args)
    _prices(args)
    _export(args)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="strata-stats", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    benchmarks = sub.add_parser("benchmarks", help="parse docs/bench-results into observations")
    benchmarks.add_argument("--force", action="store_true", help="refetch cached files")
    benchmarks.add_argument("--limit", type=int, help="only parse the first N folders")
    benchmarks.add_argument(
        "--no-registry",
        dest="registry",
        action="store_false",
        help="do not rebuild the GPU registry",
    )
    benchmarks.set_defaults(func=_benchmarks, registry=True)

    registry = sub.add_parser(
        "registry", help="build config/gpus.yml from observations and HWIndex"
    )
    registry.add_argument(
        "--check",
        action="store_true",
        help="exit non-zero when unresolved duplicate-looking GPUs remain",
    )
    registry.add_argument(
        "--llm",
        action="store_true",
        help="ask the local LLM to adjudicate possible duplicate GPUs",
    )
    registry.add_argument(
        "--threshold",
        type=float,
        default=0.9,
        help="minimum LLM confidence for an automatic merge (default: 0.9)",
    )
    registry.set_defaults(func=_registry)

    prices = sub.add_parser("prices", help="fetch HWIndex and update price snapshots")
    prices.add_argument("--cached", action="store_true", help="use the cached HWIndex JSON")
    prices.set_defaults(func=_prices)

    export = sub.add_parser("export", help="aggregate and write the site JSON")
    export.set_defaults(func=_export)

    github = sub.add_parser(
        "github", help="cache recent benchmark issues and pull requests for extraction"
    )
    github.add_argument("--limit", type=int, default=50)
    github.add_argument(
        "--all", action="store_true", help="full benchmark-title backfill via search"
    )
    github.add_argument(
        "--search", action="store_true", help="use the search backfill instead of the recent list"
    )
    github.add_argument("--force", action="store_true")
    github.set_defaults(func=_github)

    extract = sub.add_parser("extract", help="LLM-extract cached issues and pull requests")
    extract.add_argument("--limit", type=int, help="only extract the first N candidates")
    extract.add_argument(
        "--all",
        action="store_true",
        help="re-extract issues that already have deterministic observations",
    )
    extract.add_argument(
        "--force",
        action="store_true",
        help="ignore cached LLM responses and call the endpoint again",
    )
    extract.add_argument(
        "--any-issue",
        action="store_true",
        help=(
            "include cached issues whose titles are not benchmark reports "
            "(pull requests are always included)"
        ),
    )
    extract.add_argument(
        "--dry-run",
        action="store_true",
        help="show candidate issues without calling the endpoint",
    )
    extract.set_defaults(func=_extract)

    all_cmd = sub.add_parser("all", help="benchmarks + registry + prices + export")
    all_cmd.add_argument("--force", action="store_true")
    all_cmd.add_argument("--limit", type=int)
    all_cmd.add_argument("--no-registry", dest="registry", action="store_false")
    all_cmd.set_defaults(func=_all, registry=True)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        args.func(args)
    except Exception as exc:  # noqa: BLE001 - CLI boundary
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
