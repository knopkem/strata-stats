from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx

from ..config import CACHE_DIR, DATA_DIR, Settings, env
from ..models import Observation
from .docs import parse_community_readme

API = "https://api.github.com"
USER_AGENT = "strata-stats/0.1 (+https://github.com/)"
CANDIDATE_MARKERS = (
    "benchmark",
    "tok/s",
    "tokens/s",
    "prompt t/s",
    "decode t/s",
    "prompt tok/s",
    "decode tok/s",
    "strata bench",
    "strata_bench",
    "## results",
    "## hardware",
)


def _client() -> httpx.Client:
    headers = {"User-Agent": USER_AGENT, "Accept": "application/vnd.github+json"}
    token = env("GITHUB_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return httpx.Client(headers=headers, timeout=30, follow_redirects=True)


def _state_path() -> Path:
    return DATA_DIR / "github-state.json"


def _read_state() -> dict[str, Any]:
    path = _state_path()
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}


def _write_state(state: dict[str, Any]) -> None:
    _state_path().parent.mkdir(parents=True, exist_ok=True)
    _state_path().write_text(json.dumps(state, indent=1), encoding="utf-8")


def is_candidate(issue: dict[str, Any]) -> bool:
    text = f"{issue.get('title') or ''}\n{issue.get('body') or ''}".lower()
    return any(marker in text for marker in CANDIDATE_MARKERS)


def _cache_issue(issue: dict[str, Any], comments: list[dict[str, Any]]) -> Path:
    path = CACHE_DIR / "issues" / f"{issue['number']}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "number": issue["number"],
        "title": issue.get("title") or "",
        "state": issue.get("state"),
        "created_at": issue.get("created_at"),
        "updated_at": issue.get("updated_at"),
        "closed_at": issue.get("closed_at"),
        "html_url": issue.get("html_url"),
        "body": issue.get("body") or "",
        "labels": [label.get("name") for label in issue.get("labels") or []],
        "comments": [
            {
                "id": comment.get("id"),
                "user": (comment.get("user") or {}).get("login"),
                "created_at": comment.get("created_at"),
                "updated_at": comment.get("updated_at"),
                "body": comment.get("body") or "",
                "html_url": comment.get("html_url"),
            }
            for comment in comments
        ],
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    return path


def load_cached_issues() -> list[dict[str, Any]]:
    directory = CACHE_DIR / "issues"
    if not directory.exists():
        return []
    issues: list[dict[str, Any]] = []
    for path in sorted(directory.glob("*.json")):
        try:
            issues.append(json.loads(path.read_text(encoding="utf-8")))
        except json.JSONDecodeError:
            continue
    issues.sort(key=lambda item: item.get("updated_at") or "", reverse=True)
    return issues


def issue_text(issue: dict[str, Any]) -> str:
    comments = issue.get("comments") or []
    parts = [f"# {issue.get('title') or ''}", issue.get("body") or ""]
    for comment in comments:
        parts.append(
            f"\n## Comment by {comment.get('user') or 'unknown'}\n{comment.get('body') or ''}"
        )
    return "\n".join(parts)


def deterministic_observations(issues: list[dict[str, Any]]) -> list[Observation]:
    out: list[Observation] = []
    for issue in issues:
        text = issue_text(issue)
        observation = parse_community_readme(
            text,
            folder=f"issue-{issue['number']}",
            source_url=str(issue.get("html_url") or ""),
        )
        if observation is None:
            continue
        observation = observation.model_copy(
            update={
                "id": f"issue-{issue['number']}",
                "source": "issue",
                "title": issue.get("title") or observation.title,
                "reported_at": observation.reported_at or (issue.get("created_at") or "")[:10],
                "tier": "ad_hoc" if observation.tier == "community" else observation.tier,
                "notes": "deterministic parse from issue body/comments",
            }
        )
        out.append(observation)
    return out


def collect_issues_search(
    settings: Settings,
    query: str = "benchmark in:title",
    limit: int = 0,
) -> list[dict[str, Any]]:
    """Initial backfill via the search API.

    The repository is large enough that listing every issue hits the REST
    1,000-result pagination cap. Searching benchmark titles returns <1,000
    results and includes the full issue body, so it is the efficient backfill
    path. Incremental updates still use the issues endpoint with ``since``.
    """
    per_page = 100
    collected: list[dict[str, Any]] = []
    latest_updated = _read_state().get("last_sync_at")
    total = None
    page = 1
    with _client() as client:
        while True:
            response = client.get(
                f"{API}/search/issues",
                params={
                    "q": f"repo:{settings.repo} {query}",
                    "per_page": per_page,
                    "page": page,
                    "sort": "created",
                    "order": "asc",
                },
            )
            response.raise_for_status()
            payload = response.json()
            if total is None:
                total = int(payload.get("total_count") or 0)
                print(f"github: search found {total} issues")
            items = payload.get("items") or []
            if not items:
                break
            for issue in items:
                if issue.get("pull_request"):
                    continue
                _cache_issue(issue, [])
                collected.append(issue)
                updated = issue.get("updated_at") or ""
                if updated and (latest_updated is None or updated > latest_updated):
                    latest_updated = updated
            if limit and len(collected) >= limit:
                break
            if total is not None and page * per_page >= total:
                break
            if total is None or total > 1000:
                # Keep the run bounded if the query result set grows past the
                # search API limit; a date-partitioned crawler is the next step.
                if page >= 10:
                    break
            page += 1

    if latest_updated:
        state = _read_state()
        state["last_sync_at"] = latest_updated
        state["last_run_at"] = datetime.now(tz=UTC).isoformat(timespec="seconds")
        state["last_collected"] = len(collected)
        _write_state(state)

    print(f"github: cached {len(collected)} benchmark issues from search")
    observations = deterministic_observations(load_cached_issues())
    DATA_DIR.joinpath("benchmarks").mkdir(parents=True, exist_ok=True)
    path = DATA_DIR / "benchmarks" / "issue-observations.jsonl"
    with path.open("w", encoding="utf-8") as fh:
        for observation in observations:
            fh.write(observation.model_dump_json() + "\n")
    print(f"github: deterministic parser produced {len(observations)} reports")
    return collected


def collect_issues(
    settings: Settings,
    limit: int = 50,
    force: bool = False,
    parse: bool = True,
) -> list[dict[str, Any]]:
    state = _read_state()
    since = None if force else state.get("last_sync_at")
    token = env("GITHUB_TOKEN")
    all_pages = limit <= 0
    per_page = 100 if all_pages else min(100, max(1, limit))
    pages = 0 if all_pages else max(1, (limit + per_page - 1) // per_page)
    collected: list[dict[str, Any]] = []
    latest_updated = state.get("last_sync_at")

    with _client() as client:
        page = 1
        while True:
            params: dict[str, Any] = {
                "state": "all",
                "per_page": per_page,
                "page": page,
                "sort": "updated",
                "direction": "desc",
            }
            if since:
                params["since"] = since
            response = client.get(f"{API}/repos/{settings.repo}/issues", params=params)
            response.raise_for_status()
            batch = response.json()
            if not batch:
                break
            for issue in batch:
                if issue.get("pull_request"):
                    continue
                if not is_candidate(issue):
                    continue
                comments: list[dict[str, Any]] = []
                if token:
                    comments_response = client.get(
                        f"{API}/repos/{settings.repo}/issues/{issue['number']}/comments",
                        params={"per_page": 100},
                    )
                    if comments_response.is_success:
                        comments = comments_response.json()
                _cache_issue(issue, comments)
                collected.append(issue)
                updated = issue.get("updated_at") or ""
                if updated and (latest_updated is None or updated > latest_updated):
                    latest_updated = updated
            if not all_pages and page >= pages:
                break
            page += 1

    if latest_updated:
        state["last_sync_at"] = latest_updated
        state["last_run_at"] = datetime.now(tz=UTC).isoformat(timespec="seconds")
        state["last_collected"] = len(collected)
        _write_state(state)

    print(f"github: cached {len(collected)} candidate issues (since={since or 'initial'})")
    if parse:
        observations = deterministic_observations(load_cached_issues())
        DATA_DIR.joinpath("benchmarks").mkdir(parents=True, exist_ok=True)
        path = DATA_DIR / "benchmarks" / "issue-observations.jsonl"
        with path.open("w", encoding="utf-8") as fh:
            for observation in observations:
                fh.write(observation.model_dump_json() + "\n")
        print(f"github: deterministic parser produced {len(observations)} reports")
    return collected
