from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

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


EntryKind = Literal["issue", "pull_request"]


def entry_kind(entry: dict[str, Any]) -> EntryKind:
    """Return ``pull_request`` for PRs and ``issue`` for regular issues.

    Raw REST entries carry a ``pull_request`` object, while cached entries store
    the kind explicitly.
    """
    if entry.get("kind") in {"issue", "pull_request"}:
        return entry["kind"]
    if entry.get("pull_request") or "/pull/" in str(entry.get("html_url") or ""):
        return "pull_request"
    return "issue"


def entry_id(entry: dict[str, Any]) -> str:
    prefix = "pr" if entry_kind(entry) == "pull_request" else "issue"
    return f"{prefix}-{entry['number']}"


def entry_source(entry: dict[str, Any]) -> EntryKind:
    return entry_kind(entry)


def observation_number(observation: Observation) -> int | None:
    """Return the GitHub number for issue/PR observations."""
    if observation.source not in {"issue", "pull_request"}:
        return None
    parts = observation.id.split("-")
    if len(parts) < 2 or parts[0] not in {"issue", "pr"}:
        return None
    number_text = parts[1]
    return int(number_text) if number_text.isdigit() else None


def is_candidate(issue: dict[str, Any]) -> bool:
    text = f"{issue.get('title') or ''}\n{issue.get('body') or ''}".lower()
    return any(marker in text for marker in CANDIDATE_MARKERS)


def _cache_issue(issue: dict[str, Any], comments: list[dict[str, Any]]) -> Path:
    path = CACHE_DIR / "issues" / f"{issue['number']}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    kind = entry_kind(issue)
    existing_comments: list[dict[str, Any]] = []
    if path.exists() and not comments:
        try:
            cached = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            cached = {}
        prior_comments = cached.get("comments")
        if isinstance(prior_comments, list):
            existing_comments = prior_comments
    normalized_comments = [
        {
            "id": comment.get("id"),
            "user": (comment.get("user") or {}).get("login"),
            "created_at": comment.get("created_at"),
            "updated_at": comment.get("updated_at"),
            "body": comment.get("body") or "",
            "html_url": comment.get("html_url"),
        }
        for comment in comments
    ]
    payload = {
        "number": issue["number"],
        "kind": kind,
        "title": issue.get("title") or "",
        "state": issue.get("state"),
        "created_at": issue.get("created_at"),
        "updated_at": issue.get("updated_at"),
        "closed_at": issue.get("closed_at"),
        "html_url": issue.get("html_url"),
        "body": issue.get("body") or "",
        "labels": [label.get("name") for label in issue.get("labels") or []],
        "comments": normalized_comments or existing_comments,
    }
    if kind == "pull_request":
        pull_request = issue.get("pull_request") or {}
        payload["merged_at"] = pull_request.get("merged_at")
        payload["draft"] = issue.get("draft")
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
    if not isinstance(comments, list):
        comments = []
    parts = [f"# {issue.get('title') or ''}", issue.get("body") or ""]
    for comment in comments:
        parts.append(
            f"\n## Comment by {comment.get('user') or 'unknown'}\n{comment.get('body') or ''}"
        )
    return "\n".join(parts)


def _read_observations(path: Path) -> list[Observation]:
    observations: list[Observation] = []
    if not path.exists():
        return observations
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            observations.append(Observation.model_validate_json(line))
        except Exception:  # noqa: BLE001 - tolerate one damaged line
            continue
    return observations


def _write_deterministic_observations(observations: list[Observation]) -> Path:
    """Write deterministic reports without dropping existing LLM reports.

    A full GitHub backfill previously replaced the whole file, deleting reports
    that only exist through LLM extraction. Keep those for entries that the
    deterministic parser did not produce a fresh observation for.
    """
    path = DATA_DIR / "benchmarks" / "issue-observations.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    deterministic_numbers = {
        number for observation in observations if (number := observation_number(observation))
    }
    preserved = [
        observation
        for observation in _read_observations(path)
        if "-llm-" in observation.id
        and observation_number(observation) not in deterministic_numbers
    ]
    combined = preserved + observations
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(
        "".join(observation.model_dump_json() + "\n" for observation in combined),
        encoding="utf-8",
    )
    tmp.replace(path)
    if preserved:
        print(f"github: preserved {len(preserved)} cached LLM reports")
    return path


def deterministic_observations(issues: list[dict[str, Any]]) -> list[Observation]:
    out: list[Observation] = []
    for issue in issues:
        text = issue_text(issue)
        identifier = entry_id(issue)
        kind = entry_kind(issue)
        observation = parse_community_readme(
            text,
            folder=identifier,
            source_url=str(issue.get("html_url") or ""),
        )
        if observation is None:
            continue
        observation = observation.model_copy(
            update={
                "id": identifier,
                "source": entry_source(issue),
                "title": issue.get("title") or observation.title,
                "reported_at": observation.reported_at or (issue.get("created_at") or "")[:10],
                "tier": "ad_hoc" if observation.tier == "community" else observation.tier,
                "notes": (
                    "deterministic parse from "
                    f"{'pull request' if kind == 'pull_request' else 'issue'} body/comments"
                ),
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
    results and includes the full body, so it is the efficient backfill path.
    The search endpoint returns both issues and pull requests, open and closed,
    which is exactly the set of community reports we want.

    Incremental updates still use the issues endpoint with ``since``; that
    endpoint also includes pull requests and ``state=all`` covers closed ones.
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
                print(f"github: search found {total} issues/PRs")
            items = payload.get("items") or []
            if not items:
                break
            for issue in items:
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

    print(f"github: cached {len(collected)} benchmark issues/PRs from search")
    observations = deterministic_observations(load_cached_issues())
    _write_deterministic_observations(observations)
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

    print(
        f"github: cached {len(collected)} candidate issues/PRs (since={since or 'initial'})"
    )
    if parse:
        observations = deterministic_observations(load_cached_issues())
        _write_deterministic_observations(observations)
        print(f"github: deterministic parser produced {len(observations)} reports")
    return collected
