from __future__ import annotations

import json

from strata_stats.benchmark import github
from strata_stats.models import Observation

COMMUNITY_PR_BODY = """# Community benchmark on RTX 3090

Measured on 2026-10-01. Strata 0.1.41 with Qwen3.8-Flash-Next IQ3_S, 131,072-token context.

## Hardware and software

- GPU: NVIDIA GeForce RTX 3090; 24 GB

## Model and configuration

- Model: Qwen3.8-Flash-Next IQ3_S

## Results

| Prompt tokens | Prompt tok/s | Decode tok/s |
| --- | --- | --- |
| 4,096 | 1,000 (900–1,100) | 60 (58–62) |
| 16,384 | 2,000 (1,800–2,100) | 59 (57–61) |
"""


def pull_request(number: int = 42) -> dict:
    return {
        "number": number,
        "pull_request": {"merged_at": None},
        "title": "Community benchmark: RTX 3090",
        "state": "closed",
        "created_at": "2026-10-02T10:00:00Z",
        "updated_at": "2026-10-03T10:00:00Z",
        "closed_at": "2026-10-03T10:00:00Z",
        "html_url": f"https://github.com/Niko1221/Strata/pull/{number}",
        "body": COMMUNITY_PR_BODY,
        "labels": [],
    }


def test_entry_helpers_recognize_pull_requests() -> None:
    pr = pull_request(7)
    issue = {"number": 8, "title": "benchmark"}

    assert github.entry_kind(pr) == "pull_request"
    assert github.entry_id(pr) == "pr-7"
    assert github.entry_source(pr) == "pull_request"

    raw_pull = {"number": 9, "html_url": "https://github.com/Niko1221/Strata/pull/9"}
    assert github.entry_kind(raw_pull) == "pull_request"

    assert github.entry_kind(issue) == "issue"
    assert github.entry_id(issue) == "issue-8"
    assert github.entry_source(issue) == "issue"


def test_cached_pull_request_keeps_its_kind(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(github, "CACHE_DIR", tmp_path)
    path = github._cache_issue(
        pull_request(42),
        [{"id": 1, "user": {"login": "reporter"}, "body": "Follow-up results"}],
    )
    github._cache_issue(pull_request(42), [])
    payload = json.loads(path.read_text(encoding="utf-8"))

    assert payload["kind"] == "pull_request"
    assert payload["state"] == "closed"
    assert payload["merged_at"] is None
    assert payload["comments"][0]["body"] == "Follow-up results"


def test_deterministic_observations_label_pull_requests() -> None:
    observations = github.deterministic_observations([pull_request(42)])

    assert len(observations) == 1
    observation = observations[0]
    assert observation.id == "pr-42"
    assert observation.source == "pull_request"
    assert observation.source_url.endswith("/pull/42")
    assert observation.measurements["decode_16k"].value == 59
    assert "pull request" in (observation.notes or "")


def test_deterministic_write_preserves_unrelated_llm_reports(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(github, "DATA_DIR", tmp_path)
    path = tmp_path / "benchmarks" / "issue-observations.jsonl"
    path.parent.mkdir(parents=True)
    existing = [
        Observation(
            id="issue-1-llm-0",
            source="issue",
            source_url="https://example.test/issues/1",
            title="benchmark",
            gpu_name="RTX 3090",
        ),
        Observation(
            id="issue-2-llm-0",
            source="issue",
            source_url="https://example.test/issues/2",
            title="benchmark",
            gpu_name="RTX 3090",
        ),
    ]
    path.write_text(
        "".join(observation.model_dump_json() + "\n" for observation in existing),
        encoding="utf-8",
    )

    deterministic = Observation(
        id="issue-1",
        source="issue",
        source_url="https://example.test/issues/1",
        title="benchmark",
        gpu_name="RTX 3090",
    )
    github._write_deterministic_observations([deterministic])

    ids = {
        json.loads(line)["id"]
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    }
    assert ids == {"issue-1", "issue-2-llm-0"}


def test_deterministic_observations_keep_issue_ids() -> None:
    issue = {
        "number": 43,
        "title": "Community benchmark: RTX 3090",
        "created_at": "2026-10-02T10:00:00Z",
        "html_url": "https://github.com/Niko1221/Strata/issues/43",
        "body": COMMUNITY_PR_BODY,
    }
    observations = github.deterministic_observations([issue])

    assert len(observations) == 1
    assert observations[0].id == "issue-43"
    assert observations[0].source == "issue"
