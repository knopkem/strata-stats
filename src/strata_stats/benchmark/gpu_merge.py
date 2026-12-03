from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Literal

from openai import OpenAI
from pydantic import BaseModel, Field

from ..config import CACHE_DIR, Settings, env
from .registry import load_gpu_merges, write_gpu_merges

PROMPT_VERSION = "gpu-merge-v1"
MAX_OUTPUT_TOKENS = 400
CONFIDENCE_THRESHOLD = 0.9

SYSTEM_PROMPT = """\
You consolidate a GPU benchmark registry. Decide whether two entries describe
the same physical GPU model and VRAM variant.

Rules:
- Board partners (ASUS, MSI, Gigabyte, Sapphire, XFX, ...) are the same card.
- Retailer or marketing prefixes do not create a new model.
- Different VRAM capacities are different variants and must stay separate.
- Ti, Super, XT, XTX, GRE, Ada, laptop/mobile, Max-Q, and Pro suffixes identify
  different cards.
- If the entries are ambiguous or you are not sure, answer same=false.
- Prefer the entry with the clearer canonical name.

Return only JSON with this shape:
{"same": true or false, "confidence": 0.0 to 1.0, "reason": "short text",
 "canonical": "a" or "b"}
"""


class MergeDecision(BaseModel):
    same: bool
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    reason: str = ""
    canonical: Literal["a", "b"] = "a"


def _cache_path(key: str) -> Path:
    path = CACHE_DIR / "gpu-merges" / f"{key}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def _pair_payload(left: dict[str, Any], right: dict[str, Any]) -> dict[str, Any]:
    return {
        "a": {
            "id": left.get("id"),
            "name": left.get("name"),
            "vram_gb": left.get("vram_gb"),
            "category": left.get("category"),
            "aliases": (left.get("aliases") or [])[:12],
            "reports_count": left.get("reports_count"),
        },
        "b": {
            "id": right.get("id"),
            "name": right.get("name"),
            "vram_gb": right.get("vram_gb"),
            "category": right.get("category"),
            "aliases": (right.get("aliases") or [])[:12],
            "reports_count": right.get("reports_count"),
        },
    }


def _cache_key(payload: dict[str, Any], model: str) -> str:
    encoded = json.dumps(payload, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(f"{PROMPT_VERSION}\n{model}\n{encoded}".encode()).hexdigest()


def judge_pair(
    left: dict[str, Any],
    right: dict[str, Any],
    *,
    model: str,
    client: OpenAI,
) -> MergeDecision:
    payload = _pair_payload(left, right)
    cache = _cache_path(_cache_key(payload, model))
    if cache.exists():
        return MergeDecision.model_validate_json(cache.read_text(encoding="utf-8"))

    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
        ],
        temperature=0,
        max_tokens=MAX_OUTPUT_TOKENS,
        response_format={"type": "json_object"},
        extra_body={
            "chat_template_kwargs": {"enable_thinking": False},
            "reasoning_effort": "none",
        },
    )
    content = response.choices[0].message.content or "{}"
    try:
        decision = MergeDecision.model_validate_json(content)
    except Exception as exc:  # noqa: BLE001 - the local model occasionally wraps JSON
        start = content.find("{")
        end = content.rfind("}")
        if start < 0 or end <= start:
            raise ValueError(f"invalid merge decision: {content[:200]}") from exc
        decision = MergeDecision.model_validate_json(content[start : end + 1])
    cache.write_text(decision.model_dump_json(), encoding="utf-8")
    return decision


def _pick_target(
    left: dict[str, Any], right: dict[str, Any], decision: MergeDecision
) -> tuple[dict[str, Any], dict[str, Any]]:
    preferred = left if decision.canonical == "a" else right
    other = right if preferred is left else left
    # A higher report count is better evidence for the canonical spelling.
    if int(other.get("reports_count") or 0) > int(preferred.get("reports_count") or 0):
        preferred, other = other, preferred
    return preferred, other


def _resolve_target(target: str, merges: dict[str, str]) -> str:
    seen: set[str] = set()
    while target in merges and target not in seen:
        seen.add(target)
        target = merges[target]
    return target


def consolidate_with_llm(
    candidates: list[tuple[float, dict[str, Any], dict[str, Any]]],
    _: Settings,
    threshold: float = CONFIDENCE_THRESHOLD,
) -> dict[str, str]:
    """Ask the local model about near-duplicate pairs and persist confirmed merges."""
    base_url = env("OPENAI_BASE_URL")
    if not base_url:
        raise RuntimeError(
            "OPENAI_BASE_URL is not set; point it at a local OpenAI-compatible endpoint"
        )
    model = env("OPENAI_MODEL", "qwen3.8-flash-next") or "qwen3.8-flash-next"
    client = OpenAI(
        base_url=base_url,
        api_key=env("OPENAI_API_KEY", "local") or "local",
        max_retries=0,
    )

    existing = load_gpu_merges()
    added: dict[str, str] = {}
    for _, left, right in candidates:
        left_id = str(left.get("id") or "")
        right_id = str(right.get("id") or "")
        if not left_id or not right_id:
            continue
        if _resolve_target(left_id, existing) == _resolve_target(right_id, existing):
            continue
        try:
            decision = judge_pair(left, right, model=model, client=client)
        except Exception as exc:  # noqa: BLE001 - one bad pair must not stop the audit
            print(f"gpu-merge: skipped {left_id} ↔ {right_id}: {exc}")
            continue
        print(
            f"gpu-merge: {left_id} ↔ {right_id} -> same={decision.same} "
            f"confidence={decision.confidence:.2f} ({decision.reason})"
        )
        if not decision.same or decision.confidence < threshold:
            continue
        target, source = _pick_target(left, right, decision)
        target_id = _resolve_target(str(target["id"]), existing)
        source_id = str(source["id"])
        if target_id == source_id:
            continue
        existing[source_id] = target_id
        added[source_id] = target_id

    if added:
        write_gpu_merges(existing)
    return added
