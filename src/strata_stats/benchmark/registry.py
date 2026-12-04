from __future__ import annotations

import json
import re
from collections import Counter
from difflib import SequenceMatcher
from typing import Any

import yaml

from ..config import CONFIG_DIR, DATA_DIR, Settings
from ..models import Observation
from ..normalize import (
    canonical_base_key,
    distinct_gpu_cores,
    normalize_gpu,
    per_card_vram,
)
from ..prices.hwindex import build_index, fetch_dataset, gpu_products, match_gpu


def load_observations() -> list[Observation]:
    observations: list[Observation] = []
    for name in ("docs-observations.jsonl", "issue-observations.jsonl"):
        path = DATA_DIR / "benchmarks" / name
        if not path.exists():
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                observations.append(Observation.model_validate_json(line))
            except Exception:  # noqa: BLE001 - tolerate one damaged line
                continue
    return observations


def _canonical_key(base_key: str, vram: int | None, category: str) -> str:
    base = canonical_base_key(base_key)
    if not base:
        return ""
    if category == "integrated":
        return base
    if category == "mobile":
        return f"{base}-laptop"
    if vram:
        return f"{base}-{vram}g"
    return base


def _canonical_observation_identity(
    observation: Observation,
) -> tuple[str, str, int | None, str] | None:
    """Return (key, base_key, per-card VRAM, category) for a usable single GPU.

    Returns None for heterogeneous multi-GPU reports and for names that cannot
    be normalized reliably.
    """
    if not observation.gpu_key:
        return None
    title = observation.title or ""
    if len(distinct_gpu_cores(observation.gpu_name)) > 1:
        return None
    if observation.gpu_count > 1 and len(distinct_gpu_cores(title)) > 1:
        return None

    hint = observation.vram_gb
    name_identity = normalize_gpu(observation.gpu_name)
    if hint is None:
        title_identity = normalize_gpu(title)
        if title_identity.base_key == name_identity.base_key:
            hint = title_identity.vram_gb
    raw = observation.gpu_name
    mobile_hint = observation.category == "mobile" or observation.gpu_key.endswith("-laptop")
    if mobile_hint and "laptop" not in raw.lower():
        raw = f"{raw} Laptop"
    if hint and not name_identity.vram_explicit:
        raw = f"{raw} {hint}GB"
    identity = normalize_gpu(raw)
    if not identity.core_found or identity.vendor == "Other":
        title_identity = normalize_gpu(title)
        if title_identity.core_found and title_identity.vendor != "Other":
            identity = title_identity
    if not identity.core_found or identity.vendor == "Other":
        return None

    vram = per_card_vram(identity, observation.vram_gb or hint, observation.gpu_count, title)
    category = identity.category
    if observation.gpu_key.endswith("-laptop") and category != "integrated":
        category = "mobile"
    elif observation.category == "mobile" and category == "discrete":
        category = "mobile"
    base = canonical_base_key(identity.base_key)
    key = _canonical_key(base, vram, category)
    if not key:
        return None
    return key, base, vram, category


def _base_from_key(key: str) -> str:
    return re.sub(r"-(?:\d{1,3})g$", "", key).removesuffix("-laptop")


def load_gpu_merges() -> dict[str, str]:
    path = CONFIG_DIR / "gpu_merges.yml"
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    raw = dict(data.get("merges") or {})
    merges: dict[str, str] = {}
    for source, target in raw.items():
        source = str(source or "").strip()
        target = str(target or "").strip()
        if not source or not target or source == target:
            continue
        seen = {source}
        current = target
        while current in raw and current not in seen:
            seen.add(current)
            current = str(raw[current] or "").strip()
        if not current or current == source or current in seen:
            continue
        merges[source] = current
    return merges


def write_gpu_merges(merges: dict[str, str]) -> None:
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    path = CONFIG_DIR / "gpu_merges.yml"
    header = (
        "# Confirmed GPU aliases. The registry merges each source ID into its\n"
        "# target before building config/gpus.yml. `strata-stats registry --llm`\n"
        "# can add entries here automatically.\n"
    )
    path.write_text(
        header + yaml.safe_dump({"merges": dict(sorted(merges.items()))}, sort_keys=False),
        encoding="utf-8",
    )


def canonicalize_observations(
    observations: list[Observation], merges: dict[str, str] | None = None
) -> list[Observation]:
    """Canonicalize GPU identity and per-card VRAM.

    This handles brand-prefixed duplicates (AMD/ASUS/Radeon), total VRAM from
    multi-GPU reports, and heterogeneous systems that must not be attributed to
    one card. RTX 3060 8GB and 12GB stay separate.
    """
    normalized: list[Observation] = []
    for observation in observations:
        identity = _canonical_observation_identity(observation)
        if identity is None:
            if observation.gpu_key and (
                len(distinct_gpu_cores(observation.gpu_name)) > 1
                or (
                    observation.gpu_count > 1
                    and len(distinct_gpu_cores(observation.title or "")) > 1
                )
            ):
                observation = observation.model_copy(
                    update={"gpu_key": None, "gpu_base_key": None, "vram_gb": None}
                )
            normalized.append(observation)
            continue
        key, base, vram, category = identity
        normalized.append(
            observation.model_copy(
                update={
                    "gpu_key": key,
                    "gpu_base_key": base,
                    "vram_gb": vram,
                    "category": category,
                }
            )
        )

    by_base: dict[tuple[str, str], list[Observation]] = {}
    for observation in normalized:
        if observation.gpu_key:
            base = observation.gpu_base_key or observation.gpu_key
            by_base.setdefault((base, observation.category), []).append(observation)
    mapping: dict[str, str] = {}
    for (base, category), reports in by_base.items():
        if category in {"mobile", "integrated"}:
            for report in reports:
                if report.gpu_key:
                    mapping[report.gpu_key] = report.gpu_key
            continue
        vrams = {report.vram_gb for report in reports if report.vram_gb}
        keys = {report.gpu_key for report in reports if report.gpu_key}
        if len(vrams) == 1:
            vram = next(iter(vrams))
            canonical = f"{base}-{vram}g"
            for key in keys:
                mapping[key] = canonical
        else:
            for key in keys:
                mapping[key] = key
    results: list[Observation] = []
    for observation in normalized:
        key = mapping.get(observation.gpu_key or "", observation.gpu_key)
        update: dict[str, Any] = {"gpu_key": key}
        if merges and key in merges:
            key = merges[key]
            update["gpu_key"] = key
            update["gpu_base_key"] = _base_from_key(key)
        results.append(observation.model_copy(update=update))
    return results


def _most_common(values: list[Any], default: Any = None) -> Any:
    values = [value for value in values if value not in (None, "")]
    if not values:
        return default
    return Counter(values).most_common(1)[0][0]


def _best_name(names: list[str], fallback: str) -> str:
    names = [name for name in names if name]
    if not names:
        return fallback
    with_vram = [name for name in names if re.search(r"\d+\s*GB\b", name)]
    pool = with_vram or names
    return Counter(pool).most_common(1)[0][0]


def _display_name(name: str, vram: int | None, category: str) -> str:
    if category != "integrated" and vram:
        if re.search(rf"\b{vram}\s*GB\b", name, re.I):
            pass
        elif re.search(r"\b\d{1,3}\s*GB\b", name, re.I):
            name = re.sub(r"\b\d{1,3}\s*GB\b", f"{vram}GB", name, count=1, flags=re.I)
        else:
            name = f"{name} {vram}GB"
    if category == "mobile" and "laptop" not in name.lower() and not re.search(r"M\b", name):
        name = re.sub(r" (\d+GB)$", r" Laptop \1", name)
    return name


def _overrides() -> dict[str, dict[str, Any]]:
    path = CONFIG_DIR / "gpu_overrides.yml"
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    return dict(data.get("gpus") or {})


MERGE_STOPWORDS = {
    "amd",
    "nvidia",
    "intel",
    "geforce",
    "radeon",
    "graphics",
    "gpu",
    "card",
    "series",
    "edition",
    "generation",
}
VARIANT_TOKENS = {
    "ti",
    "super",
    "xt",
    "xtx",
    "gre",
    "ada",
    "d",
    "laptop",
    "mobile",
    "pro",
    "max",
    "blackwell",
}


def _merge_tokens(name: str) -> set[str]:
    name = re.sub(r"\b\d{1,3}\s*gb\b", " ", name, flags=re.I)
    tokens = {
        token
        for token in re.split(r"[^a-z0-9]+", name.lower())
        if token and token not in MERGE_STOPWORDS
    }
    # Split compact model variants such as "5090d" or "4060ti" so the suffix
    # is recognized as a variant instead of a different model.
    expanded: set[str] = set()
    for token in tokens:
        match = re.fullmatch(r"(\d{3,4})([a-z]+)", token)
        if match:
            expanded.update(match.groups())
        else:
            expanded.add(token)
    return expanded


def _model_numbers(name: str) -> set[str]:
    return set(re.findall(r"\d{3,4}", name))


def duplicate_candidates(
    entries: list[dict[str, Any]], min_ratio: float = 0.9
) -> list[tuple[float, dict[str, Any], dict[str, Any]]]:
    """Find registry entries that may describe the same physical card.

    Deterministic identity merging handles board partners. This conservative
    pass only surfaces the remaining near-duplicates for review or LLM
    adjudication.
    """
    candidates: list[tuple[float, dict[str, Any], dict[str, Any]]] = []
    for index, left in enumerate(entries):
        for right in entries[index + 1 :]:
            if left.get("category") != right.get("category"):
                continue
            left_vram = left.get("vram_gb")
            right_vram = right.get("vram_gb")
            if left_vram and right_vram and left_vram != right_vram:
                continue
            left_tokens = _merge_tokens(str(left.get("name") or ""))
            right_tokens = _merge_tokens(str(right.get("name") or ""))
            if not left_tokens or not right_tokens:
                continue
            left_numbers = _model_numbers(str(left.get("name") or ""))
            right_numbers = _model_numbers(str(right.get("name") or ""))
            if left_numbers and right_numbers and not (left_numbers & right_numbers):
                continue
            ratio = SequenceMatcher(
                None, " ".join(sorted(left_tokens)), " ".join(sorted(right_tokens))
            ).ratio()
            subset = left_tokens <= right_tokens or right_tokens <= left_tokens
            if not subset and ratio < min_ratio:
                continue
            difference = left_tokens ^ right_tokens
            if difference and difference <= VARIANT_TOKENS:
                continue
            candidates.append((round(ratio, 3), left, right))
    candidates.sort(key=lambda item: item[0], reverse=True)
    return candidates


def build_registry(
    settings: Settings,
    *,
    llm: bool = False,
    check: bool = False,
    llm_threshold: float = 0.9,
) -> list[dict[str, Any]]:
    observations = canonicalize_observations(load_observations(), load_gpu_merges())
    by_key: dict[str, list[Observation]] = {}
    for observation in observations:
        if not observation.gpu_key:
            continue
        by_key.setdefault(observation.gpu_key, []).append(observation)

    dataset = fetch_dataset(settings, force=False)
    products = gpu_products(dataset)
    index = build_index(products)
    overrides = _overrides()

    entries: list[dict[str, Any]] = []
    for key, reports in sorted(by_key.items()):
        names = [report.gpu_name for report in reports]
        name = _best_name(names, key)
        vendor = _most_common([report.vendor for report in reports], "Other")
        vram = _most_common([report.vram_gb for report in reports])
        if vram is None:
            suffix = re.search(r"-(\d{1,2})g$", key)
            if suffix:
                vram = int(suffix.group(1))
        category = _most_common([report.category for report in reports], "discrete")
        base_key = (
            _most_common([report.gpu_base_key for report in reports])
            or normalize_gpu(name).base_key
        )
        aliases = sorted(
            {
                alias
                for report in reports
                for alias in [report.gpu_name, report.gpu_base_key, *report.gpu_names]
                if alias
            }
        )
        name = _display_name(name, vram, category)
        override = overrides.get(key, {})
        candidate = {
            "id": key,
            "name": name,
            "base_key": base_key,
            "vram_gb": vram,
            "category": category,
            "hwindex_id": override.get("hwindex_id"),
        }
        product = match_gpu(candidate, index)
        hwindex_id = override.get("hwindex_id") or (product.product_id if product else None)
        price_eligible = bool(
            override.get(
                "price_eligible",
                category in {"discrete", "datacenter"} and hwindex_id is not None,
            )
        )
        entry = {
            "id": key,
            "name": override.get("name", name),
            "vendor": override.get("vendor", vendor),
            "vram_gb": override.get("vram_gb", vram),
            "category": override.get("category", category),
            "base_key": override.get("base_key", base_key),
            "hwindex_id": hwindex_id,
            "price_eligible": price_eligible,
            "aliases": sorted(set(aliases + list(override.get("aliases") or []))),
            "reports_count": len(reports),
            "latest_report_at": max((report.reported_at or "" for report in reports), default=""),
        }
        entries.append(entry)

    entries.sort(key=lambda item: str(item["name"]).lower())
    write_registry(entries)
    matched = sum(1 for entry in entries if entry["hwindex_id"])
    print(f"registry: {len(entries)} GPUs, {matched} matched to HWIndex")

    candidates = duplicate_candidates(entries)
    if candidates:
        print(f"registry: {len(candidates)} possible duplicate pair(s)")
        for ratio, left, right in candidates[:10]:
            print(f"  {left['id']} ↔ {right['id']} ({ratio:.2f}; {left['name']} / {right['name']})")
        if llm:
            from .gpu_merge import consolidate_with_llm

            added = consolidate_with_llm(candidates, settings, threshold=llm_threshold)
            if added:
                print(f"registry: learned {len(added)} GPU merge(s)")
                return build_registry(settings, llm=False, check=check, llm_threshold=llm_threshold)
        if check:
            raise SystemExit(1)
    elif check:
        print("registry: no duplicate candidates")
    return entries


def write_registry(entries: list[dict[str, Any]]) -> None:
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    path = CONFIG_DIR / "gpus.yml"
    header = (
        "# Generated by `uv run strata-stats registry`.\n"
        "# Edit config/gpu_overrides.yml for manual corrections; this file is\n"
        "# regenerated from observations and HWIndex matches.\n"
    )
    path.write_text(
        header + yaml.safe_dump({"gpus": entries}, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    DATA_DIR.joinpath("registry").mkdir(parents=True, exist_ok=True)
    DATA_DIR.joinpath("registry", "gpus.json").write_text(
        json.dumps(entries, ensure_ascii=False, indent=1), encoding="utf-8"
    )


def load_registry_file() -> list[dict[str, Any]]:
    path = CONFIG_DIR / "gpus.yml"
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    return list(data.get("gpus") or [])
