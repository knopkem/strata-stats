from __future__ import annotations

import json
import math
import re
from collections import Counter
from datetime import UTC, date, datetime
from statistics import median
from typing import Any

from ..config import DATA_DIR, WEB_DATA_DIR, Settings
from ..memory import (
    model_group,
    normalize_quant,
    profile_for,
    ram_bucket,
    weights_source,
)
from ..models import Measurement, Observation
from ..normalize import model_family
from .registry import (
    canonicalize_observations,
    load_gpu_merges,
    load_observations,
    load_registry_file,
)

DECODE_CASES = ["decode_short", "decode_4k", "decode_16k", "decode_8k", "decode_32k", "decode_128k"]
PREFILL_CASES = [
    "prefill_4k",
    "prefill_8k",
    "prefill_16k",
    "prefill_32k",
    "prefill_2k",
    "prefill_128k",
]
# The normalized all-cards view must compare the same context cases. Mixing
# 4K and 16K prefill (or short and 16K decode) makes a report look like an
# outlier when it is simply a different measurement point.
REFERENCE_DECODE_CASE = "short"
REFERENCE_PREFILL_CASE = "4k"
NORMALIZED_PREFILL_CASES = [key.split("_", 1)[1] for key in PREFILL_CASES]
TIER_WEIGHTS = {
    "standard": 1.0,
    "community": 0.8,
    "ad_hoc": 0.6,
    "unverified": 0.3,
}
# Every price snapshot is embedded in the static site payload, so daily
# snapshots are capped: the most recent ones stay daily and older ones are
# reduced to one per ISO week.
PRICE_HISTORY_DAILY_POINTS = 120
SECONDARY_PROBE_RE = re.compile(
    r"\b(vision encoder|vision a/b|microbenchmark|synthetic (?:probe|benchmark))\b",
    re.I,
)


def _age_days(reported_at: str | None, today: date) -> float | None:
    if not reported_at:
        return None
    try:
        then = date.fromisoformat(reported_at[:10])
    except ValueError:
        return None
    return max(0.0, (today - then).days)


def _weight(observation: Observation, today: date, half_life_days: float) -> float:
    weight = TIER_WEIGHTS.get(observation.tier, 0.5) * max(0.0, min(1.0, observation.confidence))
    age = _age_days(observation.reported_at, today)
    if age is None:
        weight *= 0.5
    else:
        weight *= 2 ** (-age / half_life_days)
    return max(weight, 1e-6)


def weighted_quantile(values: list[tuple[float, float]], q: float) -> float | None:
    if not values:
        return None
    values = sorted(values, key=lambda item: item[0])
    total = sum(weight for _, weight in values)
    if total <= 0:
        return None
    target = q * total
    cumulative = 0.0
    for value, weight in values:
        cumulative += weight
        if cumulative >= target:
            return value
    return values[-1][0]


def weighted_median(values: list[tuple[float, float]]) -> float | None:
    return weighted_quantile(values, 0.5)


def effective_n(values: list[tuple[float, float]]) -> float:
    total = sum(weight for _, weight in values)
    squares = sum(weight * weight for _, weight in values)
    return (total * total / squares) if squares else 0.0


def _filter_outliers(
    values: list[tuple[float, float]],
) -> tuple[list[tuple[float, float]], int]:
    """Drop extreme values in log space when there are enough samples."""
    if len(values) < 3:
        return values, 0
    logs = [(math.log(max(value, 1e-6)), weight) for value, weight in values]
    center = weighted_median(logs)
    if center is None:
        return values, 0
    deviations = [(abs(value - center), weight) for value, weight in logs]
    mad = weighted_median(deviations)
    if not mad or mad <= 1e-9:
        return values, 0
    limit = max(4.0 * mad, 0.7)
    kept = [
        (value, weight)
        for (value, weight), (log_value, _) in zip(values, logs, strict=True)
        if abs(log_value - center) <= limit
    ]
    return kept, len(values) - len(kept)


def _pick_measurement(
    observation: Observation, candidates: list[str]
) -> tuple[str | None, Measurement | None]:
    for key in candidates:
        measurement = observation.measurements.get(key)
        if measurement is not None and measurement.value > 0:
            return key, measurement
    return None, None


def flag_outliers(observations: list[Observation], settings: Settings) -> list[Observation]:
    """Flag partial probe rows that are implausibly faster than complete peers.

    A decode-only probe can come from a secondary experiment (vision A/B,
    synthetic latency test) rather than the standard suite. Compare it with
    complete same-GPU/model/quant/residency/RAM/engine reports on the same
    decode case and flag only positive outliers.
    """
    ratio_limit = float(settings.aggregation.get("outlier_ratio", 1.6))
    flagged: dict[str, str] = {}
    for observation in observations:
        if not observation.gpu_key or observation.gpu_count != 1:
            continue
        _, decode = _pick_measurement(observation, DECODE_CASES)
        _, prefill = _pick_measurement(observation, PREFILL_CASES)
        if (
            decode is not None
            and prefill is None
            and SECONDARY_PROBE_RE.search(f"{observation.title} {observation.notes or ''}")
        ):
            flagged[observation.id] = (
                "secondary vision/microbenchmark probe reported outside the standard decode suite"
            )

    groups: dict[tuple[Any, ...], list[Observation]] = {}
    for observation in observations:
        if not observation.gpu_key or observation.gpu_count != 1:
            continue
        if not observation.engine_version:
            continue
        _, decode = _pick_measurement(observation, DECODE_CASES)
        if decode is None:
            continue
        key = (
            observation.gpu_key,
            model_group(observation.model),
            weights_source(observation.model, observation.quant),
            normalize_quant(observation.quant),
            observation.residency or "unknown",
            "resident" if observation.residency == "resident" else ram_bucket(observation.ram_gb),
            observation.engine_version,
            decode.case,
        )
        groups.setdefault(key, []).append(observation)

    for reports in groups.values():
        complete = [
            report
            for report in reports
            if _pick_measurement(report, DECODE_CASES)[1]
            and _pick_measurement(report, PREFILL_CASES)[1]
        ]
        partial = [
            report
            for report in reports
            if _pick_measurement(report, DECODE_CASES)[1]
            and not _pick_measurement(report, PREFILL_CASES)[1]
        ]
        if not complete or not partial:
            continue
        peer = median(_pick_measurement(report, DECODE_CASES)[1].value for report in complete)
        if peer <= 0:
            continue
        for report in partial:
            value = _pick_measurement(report, DECODE_CASES)[1].value
            ratio = value / peer
            if ratio >= ratio_limit:
                ratio_reason = (
                    f"decode {value:.1f} tok/s is {ratio:.2f}× the {peer:.1f} tok/s "
                    "median of complete same-engine peers"
                )
                if report.id in flagged:
                    flagged[report.id] = f"{flagged[report.id]}; {ratio_reason}"
                else:
                    flagged[report.id] = ratio_reason

    return [
        observation.model_copy(update={"outlier": True, "outlier_reason": flagged[observation.id]})
        if observation.id in flagged
        else observation
        for observation in observations
    ]


def aggregate_metric(
    observations: list[Observation],
    candidates: list[str],
    settings: Settings,
    today: date,
) -> dict[str, Any] | None:
    half_life = float(settings.aggregation.get("half_life_days", 90))
    values: list[tuple[float, float]] = []
    cases: Counter[str] = Counter()
    reports = 0
    for observation in observations:
        if observation.gpu_count != 1:
            continue
        key, measurement = _pick_measurement(observation, candidates)
        if measurement is None:
            continue
        values.append((measurement.value, _weight(observation, today, half_life)))
        cases[measurement.case] += 1
        reports += 1
    if not values:
        return None
    values, excluded = _filter_outliers(values)
    if not values:
        return None
    median = weighted_median(values)
    if median is None:
        return None
    return {
        "median": round(median, 2),
        "p25": round(weighted_quantile(values, 0.25) or median, 2),
        "p75": round(weighted_quantile(values, 0.75) or median, 2),
        "n_reports": reports,
        "n_eff": round(effective_n(values), 1),
        "case": cases.most_common(1)[0][0] if len(cases) == 1 else "mixed",
        "cases": dict(cases),
        "excluded": excluded,
    }


def percentile_ranks(values: dict[str, float]) -> dict[str, float]:
    if not values:
        return {}
    ordered = sorted(values.items(), key=lambda item: item[1])
    out: dict[str, float] = {}
    total = len(ordered)
    index = 0
    while index < total:
        end = index
        while end + 1 < total and ordered[end + 1][1] == ordered[index][1]:
            end += 1
        average_rank = (index + end) / 2
        pct = 100.0 * (average_rank + 0.5) / total
        for position in range(index, end + 1):
            out[ordered[position][0]] = round(pct, 1)
        index = end + 1
    return out


def _price_for(gpu_id: str, prices: dict[str, Any] | None) -> dict[str, Any] | None:
    if not prices:
        return None
    return (prices.get("gpus") or {}).get(gpu_id)


def _value(combo: float | None, price: dict[str, Any] | None) -> dict[str, Any] | None:
    if combo is None or not price:
        return None
    sold = price.get("median")
    current = price.get("current_estimate") or sold
    if not current:
        return None
    euro = float(current)
    if euro <= 0:
        return None
    return {
        "combo_per_1000_eur": round(combo / (euro / 1000), 1),
        "price_eur": round(euro, 2),
        "price_basis": "current_estimate" if price.get("current_estimate") else "median",
        "price_sold_eur": round(float(sold), 2) if sold else None,
    }


RESIDENCY_ORDER = ["resident", "ram_resident", "low_ram", "oversized", "unknown"]
REFERENCE_QUANT = "IQ3_S"
_REFERENCE_PROFILE = profile_for("qwen3.8-flash-next", REFERENCE_QUANT)
REFERENCE_EXPERT_GB = _REFERENCE_PROFILE.experts_gb if _REFERENCE_PROFILE is not None else 50.0
NORMALIZED_METRICS = ("decode", "prefill")


def _config_groups(configs: list[dict[str, Any]]) -> dict[tuple[Any, ...], list[dict[str, Any]]]:
    groups: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
    for config in configs:
        key = (
            config.get("model"),
            config.get("weights"),
            config.get("residency"),
            config.get("ram_bucket"),
        )
        groups.setdefault(key, []).append(config)
    return groups


def _normalized_groups(
    configs: list[dict[str, Any]],
) -> dict[tuple[Any, ...], list[dict[str, Any]]]:
    """Group by class, residency, and RAM. Weights sources are intentionally merged."""
    groups: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
    for config in configs:
        key = (config.get("model"), config.get("residency"), config.get("ram_bucket"))
        groups.setdefault(key, []).append(config)
    return groups


def _point_quality(point: dict[str, Any]) -> tuple[int, float, int, str]:
    """Prefer complete configurations over partial probe rows at the same size."""
    config = point["config"]
    complete = int(bool(config.get("decode"))) + int(bool(config.get("prefill")))
    metric = point["metric"]
    return (
        complete,
        float(metric.get("n_eff") or 0),
        int(metric.get("n_reports") or 0),
        str(config.get("latest_report_at") or ""),
    )


def _metric_points(
    configs: list[dict[str, Any]], metric: str, case: str | None = None
) -> tuple[str | None, list[dict[str, Any]]]:
    if case is None:
        available = {config[metric]["case"] for config in configs if config.get(metric)}
        priority = [
            key.split("_", 1)[1]
            for key in (DECODE_CASES if metric == "decode" else PREFILL_CASES)
        ]
        case = next((value for value in priority if value in available), None)
    if case is None:
        return None, []
    by_size: dict[float, dict[str, Any]] = {}
    for config in configs:
        measurement = config.get(metric)
        size = config.get("expert_gb")
        if not measurement or not size or measurement.get("case") != case:
            continue
        if not measurement.get("median"):
            continue
        point = {
            "size": float(size),
            "metric": measurement,
            "config": config,
            "quant": config["quant"],
        }
        current = by_size.get(float(size))
        if current is None or _point_quality(point) > _point_quality(current):
            by_size[float(size)] = point
    return case, sorted(by_size.values(), key=lambda point: point["size"])


def _quant_slopes(gpus: list[dict[str, Any]]) -> dict[tuple[str, str], float]:
    """Estimate log-speed change per GB of expert weights, within a weights source."""
    samples: dict[tuple[str, str], list[float]] = {}
    for gpu in gpus:
        for (model, weights, _, _), group in _config_groups(gpu.get("configs") or []).items():
            if model != "qwen3.8-flash-next":
                continue
            for metric in NORMALIZED_METRICS:
                case = (
                    REFERENCE_DECODE_CASE
                    if metric == "decode"
                    else REFERENCE_PREFILL_CASE
                )
                _, points = _metric_points(group, metric, case)
                for index, left in enumerate(points):
                    for right in points[index + 1 :]:
                        delta = right["size"] - left["size"]
                        if abs(delta) < 1e-9:
                            continue
                        slope = (
                            math.log(right["metric"]["median"]) - math.log(left["metric"]["median"])
                        ) / delta
                        if -0.08 <= slope <= 0.08:
                            samples.setdefault((str(weights), metric), []).append(slope)

    decode: dict[str, float] = {}
    for (weights, metric), values in samples.items():
        if metric == "decode" and values:
            decode[weights] = median(values)
    fallback_decode = median([value for value in decode.values() if value < -0.001] or [-0.018])
    all_decode = [
        value for (_, metric), values in samples.items() if metric == "decode" for value in values
    ]
    mixed_decode = median(all_decode) if all_decode else fallback_decode
    if mixed_decode >= -0.001:
        mixed_decode = fallback_decode

    slopes: dict[tuple[str, str], float] = {}
    for weights in {weights for weights, _ in samples}:
        value = decode.get(weights, fallback_decode)
        if value >= -0.001:
            value = fallback_decode
        slopes[(weights, "decode")] = max(-0.05, min(0.0, value))
        # Prefill is much less sensitive to expert size. Only local interpolation
        # adjusts it; single-sided projections keep the measured value.
        slopes[(weights, "prefill")] = 0.0
    slopes[("mixed", "decode")] = max(-0.05, min(0.0, mixed_decode))
    slopes[("mixed", "prefill")] = 0.0
    return slopes


def _scale_metric(
    metric: dict[str, Any], factor: float, points: list[dict[str, Any]]
) -> dict[str, Any]:
    scaled = dict(metric)
    for key in ("median", "p25", "p75"):
        value = scaled.get(key)
        if isinstance(value, (int, float)):
            scaled[key] = round(float(value) * factor, 2)
    scaled["n_reports"] = sum(int(point["metric"].get("n_reports") or 0) for point in points)
    scaled["n_eff"] = round(sum(float(point["metric"].get("n_eff") or 0) for point in points), 1)
    scaled["excluded"] = 0
    scaled["estimated"] = True
    return scaled


def _project_metric(
    points: list[dict[str, Any]],
    metric: str,
    weights: str,
    slopes: dict[tuple[str, str], float],
) -> tuple[dict[str, Any], bool, list[str]]:
    exact = [point for point in points if abs(point["size"] - REFERENCE_EXPERT_GB) < 0.05]
    if exact:
        point = max(exact, key=lambda item: item["metric"].get("n_reports", 0))
        projected = dict(point["metric"])
        projected["estimated"] = False
        return projected, False, [str(point["quant"])]

    lower = [point for point in points if point["size"] < REFERENCE_EXPERT_GB]
    upper = [point for point in points if point["size"] > REFERENCE_EXPERT_GB]
    if lower and upper:
        left = max(lower, key=lambda item: item["size"])
        right = min(upper, key=lambda item: item["size"])
        span = right["size"] - left["size"]
        position = (REFERENCE_EXPERT_GB - left["size"]) / span if span else 0.5
        value = math.exp(
            math.log(left["metric"]["median"])
            + (math.log(right["metric"]["median"]) - math.log(left["metric"]["median"])) * position
        )
        base = min((left, right), key=lambda item: abs(item["size"] - REFERENCE_EXPERT_GB))
        factor = value / base["metric"]["median"]
        return (
            _scale_metric(base["metric"], factor, points),
            True,
            [str(left["quant"]), str(right["quant"])],
        )

    base = min(points, key=lambda item: abs(item["size"] - REFERENCE_EXPERT_GB))
    slope = slopes.get(
        (weights, metric),
        slopes.get(("mixed", metric), -0.018 if metric == "decode" else 0.0),
    )
    factor = math.exp(slope * (REFERENCE_EXPERT_GB - base["size"]))
    factor = max(0.4, min(2.5, factor))
    return _scale_metric(base["metric"], factor, points), True, [str(base["quant"])]


def _normalized_configs(
    configs: list[dict[str, Any]],
    slopes: dict[tuple[str, str], float],
) -> list[dict[str, Any]]:
    normalized: list[dict[str, Any]] = []
    for (model, residency, bucket), group in _normalized_groups(configs).items():
        if model != "qwen3.8-flash-next":
            continue
        weight_sources = sorted({str(config.get("weights") or "other") for config in group})
        projection_weights = weight_sources[0] if len(weight_sources) == 1 else "mixed"
        _, decode_points = _metric_points(group, "decode", REFERENCE_DECODE_CASE)
        if not decode_points:
            # Keep cards that only have another decode context visible, but
            # they stay out of the short-decode comparison chart.
            _, decode_points = _metric_points(group, "decode")
        decode = None
        decode_estimated = False
        decode_sources: list[str] = []
        if decode_points:
            decode, decode_estimated, decode_sources = _project_metric(
                decode_points, "decode", projection_weights, slopes
            )

        prefill_cases: list[tuple[str | None, list[dict[str, Any]]]] = []
        for prefill_case in NORMALIZED_PREFILL_CASES:
            _, points = _metric_points(group, "prefill", prefill_case)
            if points:
                prefill_cases.append((prefill_case, points))
        if not decode_points and not prefill_cases:
            continue
        if not prefill_cases:
            prefill_cases.append((None, []))

        for _prefill_case, prefill_points in prefill_cases:
            prefill = None
            prefill_estimated = False
            prefill_sources: list[str] = []
            if prefill_points:
                prefill, prefill_estimated, prefill_sources = _project_metric(
                    prefill_points, "prefill", projection_weights, slopes
                )
            used = {
                id(point["config"]): point["config"]
                for point in [*decode_points, *prefill_points]
            }
            ram_values = [
                config["ram_gb"] for config in used.values() if config.get("ram_gb")
            ]
            latest = max(
                (str(config.get("latest_report_at") or "") for config in used.values()),
                default="",
            )
            quant_sources = sorted(set(decode_sources + prefill_sources))
            used_weights = sorted(
                {
                    str(config.get("weights") or "other")
                    for config in group
                    if str(config.get("quant")) in quant_sources
                }
            )
            weights = used_weights[0] if len(used_weights) == 1 else "mixed"
            case_key = (
                f"decode_{decode['case'] if decode else 'none'}|"
                f"prefill_{prefill['case'] if prefill else 'none'}"
            )
            normalized.append(
                {
                    "key": (
                        f"{model}|normalized|{REFERENCE_QUANT}|{residency}|{bucket}|{case_key}"
                    ),
                    "model": model,
                    "weights": weights,
                    "quant": REFERENCE_QUANT,
                    "residency": residency,
                    "ram_bucket": bucket,
                    "ram_gb": (
                        Counter(ram_values).most_common(1)[0][0] if ram_values else None
                    ),
                    "gpu_count": 1,
                    "expert_gb": REFERENCE_EXPERT_GB,
                    "decode": decode,
                    "prefill": prefill,
                    "combo": None,
                    "combo_n": 0,
                    "case_key": case_key,
                    "n_reports": sum(
                        int(config.get("n_reports") or 0) for config in used.values()
                    ),
                    "latest_report_at": latest or None,
                    "source_ids": [
                        source_id
                        for config in used.values()
                        for source_id in (config.get("source_ids") or [])
                    ],
                    "normalized": True,
                    "estimated": decode_estimated or prefill_estimated,
                    "reference_quant": REFERENCE_QUANT,
                    "source_quants": quant_sources,
                }
            )
    return normalized


def _config_key(observation: Observation) -> str:
    family = model_group(observation.model)
    weights = weights_source(observation.model, observation.quant)
    quant = normalize_quant(observation.quant)
    residency = observation.residency or "unknown"
    bucket = "resident" if residency == "resident" else ram_bucket(observation.ram_gb)
    decode_key, _ = _pick_measurement(observation, DECODE_CASES)
    prefill_key, _ = _pick_measurement(observation, PREFILL_CASES)
    cases = f"{decode_key or 'none'}|{prefill_key or 'none'}"
    return f"{family}|{weights}|{quant}|{residency}|{bucket}|{cases}"


def _build_configs(
    observations: list[Observation],
    settings: Settings,
    today: date,
) -> list[dict[str, Any]]:
    groups: dict[str, list[Observation]] = {}
    for observation in observations:
        if observation.gpu_count != 1:
            continue
        family = model_group(observation.model)
        weights = weights_source(observation.model, observation.quant)
        quant = normalize_quant(observation.quant)
        residency = observation.residency or "unknown"
        bucket = "resident" if residency == "resident" else ram_bucket(observation.ram_gb)
        decode_key, _ = _pick_measurement(observation, DECODE_CASES)
        prefill_keys = [
            key
            for key in PREFILL_CASES
            if (measurement := observation.measurements.get(key))
            and measurement.value > 0
        ]
        if not prefill_keys:
            prefill_keys = [None]
        for prefill_key in prefill_keys:
            cases = f"{decode_key or 'none'}|{prefill_key or 'none'}"
            key = (
                f"{family}|{weights}|{quant}|{residency}|{bucket}|{cases}"
            )
            groups.setdefault(key, []).append(observation)
    configs: list[dict[str, Any]] = []
    for key, reports in groups.items():
        family, weights, quant, residency, bucket, cases = key.split("|", 5)
        decode = aggregate_metric(reports, DECODE_CASES, settings, today)
        prefill_key = cases.split("|", 1)[1]
        prefill = (
            aggregate_metric(reports, [prefill_key], settings, today)
            if prefill_key != "none"
            else None
        )
        if not decode and not prefill:
            continue
        ram_values = [report.ram_gb for report in reports if report.ram_gb]
        profile = profile_for(reports[0].model, reports[0].quant)
        configs.append(
            {
                "key": key,
                "model": family,
                "weights": weights,
                "quant": quant,
                "residency": residency,
                "ram_bucket": None if residency == "resident" else bucket,
                "ram_gb": Counter(ram_values).most_common(1)[0][0] if ram_values else None,
                "gpu_count": 1,
                "expert_gb": profile.experts_gb if profile else None,
                "decode": decode,
                "prefill": prefill,
                "combo": None,
                "combo_n": 0,
                "case_key": cases,
                "n_reports": len(reports),
                "latest_report_at": max(
                    (report.reported_at or "" for report in reports), default=""
                ),
                "source_ids": [report.id for report in reports],
            }
        )
    return configs


def _add_config_combos(gpus: list[dict[str, Any]], settings: Settings) -> None:
    combo_weight = settings.aggregation.get("combo") or {}
    prefill_weight = float(combo_weight.get("prefill", 0.6))
    decode_weight = float(combo_weight.get("decode", 0.4))
    groups: dict[str, list[tuple[dict[str, Any], dict[str, Any]]]] = {}
    for gpu in gpus:
        for config in [
            *(gpu.get("configs") or []),
            *(gpu.get("normalized_configs") or []),
        ]:
            groups.setdefault(config["key"], []).append((gpu, config))
    for items in groups.values():
        usable = [
            (gpu, config) for gpu, config in items if config.get("decode") and config.get("prefill")
        ]
        decode_values = {gpu["id"]: config["decode"]["median"] for gpu, config in usable}
        prefill_values = {gpu["id"]: config["prefill"]["median"] for gpu, config in usable}
        decode_pct = percentile_ranks(decode_values)
        prefill_pct = percentile_ranks(prefill_values)
        # A percentile against one card is not a comparison. Keep the raw
        # decode/prefill value, but leave combo empty until there are peers.
        if len(usable) < 2:
            continue
        for gpu, config in usable:
            gpu_id = gpu["id"]
            config["combo"] = {
                "score": round(
                    prefill_weight * prefill_pct[gpu_id] + decode_weight * decode_pct[gpu_id],
                    1,
                ),
                "pct_decode": decode_pct[gpu_id],
                "pct_prefill": prefill_pct[gpu_id],
                "weights": {"prefill": prefill_weight, "decode": decode_weight},
            }
            config["combo_n"] = len(usable)


def _price_history_week(value: Any) -> tuple[int, int] | None:
    try:
        parsed = date.fromisoformat(str(value))
    except (TypeError, ValueError):
        return None
    iso = parsed.isocalendar()
    return (iso.year, iso.week)


def _downsample_price_history(
    snapshots: list[dict[str, Any]], daily_points: int = PRICE_HISTORY_DAILY_POINTS
) -> list[dict[str, Any]]:
    """Keep recent snapshots daily and older ones one per ISO week.

    The entire history is written into the static site payload, so shipping a
    daily history unfiltered would grow ``prices.json`` without bound.
    """
    if len(snapshots) <= daily_points:
        return snapshots
    older, recent = snapshots[:-daily_points], snapshots[-daily_points:]
    downsampled: list[dict[str, Any]] = []
    positions: dict[tuple[int, int], int] = {}
    for snapshot in older:
        bucket = _price_history_week(snapshot.get("source_date"))
        if bucket is None:
            # Keep snapshots with unparseable dates instead of merging them.
            downsampled.append(snapshot)
        elif bucket in positions:
            # Later snapshot in the same week wins, preserving chronological order.
            downsampled[positions[bucket]] = snapshot
        else:
            positions[bucket] = len(downsampled)
            downsampled.append(snapshot)
    return downsampled + recent


def build_site_data(settings: Settings) -> dict[str, Any]:
    observations = canonicalize_observations(load_observations(), load_gpu_merges())
    observations = flag_outliers(observations, settings)
    registry = load_registry_file()
    latest_prices_path = DATA_DIR / "prices" / "latest.json"
    latest_prices = (
        json.loads(latest_prices_path.read_text(encoding="utf-8"))
        if latest_prices_path.exists()
        else None
    )
    today = datetime.now(tz=UTC).date()
    by_gpu: dict[str, list[Observation]] = {}
    for observation in observations:
        if observation.gpu_key and not observation.outlier:
            by_gpu.setdefault(observation.gpu_key, []).append(observation)

    gpus: list[dict[str, Any]] = []
    for entry in registry:
        gpu_id = str(entry["id"])
        gpu_observations = by_gpu.get(gpu_id) or []
        price = _price_for(gpu_id, latest_prices)
        configs = _build_configs(gpu_observations, settings, today)
        configs.sort(
            key=lambda item: (
                item["model"],
                item["quant"],
                RESIDENCY_ORDER.index(item["residency"])
                if item["residency"] in RESIDENCY_ORDER
                else 99,
                item["ram_bucket"] or "",
            )
        )
        gpus.append(
            {
                "id": gpu_id,
                "name": entry.get("name") or gpu_id,
                "vendor": entry.get("vendor") or "Other",
                "vram_gb": entry.get("vram_gb"),
                "category": entry.get("category") or "discrete",
                "hwindex_id": entry.get("hwindex_id"),
                "aliases": entry.get("aliases") or [],
                "reports_count": entry.get("reports_count") or len(gpu_observations),
                "latest_report_at": entry.get("latest_report_at"),
                "price": price,
                "configs": configs,
                "normalized_configs": [],
            }
        )

    slopes = _quant_slopes(gpus)
    for gpu in gpus:
        gpu["normalized_configs"] = _normalized_configs(gpu["configs"], slopes)
        gpu["normalized_configs"].sort(
            key=lambda item: (
                RESIDENCY_ORDER.index(item["residency"])
                if item["residency"] in RESIDENCY_ORDER
                else 99,
                item["ram_bucket"] or "",
            )
        )

    _add_config_combos(gpus, settings)
    for gpu in gpus:
        price = gpu.get("price") or {}
        sold = price.get("median")
        current = price.get("current_estimate") or sold
        basis = "current_estimate" if price.get("current_estimate") else "median"
        for config in [*gpu["configs"], *gpu["normalized_configs"]]:
            if current and config.get("combo"):
                euro = float(current)
                config["value"] = {
                    "combo_per_1000_eur": round(config["combo"]["score"] / (euro / 1000), 1),
                    "price_eur": round(euro, 2),
                    "price_basis": basis,
                    "price_sold_eur": round(float(sold), 2) if sold else None,
                    "kind": "gpu_only",
                }
            else:
                config["value"] = None

    gpus.sort(key=lambda item: str(item["name"]).lower())

    benchmark_rows: list[dict[str, Any]] = []
    for observation in observations:
        benchmark_rows.append(
            {
                **observation.model_dump(mode="json"),
                "gpu_id": observation.gpu_key if observation.gpu_count == 1 else None,
                "model_family": model_family(observation.model),
                "model_group": model_group(observation.model),
                "weights": weights_source(observation.model, observation.quant),
                "ram_bucket": ram_bucket(observation.ram_gb),
                "config_key": _config_key(observation) if observation.gpu_count == 1 else None,
            }
        )
    benchmark_rows.sort(
        key=lambda item: (item.get("reported_at") or "", item.get("id") or ""),
        reverse=True,
    )

    prices_payload = latest_prices or {
        "source": "hwindex",
        "source_date": None,
        "fetched_at": None,
        "gpus": {},
        "attribution": "",
    }
    history = []
    history_dir = DATA_DIR / "prices" / "history"
    if history_dir.exists():
        for path in sorted(history_dir.glob("*.json")):
            try:
                snapshot = json.loads(path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                continue
            history.append(
                {
                    "source_date": snapshot.get("source_date"),
                    "gpus": {
                        gpu_id: {
                            "median": value.get("median"),
                            "current_estimate": value.get("current_estimate"),
                            "trend_7d_pct": value.get("trend_7d_pct"),
                            "recent_trend_pct": value.get("recent_trend_pct"),
                            "n": value.get("n"),
                            "price_type": value.get("price_type"),
                        }
                        for gpu_id, value in (snapshot.get("gpus") or {}).items()
                    },
                }
            )
        history = _downsample_price_history(history)

    configs_flat = [config for gpu in gpus for config in gpu["configs"]]
    normalized_flat = [config for gpu in gpus for config in gpu.get("normalized_configs") or []]
    residency_counts = Counter(config["residency"] for config in configs_flat)
    model_counts = Counter(config["model"] for config in configs_flat)
    quant_counts = Counter(config["quant"] for config in configs_flat)
    meta = {
        "generated_at": datetime.now(tz=UTC).isoformat(timespec="seconds"),
        "benchmarks_updated_at": max(
            (row.get("reported_at") or "" for row in benchmark_rows), default=None
        ),
        "prices_updated_at": prices_payload.get("source_date"),
        "counts": {
            "gpus": len(gpus),
            "reports": len(benchmark_rows),
            "single_gpu_reports": sum(1 for row in benchmark_rows if row.get("gpu_count") == 1),
            "outlier_reports": sum(1 for row in benchmark_rows if row.get("outlier")),
            "priced_gpus": sum(1 for gpu in gpus if gpu.get("price")),
            "configs": len(configs_flat),
            "normalized_configs": len(normalized_flat),
            "estimated_configs": sum(1 for config in normalized_flat if config.get("estimated")),
            "priced_configs": sum(
                1 for gpu in gpus for config in gpu["configs"] if gpu.get("price")
            ),
            "value_configs": sum(1 for config in configs_flat if config.get("value")),
            "normalized_value_configs": sum(1 for config in normalized_flat if config.get("value")),
            "resident_configs": residency_counts.get("resident", 0),
            "ram_resident_configs": residency_counts.get("ram_resident", 0),
            "low_ram_configs": residency_counts.get("low_ram", 0),
            "oversized_configs": residency_counts.get("oversized", 0),
            "unknown_residency_configs": residency_counts.get("unknown", 0),
        },
        "models": {
            "default": "qwen3.8-flash-next",
            "counts": dict(model_counts),
        },
        "weights": {
            "default": "ista",
            "counts": dict(Counter(config.get("weights", "other") for config in configs_flat)),
        },
        "quants": {
            "default": "IQ3_S",
            "counts": dict(quant_counts),
        },
        "residency": {
            "default": "all",
            "counts": dict(residency_counts),
        },
        "sources": {
            "benchmarks": {
                "name": "Niko1221/Strata community reports",
                "url": "https://github.com/Niko1221/Strata/tree/main/docs/bench-results",
            },
            "prices": {
                "name": "HWIndex",
                "url": "https://hwindex.de",
                "methodology": "https://hwindex.de/methodik.html",
                "citation": prices_payload.get("attribution"),
                "marketplace": "eBay.de",
                "kind": "sold",
                "window_days": 30,
            },
        },
        "methodology": {
            "version": "0.4",
            "reference_quant": REFERENCE_QUANT,
            "reference_expert_gb": REFERENCE_EXPERT_GB,
            "combo_weights": {
                "prefill": float((settings.aggregation.get("combo") or {}).get("prefill", 0.6)),
                "decode": float((settings.aggregation.get("combo") or {}).get("decode", 0.4)),
            },
            "recency_half_life_days": float(settings.aggregation.get("half_life_days", 90)),
            "tier_weights": TIER_WEIGHTS,
            "interpolation": (
                "context only for exact configs; all-cards view is quant-normalized "
                "to IQ3_S-class and flags estimated points"
            ),
        },
    }

    WEB_DATA_DIR.mkdir(parents=True, exist_ok=True)
    payloads = {
        "gpus": gpus,
        "benchmarks": benchmark_rows,
        "prices": {"latest": prices_payload, "history": history},
        "meta": meta,
    }
    for name, payload in payloads.items():
        (WEB_DATA_DIR / f"{name}.json").write_text(
            json.dumps(payload, ensure_ascii=False, separators=(",", ":")),
            encoding="utf-8",
        )

    DATA_DIR.joinpath("benchmarks").mkdir(parents=True, exist_ok=True)
    with DATA_DIR.joinpath("benchmarks", "observations.jsonl").open("w", encoding="utf-8") as fh:
        for row in benchmark_rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(
        f"export: {len(gpus)} GPUs, {len(configs_flat)} configs, "
        f"{len(benchmark_rows)} reports, {meta['counts']['priced_gpus']} with prices"
    )
    if meta["counts"]["outlier_reports"]:
        print(
            f"export: excluded {meta['counts']['outlier_reports']} outlier report(s) "
            "from configuration aggregation"
        )
        for row in benchmark_rows:
            if row.get("outlier"):
                print(f"  outlier {row['id']}: {row.get('outlier_reason')}")
    return payloads
