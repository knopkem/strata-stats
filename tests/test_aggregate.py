from datetime import UTC, date, datetime, timedelta

from strata_stats.benchmark.aggregate import (
    REFERENCE_EXPERT_GB,
    _build_configs,
    _downsample_price_history,
    _metric_points,
    _normalized_configs,
    _quant_slopes,
    _value,
    aggregate_metric,
    effective_n,
    flag_outliers,
    percentile_ranks,
    weighted_median,
)
from strata_stats.benchmark.registry import canonicalize_observations
from strata_stats.config import Settings
from strata_stats.models import Measurement, Observation
from strata_stats.normalize import model_family


def observation(
    gpu_key: str,
    value: float,
    *,
    case: str = "4k",
    reported_at: str = "2026-11-01",
    tier: str = "community",
) -> Observation:
    return Observation(
        id=f"{gpu_key}-{value}",
        source_url="https://example.test",
        title="test",
        reported_at=reported_at,
        tier=tier,  # type: ignore[arg-type]
        gpu_key=gpu_key,
        gpu_base_key=gpu_key.rsplit("-", 1)[0],
        gpu_name=gpu_key,
        measurements={
            "prefill_4k": Measurement(value=value, case=case, n=3),
        },
    )


def test_weighted_median() -> None:
    assert weighted_median([(10, 1), (20, 1), (100, 1)]) == 20
    assert weighted_median([(10, 3), (100, 1)]) == 10


def test_effective_n() -> None:
    assert effective_n([(10, 1), (20, 1)]) == 2


def test_percentile_ranks() -> None:
    ranks = percentile_ranks({"a": 10, "b": 20, "c": 30})
    assert ranks == {"a": 16.7, "b": 50.0, "c": 83.3}


def test_aggregate_metric_recency_weighting() -> None:
    settings = Settings(raw={"aggregation": {"half_life_days": 90}})
    today = datetime(2026, 12, 1, tzinfo=UTC).date()
    observations = [
        observation("rtx-3090-24g", 100, reported_at="2026-11-25", tier="standard"),
        observation("rtx-3090-24g", 200, reported_at="2025-01-01", tier="community"),
    ]
    result = aggregate_metric(observations, ["prefill_4k"], settings, today)
    assert result is not None
    assert result["median"] < 150
    assert result["n_reports"] == 2


def config(
    quant: str,
    size: float,
    decode: float,
    prefill: float,
    *,
    decode_case: str = "short",
    prefill_case: str = "4k",
) -> dict:
    return {
        "model": "qwen3.8-flash-next",
        "weights": "ista",
        "residency": "ram_resident",
        "ram_bucket": "64GB",
        "ram_gb": 64,
        "quant": quant,
        "expert_gb": size,
        "decode": {"median": decode, "case": decode_case, "n_reports": 1, "n_eff": 1.0},
        "prefill": {
            "median": prefill,
            "case": prefill_case,
            "n_reports": 1,
            "n_eff": 1.0,
        },
        "n_reports": 1,
        "latest_report_at": "2026-11-01",
        "source_ids": [quant],
    }


def test_normalizes_exact_reference_quant() -> None:
    normalized = _normalized_configs([config("IQ3_S", REFERENCE_EXPERT_GB, 90, 1000)], {})
    assert len(normalized) == 1
    assert normalized[0]["quant"] == "IQ3_S"
    assert normalized[0]["estimated"] is False
    assert normalized[0]["decode"]["median"] == 90
    assert "|normalized|" in normalized[0]["key"]


def test_interpolates_between_quant_sizes() -> None:
    normalized = _normalized_configs(
        [
            config("IQ2_XS", 40, 100, 800),
            config("IQ4_XS", 60, 50, 1200),
        ],
        {},
    )
    assert len(normalized) == 1
    item = normalized[0]
    assert item["estimated"] is True
    assert item["decode"]["median"] == 70.71
    assert item["prefill"]["median"] == 979.8
    assert item["source_quants"] == ["IQ2_XS", "IQ4_XS"]


def test_projects_single_sided_measurement_with_global_slope() -> None:
    normalized = _normalized_configs(
        [config("IQ2_XS", 40, 100, 800)],
        {("ista", "decode"): -0.02, ("ista", "prefill"): 0.0},
    )
    item = normalized[0]
    assert item["estimated"] is True
    assert item["decode"]["median"] == 81.87
    assert item["prefill"]["median"] == 800


def test_normalizes_one_sided_decode_or_prefill() -> None:
    decode_only = config("IQ3_S", REFERENCE_EXPERT_GB, 90, 1000)
    decode_only["prefill"] = None
    normalized = _normalized_configs([decode_only], {})
    assert len(normalized) == 1
    assert normalized[0]["decode"]["median"] == 90
    assert normalized[0]["prefill"] is None
    assert normalized[0]["case_key"] == "decode_short|prefill_none"

    prefill_only = config("IQ3_S", REFERENCE_EXPERT_GB, 90, 1000)
    prefill_only["decode"] = None
    normalized = _normalized_configs([prefill_only], {})
    assert len(normalized) == 1
    assert normalized[0]["decode"] is None
    assert normalized[0]["prefill"]["median"] == 1000
    assert normalized[0]["case_key"] == "decode_none|prefill_4k"


def test_build_configs_keeps_each_measured_prefill_context() -> None:
    observation = Observation(
        id="multi-context",
        source_url="https://example.test",
        title="test",
        gpu_key="rx-7900-xt-20g",
        gpu_name="RX 7900 XT 20GB",
        model="Qwen3.8-Flash-Next",
        quant="IQ3_S",
        measurements={
            "decode_short": Measurement(value=86.8, case="short"),
            "prefill_4k": Measurement(value=1683, case="4k"),
            "prefill_16k": Measurement(value=3019, case="16k"),
            "prefill_32k": Measurement(value=2832, case="32k"),
        },
    )
    configs = _build_configs(
        [observation],
        Settings(raw={"aggregation": {"half_life_days": 90}}),
        datetime(2026, 12, 1, tzinfo=UTC).date(),
    )
    by_case = {config["case_key"]: config for config in configs}
    assert set(by_case) == {
        "decode_short|prefill_4k",
        "decode_short|prefill_16k",
        "decode_short|prefill_32k",
    }
    assert by_case["decode_short|prefill_4k"]["prefill"]["median"] == 1683
    assert by_case["decode_short|prefill_16k"]["prefill"]["median"] == 3019
    assert by_case["decode_short|prefill_32k"]["prefill"]["median"] == 2832


def test_exact_reference_quant_beats_other_quants_in_same_group() -> None:
    target = config("IQ3_S", REFERENCE_EXPERT_GB, 86.8, 1683)
    higher = config("UD-Q5_K_XL", 92, 16.2, 226)
    normalized = _normalized_configs([target, higher], {})
    assert len(normalized) == 1
    assert normalized[0]["decode"]["median"] == 86.8
    assert normalized[0]["prefill"]["median"] == 1683
    assert normalized[0]["estimated"] is False
    assert normalized[0]["source_quants"] == ["IQ3_S"]


def test_normalized_configs_keep_each_prefill_context() -> None:
    four_k = config("IQ3_S", REFERENCE_EXPERT_GB, 90, 1683)
    sixteen_k = config("IQ3_S", REFERENCE_EXPERT_GB, 90, 3019)
    sixteen_k["prefill"] = {**sixteen_k["prefill"], "case": "16k"}
    normalized = _normalized_configs([four_k, sixteen_k], {})
    assert len(normalized) == 2
    assert {row["prefill"]["case"] for row in normalized} == {"4k", "16k"}
    assert {row["decode"]["case"] for row in normalized} == {"short"}
    assert {row["case_key"] for row in normalized} == {
        "decode_short|prefill_4k",
        "decode_short|prefill_16k",
    }


def test_normalized_configs_keep_other_decode_cases_visible() -> None:
    other_case = config("IQ3_S", REFERENCE_EXPERT_GB, 90, 3540, decode_case="8k")
    normalized = _normalized_configs([other_case], {})
    assert len(normalized) == 1
    assert normalized[0]["decode"]["case"] == "8k"
    assert normalized[0]["prefill"]["case"] == "4k"


def test_normalized_configs_ignore_non_qwen_models() -> None:
    other = config("Q4_K_M", REFERENCE_EXPERT_GB, 90, 3540)
    other["model"] = "ornith"
    assert _normalized_configs([other], {}) == []


def test_quant_slopes_are_keyed_by_weights_source() -> None:
    slopes = _quant_slopes(
        [
            {
                "id": "test",
                "configs": [
                    config("IQ2_XS", 40, 100, 800),
                    config("IQ3_S", 50, 80, 900),
                ],
            }
        ]
    )
    assert ("ista", "decode") in slopes
    assert slopes[("ista", "decode")] < 0


def test_metric_case_priority_prefers_four_k_prefill() -> None:
    case, points = _metric_points(
        [
            config("IQ2_XS", 40, 100, 800, prefill_case="2k"),
            config("IQ3_S", 50, 90, 1000, prefill_case="4k"),
        ],
        "prefill",
    )
    assert case == "4k"
    assert [point["quant"] for point in points] == ["IQ3_S"]


def test_model_family() -> None:
    assert model_family("qwen3.8-flash-next-unsloth-ud-q4_k_xl") == "qwen3.8-flash-next"
    assert model_family("swift-qwen3.8-flash-next-iq2_xs") == "swift-qwen3.8"
    assert model_family("deepseek-v4.1-flash") == "deepseek"
    assert model_family(None) == "unknown"


def test_canonicalize_merges_single_vram_variant() -> None:
    a = observation("rtx-5090", 100)
    a = a.model_copy(update={"gpu_base_key": "rtx-5090", "vram_gb": 32})
    b = observation("rtx-5090-32g", 110)
    b = b.model_copy(update={"gpu_base_key": "rtx-5090", "vram_gb": 32})
    merged = canonicalize_observations([a, b])
    assert {item.gpu_key for item in merged} == {"rtx-5090-32g"}


def test_canonicalize_merges_board_partner_variants() -> None:
    a = observation("amd-radeon-ai-pro-r9700", 100).model_copy(
        update={
            "gpu_name": "AMD RADEON AI PRO R9700",
            "gpu_base_key": "amd-radeon-ai-pro-r9700",
            "vram_gb": 34,
        }
    )
    b = observation("radeon-ai-pro-r9700-32g", 110).model_copy(
        update={
            "gpu_name": "Radeon AI PRO R9700",
            "gpu_base_key": "radeon-ai-pro-r9700",
            "vram_gb": 32,
        }
    )
    merged = canonicalize_observations([a, b])
    assert {item.gpu_key for item in merged} == {"radeon-ai-pro-r9700-32g"}
    assert {item.vram_gb for item in merged} == {32}


def test_canonicalize_drops_heterogeneous_gpu_key() -> None:
    mixed = observation("rtx-3070", 100).model_copy(
        update={
            "gpu_name": "RTX 3070 + RTX 3070 Ti",
            "gpu_base_key": "rtx-3070",
            "gpu_count": 2,
            "vram_gb": 16,
        }
    )
    merged = canonicalize_observations([mixed])
    assert merged[0].gpu_key is None
    assert merged[0].vram_gb is None


def test_duplicate_candidates_surfaces_brand_aliases() -> None:
    from strata_stats.benchmark.registry import duplicate_candidates

    entries = [
        {
            "id": "rtx-4090-24g",
            "name": "RTX 4090 24GB",
            "vram_gb": 24,
            "category": "discrete",
            "aliases": [],
            "reports_count": 5,
        },
        {
            "id": "tuf-rtx-4090-24g",
            "name": "ASUS TUF RTX 4090 24GB",
            "vram_gb": 24,
            "category": "discrete",
            "aliases": [],
            "reports_count": 1,
        },
        {
            "id": "rtx-4090-48g",
            "name": "RTX 4090 48GB",
            "vram_gb": 48,
            "category": "discrete",
            "aliases": [],
            "reports_count": 1,
        },
    ]
    pairs = duplicate_candidates(entries)
    assert [(left["id"], right["id"]) for _, left, right in pairs] == [
        ("rtx-4090-24g", "tuf-rtx-4090-24g")
    ]


def test_duplicate_candidates_ignores_compact_variant_suffixes() -> None:
    from strata_stats.benchmark.registry import duplicate_candidates

    entries = [
        {
            "id": "rtx-5090-32g",
            "name": "RTX 5090 32GB",
            "vram_gb": 32,
            "category": "discrete",
            "reports_count": 27,
        },
        {
            "id": "rtx-5090d-32g",
            "name": "RTX 5090D 32GB",
            "vram_gb": 32,
            "category": "discrete",
            "reports_count": 1,
        },
    ]
    assert duplicate_candidates(entries) == []


def test_confirmed_merge_rewrites_key_and_base() -> None:
    source = observation("rx-7900", 100).model_copy(
        update={"gpu_name": "RX 7900", "gpu_base_key": "rx-7900"}
    )
    merged = canonicalize_observations([source], {"rx-7900": "rx-7900-xt-20g"})
    assert merged[0].gpu_key == "rx-7900-xt-20g"
    assert merged[0].gpu_base_key == "rx-7900-xt"


def test_committed_registry_has_no_duplicate_candidates() -> None:
    from strata_stats.benchmark.registry import duplicate_candidates, load_registry_file

    assert duplicate_candidates(load_registry_file()) == []


def _outlier_observation(
    id: str,
    decode: float,
    *,
    prefill: float | None = 1600.0,
    engine: str = "0.1.47",
) -> Observation:
    measurements = {
        "decode_short": Measurement(value=decode, case="short"),
    }
    if prefill is not None:
        measurements["prefill_4k"] = Measurement(value=prefill, case="4k")
    return Observation(
        id=id,
        source_url="https://example.test",
        title="test",
        reported_at="2026-10-22",
        tier="ad_hoc",
        gpu_key="rtx-4070-ti-super-16g",
        gpu_base_key="rtx-4070-ti-super",
        gpu_name="RTX 4070 Ti Super 16GB",
        engine_version=engine,
        model="qwen3.8-flash-next",
        quant="IQ3_XXS",
        residency="ram_resident",
        ram_gb=64,
        measurements=measurements,
    )


def test_flag_outliers_flags_fast_partial_probe() -> None:
    complete = _outlier_observation("complete", 80.8)
    partial = _outlier_observation("partial", 177.1, prefill=None)
    settings = Settings(raw={"aggregation": {"outlier_ratio": 1.6}})
    flagged = flag_outliers([complete, partial], settings)
    by_id = {item.id: item for item in flagged}
    assert by_id["complete"].outlier is False
    assert by_id["partial"].outlier is True
    assert "2.19" in (by_id["partial"].outlier_reason or "")


def test_flag_outliers_requires_a_complete_same_engine_peer() -> None:
    partial = _outlier_observation("partial", 177.1, prefill=None)
    other_engine = _outlier_observation("other", 80.8, engine="0.1.50")
    settings = Settings(raw={"aggregation": {"outlier_ratio": 1.6}})
    flagged = flag_outliers([partial, other_engine], settings)
    assert all(not item.outlier for item in flagged)


def test_flag_outliers_catches_secondary_vision_probe() -> None:
    probe = _outlier_observation("probe", 60.0, prefill=None).model_copy(
        update={"notes": "Vision encoder A/B test, Arm C"}
    )
    settings = Settings(raw={"aggregation": {"outlier_ratio": 1.6}})
    flagged = flag_outliers([probe], settings)
    assert flagged[0].outlier is True
    assert "secondary" in (flagged[0].outlier_reason or "")


def test_value_uses_current_estimate_when_available() -> None:
    value = _value(100.0, {"median": 760.0, "current_estimate": 888.0})
    assert value is not None
    assert value["price_eur"] == 888.0
    assert value["price_sold_eur"] == 760.0
    assert value["price_basis"] == "current_estimate"


def test_value_falls_back_to_sold_median() -> None:
    value = _value(100.0, {"median": 760.0})
    assert value is not None
    assert value["price_eur"] == 760.0
    assert value["price_basis"] == "median"


def _price_snapshots(days: int) -> list[dict[str, str]]:
    start = date(2026, 1, 1)
    return [
        {"source_date": (start + timedelta(days=offset)).isoformat()} for offset in range(days)
    ]


def test_downsample_price_history_is_a_noop_within_limit() -> None:
    snapshots = _price_snapshots(10)
    assert _downsample_price_history(snapshots, daily_points=10) == snapshots


def test_downsample_price_history_keeps_recent_daily_and_older_weekly() -> None:
    snapshots = _price_snapshots(130)
    result = _downsample_price_history(snapshots, daily_points=120)

    assert result[-120:] == snapshots[-120:]
    older = snapshots[:-120]
    last_per_week: dict[tuple[int, int], str] = {}
    for snapshot in older:
        parsed = date.fromisoformat(snapshot["source_date"])
        iso = parsed.isocalendar()
        last_per_week[(iso.year, iso.week)] = snapshot["source_date"]
    assert [snapshot["source_date"] for snapshot in result[:-120]] == list(last_per_week.values())


def test_downsample_price_history_keeps_unparseable_dates() -> None:
    snapshots = [{"source_date": "unknown"}, *_price_snapshots(10)]
    result = _downsample_price_history(snapshots, daily_points=5)
    assert result[0] == {"source_date": "unknown"}
    assert result[-5:] == snapshots[-5:]
