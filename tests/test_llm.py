import pytest

from strata_stats.benchmark.llm import (
    LlmMeasurement,
    LlmReport,
    _is_benchmark_candidate,
    _issue_number,
    _json_payload,
    _observation_from_report,
)
from strata_stats.models import Observation


def issue() -> dict:
    return {"number": 1, "html_url": "https://example.test/1", "title": "test"}


def report(*measurements: LlmMeasurement) -> LlmReport:
    return LlmReport(
        gpu_name="Radeon RX 6600M",
        model="Inkling-2-Mini-SQ-15",
        quant="SQ-15",
        measurements=list(measurements),
    )


def measurement(**kwargs) -> LlmMeasurement:
    return LlmMeasurement(source_quote="measured value", **kwargs)


def test_pull_requests_are_candidates_without_benchmark_in_title() -> None:
    pr = {
        "number": 42,
        "title": "Add RX 6850M XT results",
        "pull_request": {"merged_at": None},
    }
    issue = {"number": 43, "title": "Add RX 6850M XT results"}

    assert _is_benchmark_candidate(pr) is True
    assert _is_benchmark_candidate(issue) is False
    assert _is_benchmark_candidate({"number": 44, "title": "benchmark report"}) is True


def test_json_payload_accepts_fences_and_preamble() -> None:
    assert _json_payload('{"issue_kind": "other", "reports": []}') == {
        "issue_kind": "other",
        "reports": [],
    }
    assert _json_payload('```json\n{"issue_kind": "other"}\n```') == {
        "issue_kind": "other"
    }
    assert _json_payload('Here is the result:\n{"issue_kind": "other"}') == {
        "issue_kind": "other"
    }


def test_json_payload_rejects_empty_or_non_object_content() -> None:
    with pytest.raises(ValueError, match="empty response content"):
        _json_payload("   \n")
    with pytest.raises(ValueError, match="expected a JSON object"):
        _json_payload("[1, 2, 3]")


def test_custom_case_maps_from_prompt_tokens() -> None:
    observation = _observation_from_report(
        issue(),
        report(measurement(metric="decode_tps", value=13.898, case="custom", prompt_tokens=136)),
        0,
    )
    assert observation is not None
    assert observation.measurements["decode_short"].value == 13.898


def test_custom_decode_without_prompt_defaults_to_short() -> None:
    observation = _observation_from_report(
        issue(),
        report(
            measurement(
                metric="decode_tps",
                value=13.29,
                case="custom",
                output_tokens=128,
            )
        ),
        0,
    )
    assert observation is not None
    assert observation.measurements["decode_short"].value == 13.29


def test_custom_case_is_kept_when_it_cannot_be_mapped() -> None:
    observation = _observation_from_report(
        issue(),
        report(measurement(metric="prefill_tps", value=641.27, case="custom")),
        0,
    )
    assert observation is not None
    assert observation.measurements["prefill_custom"].value == 641.27


def test_mixed_gpu_report_is_not_attributed_to_one_card() -> None:
    mixed = LlmReport(
        gpu_name="RTX 3070 + RTX 3070 Ti",
        gpu_count=2,
        vram_gb=16,
        measurements=[measurement(metric="decode_tps", value=42.0, case="short")],
    )
    observation = _observation_from_report(issue(), mixed, 0)
    assert observation is not None
    assert observation.gpu_key is None
    assert observation.gpu_base_key is None
    assert observation.gpu_count == 2


def test_multi_gpu_vram_total_becomes_per_card() -> None:
    report = LlmReport(
        gpu_name="RTX 2080 Ti 11GB",
        gpu_count=2,
        vram_gb=22,
        measurements=[measurement(metric="decode_tps", value=30.0, case="short")],
    )
    observation = _observation_from_report(issue(), report, 0)
    assert observation is not None
    assert observation.gpu_key == "rtx-2080-ti-11g"
    assert observation.vram_gb == 11


def test_title_multiplier_overrides_llm_single_gpu_count() -> None:
    multi = {
        "number": 43,
        "html_url": "https://example.test/issues/43",
        "title": "2x RTX 4090 (TRX40, layer split)",
        "body": "",
    }
    observation = _observation_from_report(
        multi,
        report(measurement(metric="decode_tps", value=42.0, case="short")),
        0,
    )
    assert observation is not None
    assert observation.gpu_count == 2


def test_title_speedup_is_not_a_gpu_count() -> None:
    single = {
        "number": 44,
        "html_url": "https://example.test/issues/44",
        "title": "2x decode speedup on one Radeon RX 6600M",
        "body": "",
    }
    observation = _observation_from_report(
        single,
        report(measurement(metric="decode_tps", value=42.0, case="short")),
        0,
    )
    assert observation is not None
    assert observation.gpu_count == 1


def test_pull_request_report_uses_pr_identity() -> None:
    pr = {
        "number": 42,
        "html_url": "https://example.test/pull/42",
        "title": "benchmark",
        "pull_request": {"merged_at": None},
    }
    observation = _observation_from_report(
        pr,
        report(measurement(metric="decode_tps", value=13.9, case="short")),
        0,
    )
    assert observation is not None
    assert observation.id == "pr-42-llm-0"
    assert observation.source == "pull_request"


def test_issue_number_accepts_pull_request_observations() -> None:
    observation = Observation(
        id="pr-42-llm-0",
        source="pull_request",
        source_url="https://example.test/pull/42",
        title="benchmark",
        gpu_name="Radeon RX 6600M",
    )
    assert _issue_number(observation) == 42


def test_repeated_measurements_use_median_and_lower_confidence() -> None:
    report = LlmReport(
        gpu_name="Radeon RX 6600M",
        confidence=0.8,
        measurements=[
            measurement(metric="decode_tps", value=105.0, case="short"),
            measurement(metric="decode_tps", value=177.1, case="short"),
        ],
    )
    observation = _observation_from_report(issue(), report, 0)
    assert observation is not None
    combined = observation.measurements["decode_short"]
    assert combined.value == 141.05
    assert combined.minimum == 105.0
    assert combined.maximum == 177.1
    assert combined.n == 2
    assert observation.confidence == 0.7
