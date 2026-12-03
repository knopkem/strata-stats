from strata_stats.benchmark.llm import LlmExtraction, _normalize_payload


def test_normalizes_benchmark_report_aliases() -> None:
    payload = {
        "issue_kind": "benchmark_report",
        "reports": [
            {
                "gpu_name": "RX 6600M",
                "vram_gb": 8.0,
                "system_ram_gb": 16.0,
                "measurements": [
                    {
                        "metric": "decode_speed",
                        "value": "13.9 tok/s",
                        "case": "45k",
                        "source_quote": "13.9 tok/s",
                    }
                ],
            }
        ],
    }
    extraction = LlmExtraction.model_validate(_normalize_payload(payload))
    assert extraction.issue_kind == "measurement_report"
    assert extraction.reports[0].vram_gb == 8
    assert extraction.reports[0].system_ram_gb == 16
    assert extraction.reports[0].measurements[0].metric == "decode_tps"
    assert extraction.reports[0].measurements[0].case == "custom"


def test_flattens_metric_keyed_measurements() -> None:
    payload = {
        "issue_kind": "measurement_report",
        "reports": [
            {
                "gpu_name": "RX 6600M",
                "measurements": [
                    {
                        "decode_speed": 13.9,
                        "prompt_speed": 641.3,
                        "source_quote": "13.9 / 641.3",
                    }
                ],
            }
        ],
    }
    extraction = LlmExtraction.model_validate(_normalize_payload(payload))
    metrics = {item.metric for item in extraction.reports[0].measurements}
    assert metrics == {"decode_tps", "prefill_tps"}


def test_drops_reports_without_gpu_name() -> None:
    payload = {
        "issue_kind": "measurement_report",
        "reports": [
            {
                "model_name": "Inkling-2",
                "measurements": [
                    {
                        "metric": "decode_tps",
                        "value": 10,
                        "case": "short",
                        "source_quote": "10 tok/s",
                    }
                ],
            }
        ],
    }
    extraction = LlmExtraction.model_validate(_normalize_payload(payload))
    assert extraction.issue_kind == "other"
    assert extraction.reports == []
