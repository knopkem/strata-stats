from strata_stats.benchmark.docs import (
    _extract_model,
    _extract_quant,
    parse_community_readme,
    parse_standard_results,
)

COMMUNITY = """# Community benchmark on RTX 3090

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


def test_model_detection_ignores_comparison_mentions() -> None:
    text = (
        "Original full 512-expert Flash-Next IQ2_XS, not Coder. "
        "The vision encoder ran on the CPU. The Coder and Swift variants were not tested."
    )
    assert _extract_model(text) == "qwen3.8-flash-next"
    assert _extract_model("Coder IQ1_M, Qwen3.8-Flash-Next") == "coder-qwen3.8"
    flash = "**Model family:** Qwen3.8-Flash-Next\n**Quantization:** UD-Q4_K_XL\nUnlike Swift, ..."
    assert _extract_model(flash) == "qwen3.8-flash-next"
    titled = (
        "# Strata benchmark — Qwen3.8 Flash Next (UD-Q4_K_XL)\n\nWhile vision=cpu helped Swift, ..."
    )
    assert _extract_model(titled) == "qwen3.8-flash-next"
    assert (
        _extract_quant("**Quantization:** Unsloth Dynamic UD-Q4_K_XL\nKV_VALUES = int8 q4_0 k8v4")
        == "UD-Q4_K_XL"
    )


def test_median_header_does_not_shift_columns() -> None:
    readme = """# Gyro-M community benchmark

## Hardware and software

- GPU: NVIDIA GeForce RTX 3090; 24 GB

## Model and configuration

- Model and quantization: Qwen3.8-Flash-Next-Gyro-M-TQ2_0

## Results

| Prompt size | Median prefill tok/s | Median decode tok/s | Median TTFT |
| --- | --- | --- | --- |
| 4K | 3021.3 | 109.6 | 1.38 s |
"""
    observation = parse_community_readme(readme, "test-median", "https://example.test")
    assert observation is not None
    assert observation.model == "gyro-m-qwen3.8"
    assert observation.quant == "TQ2_0"
    assert observation.measurements["prefill_4k"].value == 3021.3
    assert observation.measurements["decode_4k"].value == 109.6
    assert observation.measurements["ttft_4k"].value == 1.38


def test_community_readme() -> None:
    observation = parse_community_readme(COMMUNITY, "test", "https://example.test")
    assert observation is not None
    assert observation.gpu_key == "rtx-3090-24g"
    assert observation.tier == "community"
    assert observation.engine_version == "0.1.41"
    assert observation.quant == "IQ3_S"
    assert observation.measurements["prefill_4k"].value == 1000
    assert observation.measurements["decode_16k"].value == 59


def test_standard_results() -> None:
    results = {
        "format": "strata-standard-benchmark",
        "run": {"started_at": "2026-11-20T10:05:54Z", "status": "complete"},
        "hardware": {
            "gpus": [
                {
                    "device_index": 0,
                    "name": "NVIDIA GeForce RTX 3090",
                    "memory_bytes": 25769803776,
                }
            ]
        },
        "software": {"engine_version": "0.1.63"},
        "model": {"id": "qwen3.8-flash-next", "quantization": "UD-Q4_K_XL"},
        "configuration": {"context_tokens": 131072},
        "summaries": [
            {
                "phase": "performance",
                "case_id": "short",
                "metric": "decode_tps",
                "median": 68.7,
                "min": 68.6,
                "max": 70.2,
                "n": 3,
            },
            {
                "phase": "performance",
                "case_id": "prompt-4k",
                "metric": "prompt_tps",
                "median": 1384.2,
                "min": 1373.6,
                "max": 1388.9,
                "n": 3,
            },
        ],
    }
    observation = parse_standard_results(
        results, "standard-test", "https://example.test", "# Strata standard benchmark"
    )
    assert observation is not None
    assert observation.tier == "standard"
    assert observation.gpu_key == "rtx-3090-24g"
    assert observation.measurements["decode_short"].value == 68.7
    assert observation.measurements["prefill_4k"].value == 1384.2
