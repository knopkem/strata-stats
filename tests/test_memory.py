from strata_stats.memory import (
    classify_residency,
    enrich_observation,
    extract_hardware,
    model_group,
    normalize_quant,
    profile_for,
    quant_bits,
    ram_bucket,
    weights_source,
)
from strata_stats.models import Observation


def test_extract_hardware() -> None:
    info = extract_hardware("CPU: AMD Ryzen 7 5700X\nRAM: 64 GB DDR4-3200")
    assert info.cpu == "AMD Ryzen 7 5700X"
    assert info.ram_gb == 64
    assert info.ram_type == "DDR4"
    assert info.ram_speed_mts == 3200


def test_extract_ram_multiplier() -> None:
    info = extract_hardware("Ryzen 9 9950X3D, RAM: 2 × 32 GB DDR5 at 6400 MT/s (XMP)")
    assert info.ram_gb == 64
    info = extract_hardware("2x32GB DDR5-6000")
    assert info.ram_gb == 64
    info = extract_hardware("RAM: 4 × 16 GiB DDR4")
    assert info.ram_gb == 64


def test_extract_ram_before_label() -> None:
    info = extract_hardware("Ryzen 9 9950X3D, 92 GB RAM, Pop!_OS")
    assert info.ram_gb == 96


def test_extract_ram_from_mib() -> None:
    info = extract_hardware("RAM: 46,464 MiB installed")
    assert info.ram_gb == 48


def test_ram_bucket() -> None:
    assert ram_bucket(32) == "32GB"
    assert ram_bucket(64) == "64GB"
    assert ram_bucket(121) == "128GB"
    assert ram_bucket(None) == "unknown"


def test_normalize_quant() -> None:
    assert normalize_quant("Unsloth UD-Q4_K_XL") == "UD-Q4_K_XL"
    assert normalize_quant("iq3_s") == "IQ3_S"
    assert normalize_quant(None) == "unknown"
    assert normalize_quant("IQ3-XXS") == "IQ3_XXS"
    assert normalize_quant("IQ3_S (GSQ-RCO)") == "IQ3_S"
    assert normalize_quant("GSQ-RCO IQ3_S") == "IQ3_S"
    assert normalize_quant("UD-IQ4_XS-v31") == "UD-IQ4_XS"
    assert normalize_quant("UNSLOTH-UD-IQ4_XS") == "UD-IQ4_XS"
    assert normalize_quant("UNKNOWN") == "unknown"


def test_swift_is_grouped_with_flash() -> None:
    assert model_group("swift-qwen3.8") == "qwen3.8-flash-next"
    assert model_group("qwen3.8-flash-next") == "qwen3.8-flash-next"


def test_unsloth_quants_are_a_separate_weights_source() -> None:
    assert weights_source("qwen3.8-flash-next", "UD-IQ3_XXS") == "unsloth"
    assert weights_source("qwen3.8-flash-next", "UD-Q4_K_XL") == "unsloth"
    assert weights_source("qwen3.8-flash-next", "IQ3_S") == "ista"
    assert weights_source("swift-qwen3.8", "IQ3_S") == "ista"
    assert weights_source("gyro-s-qwen3.8", "TQ1_0") == "gyro"
    assert weights_source("gyro-m-qwen3.8", "TQ2_0") == "gyro"


def test_enrich_infers_missing_quant_from_model_or_title() -> None:
    observation = Observation(
        id="pr-1",
        source="pull_request",
        source_url="https://example.test/pull/1",
        title="RX 6800 XT / Qwen3.8-Flash-Next / UD-Q4_K_XL",
        model="Qwen3.8-Flash-Next",
        ram_gb=96,
        vram_gb=16,
        gpu_name="RX 6800 XT 16GB",
    )
    enriched = enrich_observation(
        observation,
        full_text=(
            "RX 6800 XT / Qwen3.8-Flash-Next / UD-Q4_K_XL\n"
            "Results, medians: decode 31 tok/s, prefill 900 tok/s."
        ),
    )
    assert enriched.quant == "UD-Q4_K_XL"
    assert enriched.residency == "ram_resident"


def test_enrich_prefers_unsloth_quant_from_model_name() -> None:
    observation = Observation(
        id="issue-5",
        source="issue",
        source_url="https://example.test/issues/5",
        title="RTX 3090 with Unsloth",
        model="Qwen3.8-Flash-Next Unsloth UD-IQ4_XS v31",
        quant="IQ4_XS",
        ram_gb=128,
        vram_gb=24,
        gpu_name="RTX 3090 24GB",
    )
    enriched = enrich_observation(observation, full_text="Qwen3.8-Flash-Next UD-IQ4_XS")
    assert enriched.quant == "UD-IQ4_XS"


def test_enrich_moves_quant_out_of_model_field() -> None:
    observation = Observation(
        id="pr-2",
        source="pull_request",
        source_url="https://example.test/pull/2",
        title="RX 6800 XT UD-IQ3_XXS",
        model="UD-IQ3_XXS",
        ram_gb=61,
        vram_gb=16,
        gpu_name="RX 6800 XT 16GB",
    )
    enriched = enrich_observation(observation, full_text="RX 6800 XT UD-IQ3_XXS")
    assert enriched.quant == "UD-IQ3_XXS"
    assert enriched.residency == "low_ram"


def test_enrich_repairs_kv_quant_to_nvfp4_from_text() -> None:
    observation = Observation(
        id="issue-7",
        source="issue",
        source_url="https://example.test/issues/7",
        title="NVFP4 benchmark",
        model="qwen3.8-flash-next",
        quant="Q4_0",
        ram_gb=96,
        vram_gb=16,
        gpu_name="RTX 5060 Ti 16GB",
    )
    enriched = enrich_observation(
        observation,
        full_text="Model and quantization: NVFP4 GPTQ ... --kv q4_0",
    )
    assert enriched.quant == "NVFP4"
    assert enriched.residency == "ram_resident"


def test_enrich_upgrades_short_iq4_alias_to_unsloth_pack() -> None:
    observation = Observation(
        id="issue-8",
        source="issue",
        source_url="https://example.test/issues/8",
        title="IQ4 benchmark",
        model="Qwen3.8-Flash-Next",
        quant="IQ4_XS",
        ram_gb=64,
        vram_gb=24,
        gpu_name="RTX 4090 24GB",
    )
    enriched = enrich_observation(
        observation,
        full_text="GPU Q8_0 vision first; the model was Unsloth UD-IQ4_XS v3.1",
    )
    assert enriched.quant == "UD-IQ4_XS"


def test_enrich_uses_model_quant_when_model_is_only_a_quant() -> None:
    observation = Observation(
        id="pr-11",
        source="pull_request",
        source_url="https://example.test/pull/11",
        title="two-quant benchmark",
        model="IQ3_S",
        quant="UD-IQ3_XXS",
        ram_gb=61,
        vram_gb=16,
        gpu_name="RX 6800 XT 16GB",
    )
    enriched = enrich_observation(
        observation,
        full_text="Two quants: UD-IQ3_XXS and IQ3_S on the same RX 6800 XT.",
    )
    assert enriched.quant == "IQ3_S"


def test_enrich_does_not_apply_first_ud_quant_to_all_rows() -> None:
    observation = Observation(
        id="pr-10",
        source="pull_request",
        source_url="https://example.test/pull/10",
        title="UD-IQ3_XXS + IQ3_S benchmark",
        model="IQ3_S",
        quant="IQ3_S",
        ram_gb=61,
        vram_gb=16,
        gpu_name="RX 6800 XT 16GB",
    )
    enriched = enrich_observation(
        observation,
        full_text=(
            "Two quants: UD-IQ3_XXS and IQ3_S on the same RX 6800 XT. "
            "Unsloth publishes no UD-IQ3_S."
        ),
    )
    assert enriched.quant == "IQ3_S"


def test_enrich_identifies_coder_iq1_m_pack() -> None:
    observation = Observation(
        id="issue-9",
        source="issue",
        source_url="https://example.test/issues/9",
        title="Qwen3.8 IQ1_M benchmark",
        model="Qwen3.8-Flash-Next",
        quant="IQ1_M",
        ram_gb=32,
        vram_gb=8,
        gpu_name="RX 5700 XT",
    )
    enriched = enrich_observation(
        observation,
        full_text="native pack coder-iq1_m with the GSQ-RCO IQ1_M files",
    )
    assert model_group(enriched.model) == "coder-qwen3.8"


def test_enrich_replaces_non_model_text_with_inferred_family() -> None:
    observation = Observation(
        id="pr-6",
        source="pull_request",
        source_url="https://example.test/pull/6",
        title="RX 7900 XTX benchmark",
        model="# [benchmark] rx 7900 xtx: engine 0.1.59",
        ram_gb=64,
        vram_gb=24,
        gpu_name="RX 7900 XTX 24GB",
    )
    enriched = enrich_observation(
        observation,
        full_text="RX 7900 XTX benchmark with Qwen3.8-Flash-Next IQ3_S",
    )
    assert model_group(enriched.model) == "qwen3.8-flash-next"


def test_enrich_infers_model_and_uses_llm_ram_fallback() -> None:
    observation = Observation(
        id="issue-3",
        source="issue",
        source_url="https://example.test/issues/3",
        title="Community benchmark on RX 6800 XT",
        model=None,
        quant="IQ3_XXS",
        ram_gb=48,
        vram_gb=16,
        gpu_name="RX 6800 XT 16GB",
    )
    enriched = enrich_observation(
        observation,
        full_text="Qwen3.8-Flash-Next IQ3_XXS on RX 6800 XT, 48 GB RAM",
    )
    assert model_group(enriched.model) == "qwen3.8-flash-next"
    assert enriched.residency == "low_ram"


def test_huggingface_quant_profiles_are_registered() -> None:
    nvfp4 = profile_for("qwen3.8-flash-next", "NVFP4")
    qad = profile_for("qwen3.8-flash-next", "NVFP4-QAD")
    iq3ks = profile_for("qwen3.8-flash-next", "IQ3KS")
    assert nvfp4 is not None and round(nvfp4.experts_gb, 1) == 63.3
    assert qad is not None and round(qad.experts_gb, 1) == 63.3
    assert iq3ks is not None and round(iq3ks.experts_gb, 1) == 50.0
    assert quant_bits("NVFP4") == 4.5
    assert quant_bits("NVFP4-QAD") == 4.5
    assert quant_bits("IQ3KS") == 3.35


def test_6800xt_64gb_iq3_s_is_ram_resident() -> None:
    residency, evidence = classify_residency(
        "",
        quant="IQ3_S",
        model="qwen3.8-flash-next",
        vram_total_gb=16,
        ram_gb=64,
        category="discrete",
        model_size_gb=None,
    )
    assert residency == "ram_resident"
    assert "50.0 GB experts" in evidence


def test_6800xt_64gb_unsloth_iq3_xxs_is_ram_resident() -> None:
    residency, _ = classify_residency(
        "",
        quant="UD-IQ3_XXS",
        model="qwen3.8-flash-next",
        vram_total_gb=16,
        ram_gb=64,
        category="discrete",
        model_size_gb=None,
    )
    assert residency == "ram_resident"


def test_6800xt_64gb_unsloth_iq4_is_low_ram() -> None:
    residency, _ = classify_residency(
        "",
        quant="UD-IQ4_XS",
        model="qwen3.8-flash-next",
        vram_total_gb=16,
        ram_gb=64,
        category="discrete",
        model_size_gb=None,
    )
    assert residency == "low_ram"


def test_6800xt_64gb_unsloth_q4_is_oversized() -> None:
    residency, _ = classify_residency(
        "",
        quant="UD-Q4_K_XL",
        model="qwen3.8-flash-next",
        vram_total_gb=16,
        ram_gb=64,
        category="discrete",
        model_size_gb=None,
    )
    assert residency == "oversized"


def test_classify_large_card_resident() -> None:
    residency, _ = classify_residency(
        "",
        quant="IQ3_S",
        model="qwen3.8-flash-next",
        vram_total_gb=96,
        ram_gb=128,
        category="discrete",
        model_size_gb=None,
    )
    assert residency == "resident"


def test_classify_explicit_resident_wording() -> None:
    residency, _ = classify_residency(
        "all experts are resident in VRAM",
        quant="IQ2_XS",
        model="qwen3.8-flash-next",
        vram_total_gb=48,
        ram_gb=128,
        category="discrete",
        model_size_gb=None,
    )
    assert residency == "resident"
