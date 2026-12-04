from strata_stats.normalize import (
    case_for_tokens,
    distinct_gpu_cores,
    model_family,
    normalize_gpu,
    parse_context,
    parse_quant,
    parse_range,
    per_card_vram,
)


def test_parse_quant_recognizes_nvfp4_formats() -> None:
    assert parse_quant("NVFP4 GPTQ") == "NVFP4"
    assert parse_quant("NVFP4-QAD checkpoint") == "NVFP4-QAD"
    assert parse_quant("UD-IQ4_XS v3.1") == "UD-IQ4_XS"


def test_deepseek_gsq_rco_is_not_qwen() -> None:
    assert model_family("DeepSeek-V4.1-Flash ISTA-DAS GSQ-RCO IQ2_XXS") == "deepseek"


def test_gpu_count_ignores_pcie_lanes_and_cpu_counts() -> None:
    assert normalize_gpu("Arc Pro B65: Strata v0.1.40.2 on PCIe Gen4 x16").count == 1
    assert normalize_gpu("RTX 4090 + dual Xeon E5-2699 v3").count == 1
    assert normalize_gpu("Arc Pro B70 (x16) + B60 (x8) layer split").count == 1
    assert normalize_gpu("2x decode speedup on one RTX 3090").count == 1


def test_gpu_count_reads_real_multipliers() -> None:
    assert normalize_gpu("2x RTX 3090").count == 2
    assert normalize_gpu("2× RTX 3060 12 GB").count == 2
    assert normalize_gpu("dual RTX 3060 12GB").count == 2
    assert normalize_gpu("two 4060 Ti cards").count == 2
    assert normalize_gpu("4x RTX 4090").count == 4


def test_parse_range_median_and_bracket() -> None:
    result = parse_range("179.4 [161.3–184.8]")
    assert result is not None
    assert result.median == 179.4
    assert result.minimum == 161.3
    assert result.maximum == 184.8


def test_parse_range_run_list() -> None:
    result = parse_range("886.8 / 922.6 / 922.8")
    assert result is not None
    assert result.median == 922.6


def test_parse_range_not_measured() -> None:
    assert parse_range("not measured") is None
    assert parse_range("n/a") is None


def test_gpu_vram_uses_marketed_capacity() -> None:
    gpu = normalize_gpu("NVIDIA GeForce RTX 4090; 23028 MiB reported VRAM")
    assert gpu.base_key == "rtx-4090"
    assert gpu.key == "rtx-4090-24g"
    assert gpu.vram_gb == 24


def test_gpu_p40_usable_vram_is_not_marketed_vram() -> None:
    gpu = normalize_gpu("2x Tesla P40 22 GB (Pascal, sm_61)")
    assert gpu.key == "tesla-p40-24g"
    assert gpu.count == 2


def test_gpu_variant_vram() -> None:
    assert normalize_gpu("RTX 3060 12 GB").key == "rtx-3060-12g"
    assert normalize_gpu("RTX 4060 Ti 8GB").key == "rtx-4060-ti-8g"
    assert normalize_gpu("RTX 5060 Ti 15GB").key == "rtx-5060-ti-16g"


def test_gpu_laptop_and_mobile() -> None:
    laptop = normalize_gpu("NVIDIA GeForce RTX 4090 Laptop 16GB")
    assert laptop.key == "rtx-4090-laptop"
    assert laptop.category == "mobile"
    assert laptop.vram_gb == 16
    assert normalize_gpu("AMD Radeon RX 6800M (gfx1031)").category == "mobile"


def test_gpu_mixed_system_detection() -> None:
    assert len(distinct_gpu_cores("NVIDIA GeForce RTX 4060 Ti + NVIDIA GeForce RTX 3090")) == 2
    assert distinct_gpu_cores("2x NVIDIA GeForce RTX 2080 Ti") == ["rtx-2080-ti"]


def test_context_ignores_prompt_plus_512() -> None:
    assert parse_context("Context: `--max-context` = prompt + 512") is None
    assert parse_context("Context 131,072 tokens") == 131072


def test_model_family_keeps_low_memory_editions_separate() -> None:
    assert model_family("Qwen3.8-Flash-Next-Gyro-S-TQ1_0") == "gyro-s-qwen3.8"
    assert model_family("Qwen3.8-Flash-Next-Gyro-M-TQ2_0") == "gyro-m-qwen3.8"
    assert model_family("swift-qwen3.8-flash-next") == "swift-qwen3.8"
    assert model_family("qwen3.8-flash-next-coder-iq1_m") == "coder-qwen3.8"
    assert model_family("qwen3.8-flash-next") == "qwen3.8-flash-next"
    assert model_family("Unsloth UD-Q4_K_XL") == "qwen3.8-flash-next"
    assert model_family("IQ3_S") == "qwen3.8-flash-next"
    assert model_family("ISTA GSQ-RCO") == "qwen3.8-flash-next"


def test_cases() -> None:
    assert case_for_tokens(4096) == "4k"
    assert case_for_tokens(32768) == "32k"
    assert case_for_tokens(128000) == "128k"


def test_gpu_board_partner_prefixes_do_not_create_duplicates() -> None:
    names = [
        "AMD RADEON AI PRO R9700",
        "ASUS TURBO RADEON AI PRO R9700",
        "Radeon AI PRO R9700",
    ]
    assert {normalize_gpu(name).key for name in names} == {"radeon-ai-pro-r9700-32g"}
    assert normalize_gpu("AMD RADEON VII").key == "radeon-vii-16g"
    assert normalize_gpu("Radeon VII").key == "radeon-vii-16g"
    assert normalize_gpu("Radeon PRO VII").key == "radeon-pro-vii-16g"


def test_distinct_gpu_cores_keeps_real_variants() -> None:
    assert distinct_gpu_cores("RTX 3070 + RTX 3070 Ti") == ["rtx-3070", "rtx-3070-ti"]
    assert distinct_gpu_cores("Radeon RX 6600M") == ["radeon-rx-6600m"]
    assert distinct_gpu_cores("Radeon 8060S") == ["radeon-8060s"]


def test_per_card_vram_divides_multi_gpu_totals() -> None:
    assert per_card_vram(normalize_gpu("RTX 2080 Ti 11GB"), 22, 2) == 11
    assert per_card_vram(normalize_gpu("RTX 8000"), 96, 2) == 48
    assert per_card_vram(normalize_gpu("RTX 6000"), 24, 2) == 24
    assert per_card_vram(normalize_gpu("RX 7800 XT"), 8, 2) == 16
    assert per_card_vram(normalize_gpu("CMP 170HX"), 64, 1, "modified 64 GB") == 64


def test_per_card_vram_uses_laptop_capacity() -> None:
    assert per_card_vram(normalize_gpu("RTX 4090 Laptop"), 24, 1) == 16
    assert per_card_vram(normalize_gpu("RTX 5090 Laptop"), 32, 1) == 24
    assert per_card_vram(normalize_gpu("RTX 5070 Ti Laptop"), 16, 1) == 12
