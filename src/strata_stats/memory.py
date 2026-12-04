from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

from .models import Observation
from .normalize import clean_text, model_family, parse_quant

Residency = Literal[
    "resident",
    "ram_resident",
    "low_ram",
    "oversized",
    "unknown",
]

KNOWN_MODEL_FAMILIES = {
    "qwen3.8-flash-next",
    "swift-qwen3.8",
    "gyro-m-qwen3.8",
    "gyro-s-qwen3.8",
    "gyro-qwen3.8",
    "coder-qwen3.8",
    "deepseek",
    "ornith",
    "inkling",
    "hy4",
}


# Sizes are from Strata's docs/MODELS.md, QUANTS.md and Unsloth's model card.
# "experts" is the resident expert footprint; "resident" is the model payload
# that must fit in VRAM for a fully GPU-resident run. For Unsloth files the
# n-gram/PLE table is intentionally memory-mapped and is not counted as spill.
# "headroom" is the documented RAM reserve for the OS, engine, and buffers.
@dataclass(frozen=True)
class ModelProfile:
    experts_gb: float
    resident_gb: float
    download_gb: float | None
    headroom_gb: float


MODEL_PROFILES: dict[tuple[str, str], ModelProfile] = {
    # ISTA-DASLab Qwen3.8 Flash-Next GSQ-RCO
    ("qwen3.8-flash-next", "Q2_0"): ModelProfile(34.0, 37.6, 66.4, 10.0),
    ("qwen3.8-flash-next", "IQ2_XS"): ModelProfile(35.5, 39.2, 68.0, 10.0),
    ("qwen3.8-flash-next", "IQ3_XXS"): ModelProfile(43.0, 47.0, 75.8, 10.0),
    ("qwen3.8-flash-next", "IQ3_S"): ModelProfile(50.0, 54.8, 83.6, 10.0),
    # Coder and Gyro are pruned low-memory editions.
    ("coder-qwen3.8", "IQ1_M"): ModelProfile(23.0, 29.6, 58.4, 10.0),
    ("gyro-s-qwen3.8", "TQ1_0"): ModelProfile(25.8, 27.6, 58.5, 10.0),
    ("gyro-m-qwen3.8", "TQ2_0"): ModelProfile(29.7, 31.5, None, 10.0),
    # Unsloth Dynamic. The expert figures are from the v3.1 layout.
    ("qwen3.8-flash-next", "UD-IQ1_M"): ModelProfile(32.4, 68.0, 68.0, 16.0),
    ("qwen3.8-flash-next", "UD-Q2_0"): ModelProfile(34.8, 70.5, 70.5, 16.0),
    ("qwen3.8-flash-next", "UD-IQ2_XS"): ModelProfile(39.4, 75.8, 75.8, 16.0),
    ("qwen3.8-flash-next", "UD-Q2_K_XL"): ModelProfile(42.8, 79.6, 79.6, 16.0),
    ("qwen3.8-flash-next", "UD-IQ3_XXS"): ModelProfile(46.8, 83.6, 83.6, 16.0),
    ("qwen3.8-flash-next", "UD-Q3_K_XL"): ModelProfile(52.3, 89.5, 89.5, 16.0),
    ("qwen3.8-flash-next", "UD-IQ4_XS"): ModelProfile(56.2, 93.7, 93.7, 16.0),
    ("qwen3.8-flash-next", "UD-Q4_K_XL"): ModelProfile(72.0, 111.3, 111.3, 16.0),
    ("qwen3.8-flash-next", "UD-Q5_K_XL"): ModelProfile(92.0, 158.3, 158.3, 16.0),
    ("qwen3.8-flash-next", "UD-Q6_K_XL"): ModelProfile(102.0, 169.2, 169.2, 16.0),
    ("qwen3.8-flash-next", "Q8_0"): ModelProfile(120.0, 188.2, 188.2, 16.0),
    # HuggingFace 4-bit and hybrid packs. Expert sizes are derived from the
    # published weight layouts: 48 layers x 512 experts x 3 x 2560 x 640
    # routed weights.
    # NVFP4: Maximilian228/Qwen3.8-Flash-Next-NVFP4-GPTQ-Strata
    #   pack/experts.bin = 63.28 GiB; dense + head = 5.58 GiB.
    ("qwen3.8-flash-next", "NVFP4"): ModelProfile(63.3, 69.0, 69.0, 16.0),
    # NVFP4-QAD: nvidia/Qwen3.8-Flash-Next-FP4-Local and community QAD exports.
    #   Same routed-expert geometry/bit width; checkpoint is ~96 GiB on disk.
    ("qwen3.8-flash-next", "NVFP4-QAD"): ModelProfile(63.3, 96.0, 96.0, 16.0),
    # IQ3KS: freriadoc/Qwen3.8-Flash-Next-Avalon-GGUF. 89 GiB main model,
    #   with routed experts requantized from the ISTA IQ3_S layout.
    ("qwen3.8-flash-next", "IQ3KS"): ModelProfile(50.0, 54.0, 89.7, 16.0),
}

QUANT_BITS = {
    "IQ1_M": 1.75,
    "Q2_0": 2.0,
    "IQ2_XXS": 2.06,
    "IQ2_XS": 2.31,
    "IQ3_XXS": 2.75,
    "UD-IQ3_XXS": 2.9,
    "IQ3_S": 3.5,
    "IQ4_XS": 4.25,
    "TQ1_0": 1.7,
    "TQ2_0": 2.1,
    "UD-IQ4_XS": 4.25,
    "Q4_K_XL": 4.5,
    "UD-Q4_K_XL": 4.5,
    "Q5_K_XL": 5.5,
    "UD-Q5_K_XL": 5.5,
    "Q6_K_XL": 6.5,
    "UD-Q6_K_XL": 6.5,
    "Q8_0": 8.5,
    "UD-Q8_K_XL": 8.5,
    "NVFP4": 4.5,
    "NVFP4-QAD": 4.5,
    "IQ3KS": 3.35,
}

COMMON_RAM_GB = [8, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512]

RESIDENT_PATTERNS = [
    r"all experts (?:are )?(?:resident|in vram|on the gpu)",
    r"100% of the experts resident",
    r"experts? (?:fit|fits) in vram",
    r"fully resident",
    r"no (?:expert )?spill",
    r"all experts resident",
]

LOW_RAM_PATTERNS = [
    r"low[- ]ram",
    r"resident-budget",
    r"pageable",
    r"experts? (?:in|to|on) (?:system )?ram",
    r"ram[- ]tiered",
    r"file tier",
    r"unbuffered (?:file|read)",
]

OVERSIZED_PATTERNS = [
    r"stream(?:ed|ing)? from (?:the )?(?:ssd|disk) for every token",
    r"experts? .{0,40}(?:ssd|disk)",
    r"does not fit",
    r"may run slower",
]


@dataclass(frozen=True)
class HardwareInfo:
    cpu: str | None = None
    ram_gb: int | None = None
    ram_type: str | None = None
    ram_speed_mts: int | None = None


def _installed_ram(value: int | None) -> int | None:
    if value is None:
        return None
    for candidate in COMMON_RAM_GB:
        if 0.84 * candidate <= value <= candidate:
            return candidate
    return value


def extract_hardware(text: str) -> HardwareInfo:
    clean = clean_text(text)
    cpu = None
    cpu_match = re.search(
        r"(?:^|\n)[^\n]{0,30}\bCPU\b[:\s]+([^\n;]{3,140})",
        text,
        re.I,
    )
    if cpu_match:
        cpu = clean_text(cpu_match.group(1))
    if not cpu:
        cpu_match = re.search(r"\b(AMD (?:Ryzen|EPYC|Threadripper)[^\n;,]{3,100})", text, re.I)
        if cpu_match:
            cpu = clean_text(cpu_match.group(1))
    if not cpu:
        cpu_match = re.search(r"\b(Intel[^\n;,]{3,100})", text, re.I)
        if cpu_match:
            cpu = clean_text(cpu_match.group(1))

    ram_gb = None
    for line in text.splitlines():
        match = re.search(r"\b(RAM|system memory|installed memory)\b", line, re.I)
        if not match:
            continue
        tail = line[match.end() :]
        gb_match = re.search(
            r"(?:(\d{1,2})\s*[x×]\s*)?(\d{1,4}(?:[.,]\d+)?)\s*(?:GB|GiB)\b",
            tail,
            re.I,
        )
        if gb_match:
            try:
                multiplier = int(gb_match.group(1) or 1)
                ram_gb = int(
                    round(float(gb_match.group(2).replace(",", ".")) * multiplier)
                )
            except ValueError:
                ram_gb = None
            break
        mib_match = re.search(r"(\d{1,3}(?:,\d{3})*|\d{1,6})\s*MiB\b", tail, re.I)
        if mib_match:
            try:
                ram_gb = int(round(float(mib_match.group(1).replace(",", "")) / 1024))
            except ValueError:
                ram_gb = None
            break
    if ram_gb is None:
        for line in text.splitlines():
            if not re.search(r"\bRAM\b", line, re.I):
                continue
            mib_match = re.search(r"(\d{1,3}(?:,\d{3})*|\d{1,6})\s*MiB\b", line, re.I)
            if mib_match:
                try:
                    ram_gb = int(round(float(mib_match.group(1).replace(",", "")) / 1024))
                except ValueError:
                    ram_gb = None
                break
    if ram_gb is None:
        for line in text.splitlines():
            match = re.search(
                r"(?:(\d{1,2})\s*[x×]\s*)?(\d{1,4}(?:[.,]\d+)?)\s*(?:GB|GiB)\s*RAM\b",
                line,
                re.I,
            )
            if match:
                try:
                    multiplier = int(match.group(1) or 1)
                    ram_gb = int(
                        round(float(match.group(2).replace(",", ".")) * multiplier)
                    )
                except ValueError:
                    ram_gb = None
                break
    if ram_gb is None:
        for line in text.splitlines():
            if re.search(r"\bVRAM\b", line, re.I):
                continue
            match = re.search(
                r"(?:(\d{1,2})\s*[x×]\s*)?(\d{2,4})\s*GB\s*(?:DDR|LPDDR)",
                line,
                re.I,
            )
            if match:
                try:
                    multiplier = int(match.group(1) or 1)
                    ram_gb = int(match.group(2)) * multiplier
                except ValueError:
                    ram_gb = None
                break
    if ram_gb is not None and not 4 <= ram_gb <= 2048:
        ram_gb = None
    ram_gb = _installed_ram(ram_gb)

    ram_type = None
    type_match = re.search(r"\b(LPDDR[45]X?|DDR[345](?:-\d{3,5})?)\b", clean, re.I)
    if type_match:
        ram_type = type_match.group(1).upper()
        if "-" in ram_type:
            ram_type = ram_type.split("-")[0]

    speed = None
    speed_match = re.search(r"\bDDR[345]-(\d{3,5})\b", clean, re.I)
    if not speed_match:
        speed_match = re.search(r"(\d{3,5})\s*(?:MT/s|MHz)", clean, re.I)
    if speed_match:
        try:
            speed = int(speed_match.group(1))
        except ValueError:
            speed = None

    return HardwareInfo(cpu=cpu, ram_gb=ram_gb, ram_type=ram_type, ram_speed_mts=speed)


def model_group(model: str | None) -> str:
    family = model_family(model)
    if family == "swift-qwen3.8":
        return "qwen3.8-flash-next"
    return family


def weights_source(model: str | None, quant: str | None) -> str:
    q = normalize_quant(quant)
    if q.startswith("UD-") or "unsloth" in (model or "").lower():
        return "unsloth"
    if model_family(model).startswith("gyro"):
        return "gyro"
    if model_family(model) in {
        "qwen3.8-flash-next",
        "swift-qwen3.8",
        "coder-qwen3.8",
    }:
        return "ista"
    return "other"


def normalize_quant(value: str | None) -> str:
    if not value:
        return "unknown"
    text = value.upper().strip()
    text = re.sub(r"^UNSLOTH[-_ ]+", "", text)
    text = re.sub(r"^GSQ[- ]RCO\s+", "", text)
    text = re.sub(r"\s*\(\s*GSQ[- ]RCO\s*\)\s*$", "", text)
    text = re.sub(r"^IQ(\d)-", r"IQ\1_", text)
    text = re.sub(r"[-_]V3\.?1$", "", text)
    text = text.replace(" ", "_")
    text = re.sub(r"_+", "_", text)
    return "unknown" if text == "UNKNOWN" else text or "unknown"


def quant_bits(quant: str | None) -> float | None:
    return QUANT_BITS.get(normalize_quant(quant))


def profile_for(model: str | None, quant: str | None) -> ModelProfile | None:
    family = model_family(model)
    q = normalize_quant(quant)
    if family in {"coder-qwen3.8", "gyro-s-qwen3.8", "gyro-m-qwen3.8"}:
        return MODEL_PROFILES.get((family, q))
    if family in {"qwen3.8-flash-next", "swift-qwen3.8"}:
        return MODEL_PROFILES.get(("qwen3.8-flash-next", q))
    return None


def estimate_model_size_gb(text: str, quant: str | None, model: str | None) -> float | None:
    profile = profile_for(model, quant)
    if profile:
        return profile.resident_gb
    # Unknown model: use an explicit GGUF size from a model line.
    lines = [
        line
        for line in text.splitlines()
        if re.search(r"\b(GGUF|model|shard|weights?|pack|bytes|file)\b", line, re.I)
        and not re.search(r"\b(RAM|VRAM|system memory|installed memory)\b", line, re.I)
    ]
    relevant = "\n".join(lines)
    sizes: list[float] = []
    for match in re.finditer(r"\b(\d{1,3}(?:,\d{3}){2,})\s*bytes\b", relevant, re.I):
        try:
            sizes.append(int(match.group(1).replace(",", "")) / (1024**3))
        except ValueError:
            continue
    if sizes:
        total = sum(value for value in sizes if value >= 0.5)
        if total >= 1:
            return round(total, 1)
    for match in re.finditer(r"\b(\d{1,3}(?:\.\d+)?)\s*(?:GiB|GB)\b", relevant, re.I):
        try:
            value = float(match.group(1))
        except ValueError:
            continue
        if 4 <= value <= 500:
            sizes.append(value)
    if sizes:
        return round(max(sizes), 1)
    return None


def ram_bucket(ram_gb: int | None) -> str:
    if not ram_gb:
        return "unknown"
    if ram_gb <= 32:
        return "32GB"
    if ram_gb <= 48:
        return "48GB"
    if ram_gb <= 64:
        return "64GB"
    if ram_gb <= 96:
        return "96GB"
    if ram_gb <= 128:
        return "128GB"
    return ">128GB"


def classify_residency(
    text: str,
    *,
    quant: str | None,
    model: str | None,
    vram_total_gb: int | None,
    ram_gb: int | None,
    category: str,
    model_size_gb: float | None,
) -> tuple[Residency, str]:
    """Classify whether the selected quant fits VRAM, RAM, or neither.

    Resident means VRAM-only, ram_resident means the documented expert footprint
    fits in system RAM with the documented headroom. The n-gram/PLE table may
    still be memory-mapped; that is normal and is not counted as SSD spill.
    """
    low = text.lower()
    profile = profile_for(model, quant)
    if profile:
        resident_gb = profile.resident_gb
        required_ram = profile.experts_gb + profile.headroom_gb
        source = f"{profile.experts_gb:.1f} GB experts + {profile.headroom_gb:.0f} GB headroom"
    elif model_size_gb:
        resident_gb = model_size_gb
        required_ram = model_size_gb + 10.0
        source = f"{model_size_gb:.1f} GB parsed model + 10 GB headroom"
    else:
        return "unknown", "no model-size profile for this model/quant"

    if category == "integrated" and ram_gb:
        # Unified memory: the model can use most of the shared pool.
        if required_ram <= ram_gb * 0.9:
            return "ram_resident", f"unified memory; {source} vs {ram_gb} GB"
        return "oversized", f"unified memory; {source} vs {ram_gb} GB"

    if vram_total_gb and resident_gb <= vram_total_gb * 0.9:
        return "resident", f"{resident_gb:.1f} GB model fits in {vram_total_gb} GB VRAM"

    if ram_gb is None:
        if any(re.search(pattern, low, re.I) for pattern in OVERSIZED_PATTERNS):
            return "oversized", "report mentions disk streaming; system RAM unknown"
        if any(re.search(pattern, low, re.I) for pattern in LOW_RAM_PATTERNS):
            return "low_ram", "report mentions low-RAM/file tier; system RAM unknown"
        return "unknown", "system RAM not available"

    if ram_gb and required_ram <= ram_gb:
        return "ram_resident", f"{source} fits in {ram_gb} GB RAM"

    if vram_total_gb is None:
        return "unknown", "VRAM not available"

    total_memory = (ram_gb or 0) + (vram_total_gb or 0)
    if total_memory and required_ram <= total_memory:
        if any(re.search(pattern, low, re.I) for pattern in OVERSIZED_PATTERNS):
            return "low_ram", f"{source} fits total memory, but report mentions disk streaming"
        return "low_ram", (
            f"{source} exceeds RAM but fits {total_memory} GB RAM+VRAM; "
            "some experts may come from disk"
        )

    if any(re.search(pattern, low, re.I) for pattern in OVERSIZED_PATTERNS):
        return "oversized", f"{source} exceeds {total_memory} GB RAM+VRAM"
    if any(re.search(pattern, low, re.I) for pattern in LOW_RAM_PATTERNS):
        return "low_ram", f"{source}; report mentions low-RAM/file tier"
    return "oversized", (
        f"{source} needs more than {total_memory} GB RAM+VRAM; model must stream from SSD"
    )


def enrich_observation(
    observation: Observation,
    *,
    hardware_text: str = "",
    model_text: str = "",
    full_text: str = "",
    hardware: HardwareInfo | None = None,
    vram_total_gb: int | None = None,
) -> Observation:
    text = "\n".join(part for part in (hardware_text, model_text, full_text[:4000]) if part)
    info = hardware or extract_hardware(hardware_text or text)
    model = observation.model
    quant = normalize_quant(observation.quant)
    quant_repaired = False
    model_repaired = False
    model_quant = normalize_quant(parse_quant(model))
    text_quant = normalize_quant(parse_quant(full_text))
    if model_quant != "unknown" and (
        "UNSLOTH" in (model or "").upper()
        or "UD-" in model_quant
        or (model or "").strip().upper() == model_quant
    ):
        # Unsloth reports often shorten UD-IQ4_XS to IQ4_XS in the quant field.
        if quant != model_quant:
            quant = model_quant
            quant_repaired = True
    elif quant == "unknown":
        # LLM extraction sometimes leaves quant empty or puts it in `model`.
        quant = model_quant if model_quant != "unknown" else text_quant
        quant_repaired = quant != "unknown"
    if quant == "IQ4_XS" and re.search(r"\bUNSLOTH\b", full_text, re.I):
        # IQ4_XS is the Unsloth UD-IQ4_XS pack in these reports.
        quant = "UD-IQ4_XS"
        quant_repaired = True
    if text_quant in {"NVFP4", "NVFP4-QAD"} and quant in {"Q4_0", "Q8_0", "INT8", "K8V4", "FP16"}:
        # KV-cache quants such as q4_0 were mistaken for the model quant.
        quant = text_quant
        quant_repaired = True
    if (
        quant == "IQ1_M"
        and model_family(model) == "qwen3.8-flash-next"
        and re.search(r"\bcoder\b|coder-iq1_m", full_text, re.I)
    ):
        # The only Qwen3.8 IQ1_M pack is the Coder edition.
        model = "coder-qwen3.8"
        model_repaired = True
    model_known = model_family(model) in KNOWN_MODEL_FAMILIES
    if not model_known:
        inferred_model = model_family(text)
        if inferred_model in KNOWN_MODEL_FAMILIES:
            model = inferred_model
    ram_gb = info.ram_gb if info.ram_gb is not None else observation.ram_gb
    model_size = estimate_model_size_gb(
        model_text or full_text[:6000],
        quant,
        model,
    )
    total_vram = vram_total_gb
    if total_vram is None and observation.vram_gb:
        total_vram = observation.vram_gb * max(1, observation.gpu_count)
    residency, evidence = classify_residency(
        text,
        quant=quant,
        model=model,
        vram_total_gb=total_vram,
        ram_gb=ram_gb,
        category=observation.category,
        model_size_gb=model_size,
    )
    update = {
        "cpu": info.cpu or observation.cpu,
        "ram_gb": ram_gb,
        "ram_type": info.ram_type or observation.ram_type,
        "ram_speed_mts": info.ram_speed_mts or observation.ram_speed_mts,
        "model_size_gb": model_size,
        "quant_bits": quant_bits(quant),
        "residency": residency,
        "residency_evidence": evidence,
    }
    # Only repair missing model/quant fields; preserve the report's original
    # wording when it is already usable.
    if (not model_known or model_repaired) and model:
        update["model"] = model
    if quant_repaired:
        update["quant"] = quant
    return observation.model_copy(update=update)
