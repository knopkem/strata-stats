from __future__ import annotations

import re
import statistics
import unicodedata
from dataclasses import dataclass, field

DASHES = "\u2010\u2011\u2012\u2013\u2014\u2212"
DASH_RE = re.compile(f"[{DASHES}]")
NUM_RE = re.compile(r"\d[\d,]*(?:\.\d+)?")
WS_RE = re.compile(r"\s+")


def clean_text(value: str | None) -> str:
    if not value:
        return ""
    value = unicodedata.normalize("NFKC", value)
    value = DASH_RE.sub("-", value)
    value = value.replace("\u00a0", " ")
    return WS_RE.sub(" ", value).strip()


def slug(value: str) -> str:
    value = clean_text(value).lower()
    value = re.sub(r"[^a-z0-9]+", "-", value)
    return value.strip("-")


def parse_number(value: str | None) -> float | None:
    if not value:
        return None
    match = NUM_RE.search(clean_text(value))
    if not match:
        return None
    try:
        return float(match.group(0).replace(",", ""))
    except ValueError:
        return None


def all_numbers(value: str | None) -> list[float]:
    if not value:
        return []
    out: list[float] = []
    for match in NUM_RE.finditer(clean_text(value)):
        try:
            out.append(float(match.group(0).replace(",", "")))
        except ValueError:
            continue
    return out


@dataclass(frozen=True)
class RangeValue:
    median: float
    minimum: float | None = None
    maximum: float | None = None
    n: int | None = None
    raw: str = ""


def parse_range(value: str | None) -> RangeValue | None:
    """Parse a benchmark table cell.

    Handles ``67.4 (59.4-68.7) n=3``, ``179.4 [161.3-184.8]``,
    ``886.8 / 922.6 / 922.8`` and ranges without a median.
    """
    if value is None:
        return None
    text = clean_text(value)
    if not text:
        return None
    lower = text.lower()
    if any(token in lower for token in ("not measured", "n/a", "unknown")):
        return None
    if text in {"-", "--", "—", "–"}:
        return None

    n_match = re.search(r"\bn\s*=\s*(\d+)", text, re.I)
    n = int(n_match.group(1)) if n_match else None
    cleaned = re.sub(r"\bn\s*=\s*\d+", "", text, flags=re.I)

    range_match = re.search(r"\(([^)]*)\)|\[([^\]]*)\]", cleaned)
    numbers = all_numbers(cleaned)
    if not numbers:
        return None

    if range_match:
        inner = range_match.group(1) or range_match.group(2) or ""
        inner_numbers = all_numbers(inner)
        if not inner_numbers:
            return None
        median = numbers[0]
        minimum = min(inner_numbers)
        maximum = max(inner_numbers)
        return RangeValue(median=median, minimum=minimum, maximum=maximum, n=n, raw=text)

    # A run list such as "886.8 / 922.6 / 922.8" has no stated median.
    if "/" in cleaned:
        return RangeValue(median=float(statistics.median(numbers)), n=n or len(numbers), raw=text)

    # A bare range such as "577-597": use the midpoint.
    bare = re.fullmatch(r"\s*(\d[\d,]*(?:\.\d+)?)\s*-\s*(\d[\d,]*(?:\.\d+)?)\s*", cleaned)
    if bare:
        lo = float(bare.group(1).replace(",", ""))
        hi = float(bare.group(2).replace(",", ""))
        return RangeValue(median=(lo + hi) / 2, minimum=lo, maximum=hi, n=n, raw=text)

    return RangeValue(median=numbers[0], n=n, raw=text)


def parse_token_count(value: str | None) -> int | None:
    if not value:
        return None
    text = clean_text(value).lower().replace(",", "")
    match = re.search(r"(\d+(?:\.\d+)?)\s*k\b", text)
    if match:
        return int(float(match.group(1)) * 1024)
    match = re.search(r"\b(\d{3,7})\b", text)
    if match:
        return int(match.group(1))
    return None


def case_for_tokens(tokens: int | None) -> str | None:
    if tokens is None:
        return None
    if tokens <= 512:
        return "short"
    if 3000 <= tokens <= 5000:
        return "4k"
    if 1000 <= tokens <= 3000:
        return "2k"
    if 7000 <= tokens <= 9000:
        return "8k"
    if 13000 <= tokens <= 18000:
        return "16k"
    if 28000 <= tokens <= 37000:
        return "32k"
    if 110000 <= tokens <= 140000:
        return "128k"
    return None


def case_from_label(label: str | None) -> str | None:
    text = clean_text(label).lower()
    if not text:
        return None
    if re.search(r"\bshort\b|\bchat\b", text):
        return "short"
    for size in ("2k", "4k", "8k", "16k", "32k", "128k"):
        if re.search(rf"\b{size}\b", text) or re.search(rf"\b{int(size[:-1]) * 1024}\b", text):
            return size
    return None


@dataclass(frozen=True)
class GpuIdentity:
    key: str
    base_key: str
    display: str
    vendor: str
    vram_gb: int | None
    count: int
    category: str
    raw: str
    aliases: list[str] = field(default_factory=list)
    core_found: bool = True
    vram_explicit: bool = False


NVIDIA_CORE_PATTERNS = [
    r"RTX\s*6000\s*ADA",
    r"RTX\s*PRO\s*\d{4}(?:\s*(?:TI|SUPER)){0,2}(?:\s*D)?",
    r"RTX\s*A\d{4}",
    r"RTX\s*\d{4}\s*ADA(?:\s*GENERATION)?",
    r"RTX\s*\d{4}\s*BLACKWELL",
    r"RTX\s*\d{4}(?:\s*(?:TI|SUPER)){0,2}(?:\s*D)?",
    r"GTX\s*\d{3,4}(?:\s*(?:TI|SUPER)){0,2}",
    r"TITAN\s*(?:RTX|V|XP|BLACKWELL)?",
    r"TESLA\s*[A-Z]?\d{2,3}",
    r"QUADRO\s*(?:RTX\s*)?[A-Z]*\d{3,4}",
    r"JETSON\s+(?:AGX\s+)?[A-Z0-9]+",
    r"\b[AHBLP]\d{2,4}\b",
]
AMD_CORE_PATTERNS = [
    r"RADEON\s*AI\s*PRO\s*R?\d{3,4}",
    r"RX\s*\d{4}\s*(?:XTX|XT|GRE|M)?",
    r"RADEON\s*PRO\s*(?:VII|[A-Z]?\d{3,4})",
    r"RADEON\s*VII\b",
    r"RADEON\s*(?:RX\s*)?\d{4}\s*(?:XTX|XT|GRE|M|S)?",
    r"RADEON\s*(?:VII|R9\s*)?[A-Z]?\d{3,4}[A-Z]?",
    r"INSTINCT\s*MI\d+",
    r"\bMI\d{2,3}\b",
    r"FIREPRO\s*[A-Z]?\d{3,4}",
]
INTEL_CORE_PATTERNS = [r"ARC\s*(?:PRO\s*)?[A-Z]\d{2,4}"]
APPLE_CORE_PATTERNS = [r"\bM[1-4]\s*(?:PRO|MAX|ULTRA)?\b"]

# Marketed card capacities. Reported MiB/GiB can be lower because of reserved
# memory, so the model name and its known variants are more reliable.
DEFAULT_VRAM = {
    "rtx-2080-ti": 11,
    "rtx-a6000": 48,
    "rtx-6000": 24,
    "rtx-6000-ada": 48,
    "rtx-6000d": 84,
    "rtx-8000": 48,
    "rtx-pro-6000": 96,
    "rtx-4000": 8,
    "rtx-4000-ada": 20,
    "rtx-4500-ada": 24,
    "rtx-5000": 16,
    "rtx-5000-ada": 32,
    "rtx-2000-ada": 16,
    "a10": 24,
    "a2": 15,
    "p6000": 24,
    "rtx-3060": 12,
    "rtx-3070": 8,
    "rtx-3080": 10,
    "rtx-3090": 24,
    "rtx-3090-ti": 24,
    "rtx-4060": 8,
    "rtx-4060-ti": 16,
    "rtx-4070": 12,
    "rtx-4070-ti": 12,
    "rtx-4070-ti-super": 16,
    "rtx-4080": 16,
    "rtx-4080-super": 16,
    "rtx-4090": 24,
    "rtx-4090-d": 24,
    "rtx-5060-ti": 16,
    "rtx-5070": 12,
    "rtx-5070-ti": 16,
    "rtx-5080": 16,
    "rtx-5090": 32,
    "rtx-pro-4500": 32,
    "tesla-p40": 24,
    "tesla-p100": 16,
    "tesla-v100": 32,
    "titan-rtx": 24,
    "instinct-mi50": 16,
    "radeon-vii": 16,
    "radeon-ai-pro-r9700": 32,
    "radeon-pro-vii": 16,
    "rx-6700-xt": 12,
    "rx-6800": 16,
    "rx-6800-xt": 16,
    "rx-6800m": 12,
    "rx-7600-xt": 16,
    "rx-7700-xt": 12,
    "rx-7800-xt": 16,
    "rx-7900-gre": 16,
    "rx-7900-xt": 20,
    "rx-7900-xtx": 24,
    "rx-9060-xt": 16,
    "rx-9070": 16,
    "rx-9070-xt": 16,
    "arc-pro-b50": 16,
    "arc-pro-b60": 24,
    "arc-pro-b65": 32,
    "arc-pro-b70": 32,
    "cmp-170hx": 8,
    "cmp-50hx": 10,
}
VRAM_VARIANTS = {
    "rtx-3060": {8, 12},
    "rtx-3070": {8, 16},
    "rtx-3080": {10, 12, 20},
    "rtx-4060": {8},
    "rtx-4060-ti": {8, 16},
    "rtx-5060-ti": {8, 16},
    "rtx-2080-ti": {11, 22},
    "rtx-4090": {24, 48},
    "rtx-4000": {8, 20},
    "rtx-5000": {16, 32},
    "rtx-6000": {24, 48},
    "tesla-v100": {16, 32},
    "instinct-mi50": {16, 32},
    "cmp-170hx": {8, 64},
    "cmp-50hx": {10, 20},
}
COMMON_VRAM = [4, 6, 8, 10, 11, 12, 16, 20, 22, 24, 32, 40, 48, 64, 80, 96]
BOARD_PARTNER_TOKENS = {
    "amd",
    "nvidia",
    "asus",
    "msi",
    "gigabyte",
    "evga",
    "zotac",
    "sapphire",
    "xfx",
    "asrock",
    "powercolor",
    "pny",
    "palit",
    "gainward",
    "inno3d",
    "colorful",
    "dell",
    "hp",
    "lenovo",
    "turbo",
    "tuf",
    "strix",
    "prime",
    "ventus",
    "suprim",
    "gaming",
    "oc",
}
LAPTOP_VRAM = {
    "rtx-4090": 16,
    "rtx-5090": 24,
    "rtx-5080": 16,
    "rtx-5070-ti": 12,
    "rtx-5070": 8,
    "rtx-5060-ti": 8,
    "rtx-5060": 8,
    "rtx-4080": 12,
    "rtx-4070": 8,
    "rtx-4060": 8,
    "rtx-3080": 16,
    "rtx-3070": 8,
    "rtx-3060": 6,
    "rx-7900m": 16,
    "rx-7600m": 8,
    "rx-6600m": 8,
}


def _find_core(text: str) -> str | None:
    upper = text.upper()
    for patterns in (
        INTEL_CORE_PATTERNS,
        AMD_CORE_PATTERNS,
        NVIDIA_CORE_PATTERNS,
        APPLE_CORE_PATTERNS,
    ):
        for pattern in patterns:
            match = re.search(pattern, upper)
            if match:
                return match.group(0)
    return None


def _vendor_for(text: str, core: str) -> str:
    upper = f"{text} {core}".upper()
    if re.search(r"\b(RTX|GTX|TESLA|TITAN|QUADRO|NVIDIA|JETSON|A100|H100|P40|V100)\b", upper):
        return "NVIDIA"
    if re.search(r"\b(RX|RADEON|INSTINCT|MI50|MI100|MI210|MI300|FIREPRO|AMD)\b", upper):
        return "AMD"
    if re.search(r"\b(ARC|INTEL)\b", upper):
        return "Intel"
    if re.search(r"\b(APPLE|M[1-4])\b", upper):
        return "Apple"
    return "Other"


def _title_core(core: str) -> str:
    core = core.upper()
    core = re.sub(r"\bRTX\s*PRO\b", "RTX PRO", core)
    core = re.sub(r"\s+", " ", core).strip()
    # Keep common suffixes readable.
    core = re.sub(r"\bRX\s*(\d{4})\s*(XTX|XT|GRE)\b", r"RX \1 \2", core)
    core = re.sub(r"\bRTX\s*(\d{4})\s*(TI|SUPER)\b", r"RTX \1 \2", core)
    core = re.sub(r"\bRTX\s*(\d{4})\s*D\b", r"RTX \1D", core)
    core = re.sub(r"\bRTX\s*A(\d{4})\b", r"RTX A\1", core)
    core = re.sub(r"\bADA\b", "Ada", core)
    core = re.sub(r"\bTI\b", "Ti", core)
    core = re.sub(r"\bSUPER\b", "Super", core)
    core = re.sub(r"\bJETSON\s+AGX\s+THOR\b", "Jetson AGX Thor", core)
    core = core.replace("TITAN", "TITAN")
    return core


def _nearest_common(value: float) -> int | None:
    if not value:
        return None
    return min(COMMON_VRAM, key=lambda candidate: abs(candidate - value))


def _vram(text: str, base_key: str) -> int | None:
    explicit: list[int] = []
    for match in re.finditer(
        r"(?<![A-Za-z0-9])(\d{1,3}(?:[.,]\d+)?)\s*(?:GB|G)(?![A-Za-z])(?!\s*/\s*s|\s*ps)",
        text,
        re.I,
    ):
        try:
            explicit.append(int(float(match.group(1).replace(",", "."))))
        except ValueError:
            continue
    variants = VRAM_VARIANTS.get(base_key)
    default = DEFAULT_VRAM.get(base_key)
    modified = bool(re.search(r"\b(?:modified|modded|mod)\b", text, re.I))
    if modified and explicit:
        return explicit[0]
    if variants:
        for value in explicit:
            if value in variants:
                return value
        return default
    if default:
        return default
    if explicit:
        return explicit[0]
    mib = re.search(r"(?<![A-Za-z0-9])(\d{1,3}(?:,\d{3})*|\d+)\s*MIB\b", text, re.I)
    if mib:
        return _nearest_common(int(mib.group(1).replace(",", "")) / 1024)
    gib = re.search(r"(?<![A-Za-z0-9])(\d{1,3}(?:\.\d+)?)\s*GIB\b", text, re.I)
    if gib:
        value = float(gib.group(1))
        return int(round(value)) if value >= 8 else _nearest_common(value)
    return None


def _explicit_vram(text: str) -> bool:
    return bool(
        re.search(
            r"(?<![A-Za-z0-9])\d{1,3}(?:[.,]\d+)?\s*(?:GB|G)(?![A-Za-z])",
            text,
            re.I,
        )
        or re.search(r"(?<![A-Za-z0-9])\d{1,3}(?:[.,]\d+)?\s*GIB\b", text, re.I)
    )


GPU_COUNT_MARKER = (
    r"(?:AMD|NVIDIA|INTEL|GEFORCE|RADEON|RTX|GTX|RX\d*|ARC|TESLA|QUADRO|INSTINCT|"
    r"MI\d{2,3}|[ABPV]\d{2,4}|GPU|CARDS?)"
)
NUMBER_WORDS = {
    "dual": 2,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
}


def _count(text: str) -> int:
    """Count GPUs without mistaking PCIe lanes, speedups, or CPUs for cards.

    Examples that must stay at one: "PCIe Gen4 x16", "dual Xeon",
    "2x decode", "Arc Pro B70 (x16) + B60 (x8)".
    """
    match = re.search(
        rf"(?<!\d)(\d{{1,2}})\s*[x×]\s*-?\s*(?={GPU_COUNT_MARKER}\b)",
        text,
        re.I,
    )
    if match:
        return max(1, int(match.group(1)))
    words = "|".join(NUMBER_WORDS)
    match = re.search(
        rf"\b({words})\b[- ]?(?:\d{{3,4}}\b|{GPU_COUNT_MARKER}\b)",
        text,
        re.I,
    )
    if match:
        return NUMBER_WORDS[match.group(1).lower()]
    return 1


def _canonical_core_key(base: str) -> str:
    for prefix in ("amd-", "nvidia-", "radeon-"):
        if base.startswith(prefix):
            base = base[len(prefix) :]
    return base


def distinct_gpu_cores(text: str) -> list[str]:
    upper = text.upper()
    matches: list[tuple[int, int, str, str]] = []
    for patterns in (
        INTEL_CORE_PATTERNS,
        AMD_CORE_PATTERNS,
        NVIDIA_CORE_PATTERNS,
        APPLE_CORE_PATTERNS,
    ):
        for pattern in patterns:
            for match in re.finditer(pattern, upper):
                core = _title_core(match.group(0))
                base = slug(core)
                if base:
                    matches.append((match.start(), match.end(), base, core))

    # Drop overlapping matches that describe the same card, keeping the more
    # specific spelling (RX 6600M over Radeon RX 6600, RTX 4070 Ti over RTX 4070).
    kept: list[tuple[int, int, str, str]] = []
    for index, current in enumerate(matches):
        start, end, base, _ = current
        drop = False
        for other_index, other in enumerate(matches):
            if index == other_index:
                continue
            other_start, other_end, other_base, _ = other
            if end <= other_start or other_end <= start:
                continue
            current_key = _canonical_core_key(base)
            other_key = _canonical_core_key(other_base)
            if current_key == other_key:
                if (other_end - other_start) > (end - start):
                    drop = True
                    break
            elif current_key.startswith(other_key + "-") or current_key.startswith(other_key):
                # The current match is the more specific variant; drop the other.
                continue
            elif other_key.startswith(current_key + "-") or other_key.startswith(current_key):
                drop = True
                break
            elif current_key.endswith("-" + other_key):
                # Keep the longer spelling (Tesla P100 over P100).
                continue
            elif other_key.endswith("-" + current_key):
                drop = True
                break
        if not drop:
            kept.append(current)

    filtered: list[str] = []
    seen: set[str] = set()
    for _, _, base, _ in sorted(kept, key=lambda item: item[0]):
        key = _canonical_core_key(base)
        if key in seen:
            continue
        seen.add(key)
        filtered.append(base)
    return filtered


def _strip_board_partners(text: str) -> str:
    words = text.split()
    while words and words[0].lower() in BOARD_PARTNER_TOKENS:
        words.pop(0)
    return " ".join(words)


def _refine_model_variant(base_key: str, core: str, vram: int | None) -> tuple[str, str]:
    """Disambiguate professional cards whose Ada and Turing variants share a name."""
    if vram is None:
        return base_key, core
    ada = {
        ("rtx-2000", 16): "RTX 2000 Ada",
        ("rtx-4000", 20): "RTX 4000 Ada",
        ("rtx-4500", 24): "RTX 4500 Ada",
        ("rtx-5000", 32): "RTX 5000 Ada",
        ("rtx-6000", 48): "RTX 6000 Ada",
    }.get((base_key, vram))
    if ada and "ADA" not in core.upper():
        return slug(ada), ada
    return base_key, core


def normalize_gpu(raw: str) -> GpuIdentity:
    raw = clean_text(raw)
    text = re.sub(r"\[[^\]]*\]\([^)]*\)", " ", raw)
    text = re.sub(r"\([^)]*\)", " ", text)
    core = _find_core(text) or _find_core(raw)
    core_found = bool(core)
    if not core:
        # Fall back to a readable line, stripping labels and units.
        fallback = re.sub(
            r"\b(?:GPU(?:s)?|Graphics Card|Video Card|VRAM|GDDR\dX?|HBM\d?|memory)\b",
            " ",
            text,
            flags=re.I,
        )
        fallback = re.sub(r"\b\d{1,3}\s*(?:GB|GIB|G)\b", " ", fallback, flags=re.I)
        fallback = re.sub(r"^\s*\d{1,2}\s*[x×]\s*", " ", fallback, flags=re.I)
        fallback = _strip_board_partners(WS_RE.sub(" ", fallback).strip(" ,;:|-"))
        core = fallback
    core = _title_core(core)
    vendor = _vendor_for(text, core)
    if vendor == "NVIDIA" and re.fullmatch(r"A\d{4}", core):
        core = f"RTX {core}"
    if vendor == "NVIDIA" and re.fullmatch(r"P\d{4}", core):
        core = f"Quadro {core}"
    if vendor == "NVIDIA" and core == "RTX 6800 XTX":
        core = "RX 6800 XT"
    core = re.sub(r"\bRX 6800 XTX\b", "RX 6800 XT", core)
    core = re.sub(r"\bMAX\b", "Max", core)
    core = re.sub(r"\bPRO\b", "Pro", core) if core.startswith("M") else core
    core = re.sub(r"\bULTRA\b", "Ultra", core)
    base_key = slug(core)
    if base_key == "radeon-8060":
        base_key = "radeon-8060s"
        core = "Radeon 8060S"
    if base_key == "mi50":
        base_key = "instinct-mi50"
        core = "Instinct MI50"
    if base_key in {"r9700", "radeon-r9700"}:
        base_key = "radeon-ai-pro-r9700"
        core = "Radeon AI PRO R9700"
    if base_key == "thor":
        base_key = "jetson-agx-thor"
        core = "Jetson AGX Thor"
    vram = _vram(raw, base_key) or _vram(text, base_key)
    base_key, core = _refine_model_variant(base_key, core, vram)
    count = _count(raw)
    vram_explicit = _explicit_vram(raw) or _explicit_vram(text)
    upper = raw.upper()
    integrated = (
        bool(
            re.search(
                r"\b(8060S|8060|890M|880M|860M|840M|780M|760M|740M|RADEON\s*8060S|RADEON\s*8060|"
                r"RADEON\s*880M|RADEON\s*860M|RADEON\s*840M|RADEON\s*780M|RADEON\s*760M|"
                r"RADEON\s*740M|STRIX\s*HALO|RYZEN\s*AI\s*MAX|JETSON|ARC\s*140V|ARC\s*130V|APPLE\s*M[1-4]|"
                r"\bM[1-4]\s*(?:PRO|MAX|ULTRA)\b)\b",
                upper,
            )
        )
        or base_key == "jetson-agx-thor"
    )
    mobile = bool(
        re.search(r"\b(LAPTOP|NOTEBOOK|MOBILE|MAX-Q)\b", upper)
        or re.search(r"\bRX\s*\d{4}M\b", upper)
    )
    if mobile and base_key in LAPTOP_VRAM:
        vram = LAPTOP_VRAM[base_key]
    category = "integrated" if integrated else "mobile" if mobile else "discrete"
    if category == "discrete" and re.search(r"\b(TESLA|INSTINCT|QUADRO|MI\d{2,3})\b", upper):
        category = "datacenter"
    if integrated:
        vram = None

    if vendor == "Intel":
        core = core.replace("ARC", "Arc").replace("PRO", "Pro")
    elif vendor == "AMD":
        if core.startswith("RADEON"):
            core = "Radeon" + core[6:]
        elif core.startswith("INSTINCT"):
            core = "Instinct" + core[8:]
        elif core.startswith("FIREPRO"):
            core = "FirePro" + core[7:]
    elif vendor == "NVIDIA":
        if core.startswith("TESLA"):
            core = "Tesla" + core[5:]
        elif core.startswith("QUADRO"):
            core = "Quadro" + core[6:]
        elif core == "TITAN":
            core = "TITAN"

    key = base_key
    if vram and not integrated:
        key = f"{base_key}-{vram}g"
    if mobile:
        key = f"{base_key}-laptop"
    display = core
    if vram and not integrated:
        display = f"{core} {vram}GB"

    aliases = [raw, core, display]
    return GpuIdentity(
        key=key,
        base_key=base_key,
        display=display,
        vendor=vendor,
        vram_gb=vram,
        count=count,
        category=category,
        raw=raw,
        aliases=[a for a in aliases if a],
        core_found=core_found,
        vram_explicit=vram_explicit,
    )


def canonical_base_key(base_key: str | None) -> str:
    """Remove board-partner prefixes that do not change the GPU model."""
    if not base_key:
        return ""
    parts = [part for part in base_key.split("-") if part]
    while parts and parts[0] in BOARD_PARTNER_TOKENS:
        parts.pop(0)
    return "-".join(parts)


def per_card_vram(
    identity: GpuIdentity,
    reported: int | None,
    count: int = 1,
    text: str = "",
) -> int | None:
    """Return VRAM for one card, not the sum across a multi-GPU system."""
    if identity.category == "integrated":
        return None
    count = max(1, count or 1)
    known = identity.vram_gb
    if known is None:
        if reported and count > 1 and reported % count == 0:
            candidate = reported // count
            if candidate in COMMON_VRAM:
                return candidate
        return reported
    if reported is None:
        return known
    if reported == known:
        return known
    if identity.category == "mobile":
        # Laptop capacities come from the model table, not from a desktop total.
        return known
    if count > 1 and abs(reported - known * count) <= max(2, round(known * count * 0.12)):
        return known
    if (
        count == 1
        and reported in VRAM_VARIANTS.get(identity.base_key, set())
        and re.search(rf"\b{reported}\s*GB\b", text, re.I)
    ):
        # The issue title states a single-card variant that the extractor
        # shortened, e.g. "RTX 4090 48 GB" extracted as "RTX 4090 24GB".
        return reported
    if identity.vram_explicit:
        # The card name already states its capacity (11GB 2080 Ti, 24GB 4090).
        return known
    if re.search(r"\b(?:modified|modded|mod)\b", text, re.I):
        return reported
    return known


def parse_engine_version(text: str | None) -> str | None:
    if not text:
        return None
    clean = clean_text(text)
    patterns = [
        r"(?:engine|strata)[^\n]{0,40}?\bv?(0\.\d+\.\d+(?:\.\d+)?)\b",
        r"\bv(0\.\d+\.\d+(?:\.\d+)?)\b",
        r"\b(0\.\d+\.\d+(?:\.\d+)?)\b",
    ]
    for pattern in patterns:
        match = re.search(pattern, clean, re.I)
        if match:
            return match.group(1)
    return None


QUANT_RE = re.compile(
    r"\b(UD-IQ\d_[A-Z0-9_]+|UD-Q\d_[A-Z0-9_]+|TQ\d_[A-Z0-9_]+|IQ\d_[A-Z0-9_]+|Q\d_[A-Z0-9_]+|Q\d_0|Q\d_K(?:_[A-Z0-9]+)?)\b",
    re.I,
)


def parse_quant(text: str | None) -> str | None:
    if not text:
        return None
    clean = clean_text(text)
    if re.search(r"\bNVFP4[-\s]?QAD\b", clean, re.I):
        return "NVFP4-QAD"
    if re.search(r"\bNVFP4\b", clean, re.I):
        return "NVFP4"
    match = QUANT_RE.search(clean)
    return match.group(1).upper() if match else None


def parse_context(text: str | None) -> int | None:
    if not text:
        return None
    clean = clean_text(text).replace(",", "")
    patterns = [
        r"(?:context|ctx|max-context|max context)[^\d]{0,20}(\d{3,7})",
        r"(\d{3,7})[- ]token context",
        r"(\d{3,7})\s*(?:tokens?|ctx)\b",
    ]
    for pattern in patterns:
        match = re.search(pattern, clean, re.I)
        if match:
            value = int(match.group(1))
            if 1024 <= value <= 4_000_000:
                return value
    return None


DATE_RE = re.compile(r"\b(20\d{2})-(\d{2})-(\d{2})\b")


def model_family(model: str | None) -> str:
    if not model:
        return "unknown"
    low = model.lower()
    if "swift" in low:
        return "swift-qwen3.8"
    if re.search(r"gyro[- ]?m\b", low):
        return "gyro-m-qwen3.8"
    if re.search(r"gyro[- ]?s\b", low):
        return "gyro-s-qwen3.8"
    if "gyro" in low:
        return "gyro-qwen3.8"
    if "coder" in low:
        return "coder-qwen3.8"
    if "deepseek" in low:
        return "deepseek"
    if "ornith" in low:
        return "ornith"
    if "inkling" in low:
        return "inkling"
    if "hy4" in low:
        return "hy4"
    if (
        "qwen3.8" in low
        or "qwen3-8" in low
        or "flash-next" in low
        or "flash next" in low
        or "unsloth" in low
        or "gsq-rco" in low
        or "nvfp4-qad" in low
        or "sc117" in low
        or low.strip() in {"xxs", "iq3_s", "iq3_xxs", "iq2_xs"}
        or re.fullmatch(r"(?:ud[-_ ]?)?(?:iq|q)\d.*", low)
    ):
        return "qwen3.8-flash-next"
    return low.split("/")[0][:40] or "unknown"


def parse_date(text: str | None) -> str | None:
    if not text:
        return None
    match = DATE_RE.search(text)
    return f"{match.group(1)}-{match.group(2)}-{match.group(3)}" if match else None
