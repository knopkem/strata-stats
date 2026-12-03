from __future__ import annotations

import json
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import replace
from pathlib import Path
from typing import Any

import httpx

from ..config import CACHE_DIR, DATA_DIR, Settings, env
from ..memory import enrich_observation, extract_hardware
from ..models import Measurement, Observation
from ..normalize import (
    GpuIdentity,
    case_for_tokens,
    case_from_label,
    clean_text,
    distinct_gpu_cores,
    normalize_gpu,
    parse_context,
    parse_date,
    parse_engine_version,
    parse_number,
    parse_quant,
    parse_range,
    parse_token_count,
)

USER_AGENT = "strata-stats/0.1 (+https://github.com/)"
BASE_RAW = "https://raw.githubusercontent.com"
BASE_API = "https://api.github.com"


def _client() -> httpx.Client:
    headers = {"User-Agent": USER_AGENT}
    token = env("GITHUB_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"
        headers["Accept"] = "application/vnd.github+json"
    return httpx.Client(headers=headers, timeout=30, follow_redirects=True)


def _cache_path(*parts: str) -> Path:
    path = CACHE_DIR.joinpath(*parts)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def _get_text(client: httpx.Client, url: str, cache: Path, force: bool = False) -> str | None:
    if cache.exists() and not force:
        return cache.read_text(encoding="utf-8")
    try:
        response = client.get(url)
        response.raise_for_status()
        cache.write_text(response.text, encoding="utf-8")
        return response.text
    except httpx.HTTPError as exc:
        print(f"  skip {url}: {exc}")
        return None


def list_report_folders(settings: Settings, force: bool = False) -> list[dict[str, str]]:
    cache = _cache_path("docs", "index.json")
    if cache.exists() and not force:
        return json.loads(cache.read_text(encoding="utf-8"))
    folders: list[dict[str, str]] = []
    with _client() as client:
        for base_path in settings.benchmark_paths:
            url = f"{BASE_API}/repos/{settings.repo}/contents/{base_path}?ref={settings.branch}"
            try:
                response = client.get(url)
                response.raise_for_status()
                entries = response.json()
            except httpx.HTTPError as exc:
                print(f"cannot list {base_path}: {exc}")
                continue
            for entry in entries:
                if entry.get("type") != "dir":
                    continue
                folders.append(
                    {
                        "name": entry["name"],
                        "path": entry["path"],
                        "url": entry.get("html_url") or "",
                    }
                )
    cache.write_text(json.dumps(folders, indent=1), encoding="utf-8")
    return folders


def _sections(text: str) -> dict[str, str]:
    out: dict[str, str] = {}
    matches = list(re.finditer(r"^##+\s+(.+?)\s*$", text, re.M))
    for index, match in enumerate(matches):
        start = match.end()
        end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
        out[match.group(1).strip().lower()] = text[start:end]
    return out


def _find_section(sections: dict[str, str], *needles: str) -> str:
    for key, value in sections.items():
        if any(needle in key for needle in needles):
            return value
    return ""


def _table_cells(line: str) -> list[str]:
    line = line.strip()
    if line.startswith("|"):
        line = line[1:]
    if line.endswith("|"):
        line = line[:-1]
    return [clean_text(cell.replace("**", "").replace("`", "")) for cell in line.split("|")]


def markdown_tables(text: str) -> list[dict[str, Any]]:
    tables: list[dict[str, Any]] = []
    lines = text.splitlines()
    index = 0
    while index < len(lines):
        if not lines[index].lstrip().startswith("|"):
            index += 1
            continue
        block: list[str] = []
        while index < len(lines) and lines[index].lstrip().startswith("|"):
            block.append(lines[index])
            index += 1
        if len(block) < 3:
            continue
        headers = _table_cells(block[0])
        if all(re.fullmatch(r":?-{2,}:?", cell.replace(" ", "")) for cell in headers if cell):
            continue
        rows = [_table_cells(line) for line in block[2:]]
        tables.append({"headers": headers, "rows": rows})
    return tables


def _column(headers: list[str], *needles: str, exclude: tuple[str, ...] = ()) -> int | None:
    for i, header in enumerate(headers):
        low = header.lower()
        if any(needle in low for needle in needles) and not any(bad in low for bad in exclude):
            return i
    return None


def _median_column(headers: list[str], col: int | None) -> int | None:
    if col is None:
        return None
    if "median" in headers[col].strip().lower():
        return col
    if col + 1 < len(headers) and headers[col + 1].strip().lower().startswith("median"):
        return col + 1
    return col


def _measurement(value: str | None, case: str) -> Measurement | None:
    parsed = parse_range(value)
    if parsed is None or parsed.median <= 0:
        return None
    return Measurement(
        value=parsed.median,
        minimum=parsed.minimum,
        maximum=parsed.maximum,
        n=parsed.n,
        case=case,
    )


def _add_measurement(
    measurements: dict[str, Measurement],
    key: str,
    value: str | None,
    case: str,
    n: int | None = None,
) -> None:
    parsed = _measurement(value, case)
    if parsed is None:
        return
    if parsed.n is None and n is not None:
        parsed = parsed.model_copy(update={"n": n})
    existing = measurements.get(key)
    if existing is None or (parsed.n or 0) > (existing.n or 0):
        measurements[key] = parsed


def _gpu_candidates(text: str, title: str) -> list[str]:
    candidates: list[str] = []
    for line in text.splitlines():
        low = line.lower()
        if any(
            token in low
            for token in (
                "gpu",
                "graphics card",
                "radeon",
                "geforce",
                "arc",
                "intel",
                "tesla",
                "titan",
                "instinct",
                "quadro",
                "mi50",
                "mi100",
            )
        ):
            candidates.append(line.lstrip("-* ").strip())
    candidates.append(title)
    candidates.append(text[:1500])
    return candidates


def _extract_gpu(text: str, title: str) -> GpuIdentity | None:
    title_cores = distinct_gpu_cores(title)
    if len(title_cores) > 1:
        return None
    title_identity = normalize_gpu(title) if title_cores else None
    for candidate in _gpu_candidates(text, title):
        if not candidate:
            continue
        if re.search(r"\b(JETSON|AARCH64|ARCH64|AGX\s*THOR)\b", candidate, re.I):
            continue
        if len(distinct_gpu_cores(candidate)) > 1:
            continue
        identity = normalize_gpu(candidate)
        if not identity.core_found or identity.vendor == "Other":
            continue
        if identity.base_key in {"arch64", "aarch64", "jetson"}:
            continue
        if title_identity and title_identity.category in {"mobile", "integrated"}:
            identity = replace(
                identity,
                key=title_identity.key,
                base_key=title_identity.base_key,
                display=title_identity.display,
                category=title_identity.category,
                vram_gb=title_identity.vram_gb,
            )
        if title_identity and title_identity.count > identity.count:
            identity = replace(identity, count=title_identity.count)
        return identity
    return None


MODEL_LINE_RE = re.compile(r"model(?:\s+family|\s+and\s+quantization)?\s*:\s*(.+)", re.I)
MODEL_NAME_RE = re.compile(r'"model_name"\s*:\s*"([^"]+)"')
QUANT_LINE_RE = re.compile(r"quant(?:ization)?\s*:\s*(.+)", re.I)


def _extract_quant(text: str, section: str = "") -> str | None:
    for source in (section, text):
        if not source:
            continue
        for line in source.splitlines():
            clean = line.replace("**", "").replace("`", "").strip(" -*")
            match = QUANT_LINE_RE.search(clean)
            if not match:
                continue
            quant = parse_quant(match.group(1))
            if quant:
                return quant
    return parse_quant(text)


def _explicit_model_lines(text: str) -> list[str]:
    lines: list[str] = []
    for line in text.splitlines():
        clean = line.replace("**", "").replace("`", "").strip(" -*")
        match = MODEL_LINE_RE.match(clean)
        if match:
            lines.append(match.group(1))
    return lines


NEGATIVE_MENTION_RE = re.compile(
    r"\b(?:not|never|unlike|other than|instead of)\s+(?:the\s+)?"
    r"(?:coder|swift|gyro(?:-?s)?)\b[^.\n]*",
    re.I,
)
UNTESTED_CLAUSE_RE = re.compile(
    r"[^.\n]*\b(?:not tested|not measured|untested)\b[^.\n]*",
    re.I,
)


def _model_family_from_text(text: str) -> str | None:
    text = NEGATIVE_MENTION_RE.sub(" ", text)
    text = UNTESTED_CLAUSE_RE.sub(" ", text)
    low = text.lower()
    qwen = "qwen" in low or "flash-next" in low
    if qwen and re.search(r"\bgyro[- ]?m\b", low):
        return "gyro-m-qwen3.8"
    if qwen and re.search(r"\bgyro[- ]?s\b", low):
        return "gyro-s-qwen3.8"
    if qwen and re.search(r"\bgyro\b", low):
        return "gyro-qwen3.8"
    if qwen and re.search(r"\bswift\b", low):
        return "swift-qwen3.8"
    if qwen and re.search(r"\bcoder\b", low):
        return "coder-qwen3.8"
    if "deepseek" in low:
        return "deepseek"
    if "qwen3.8-flash-next" in low or "flash-next" in low or ("qwen3.8" in low and "flash" in low):
        return "qwen3.8-flash-next"
    if "ornith" in low:
        return "ornith"
    if "inkling" in low:
        return "inkling"
    if "hy4" in low:
        return "hy4"
    return None


def _extract_model(text: str, section: str = "") -> str | None:
    """Prefer explicit model lines so comparison mentions do not win.

    A report can say "the Coder and Swift variants were not tested" or mention
    a vision "encoder"; neither makes the measured model Coder or Swift. Coder
    has a single IQ1_M quantization, so any other quant is ordinary Flash.
    """
    explicit: list[str] = []
    heading = next(
        (line.lstrip("# ").strip() for line in text.splitlines() if line.startswith("#")),
        "",
    )
    if heading:
        explicit.append(heading)
    explicit.extend(_explicit_model_lines(section or text))
    for match in MODEL_NAME_RE.finditer(text):
        explicit.append(match.group(1))
    family = None
    if explicit:
        family = _model_family_from_text(" ".join(explicit))
    if family is None:
        for candidate in (section, text):
            if not candidate:
                continue
            family = _model_family_from_text(candidate)
            if family:
                break
    if family == "coder-qwen3.8":
        quant = parse_quant(text)
        if quant and quant != "IQ1_M" and "flash-next" in text.lower():
            return "qwen3.8-flash-next"
    return family


def _protocol_status(text: str) -> str | None:
    match = re.search(r"\*\*Status:\s*(complete|partial|nonconforming)\.?\*\*", text, re.I)
    return match.group(1).lower() if match else None


def parse_standard_results(
    results: dict[str, Any], folder: str, source_url: str, readme: str
) -> Observation | None:
    hardware = results.get("hardware") or {}
    gpus = hardware.get("gpus") or []
    if not gpus:
        return None
    names = [clean_text(gpu.get("name") or "") for gpu in gpus if gpu.get("name")]
    if not names:
        return None
    identity = normalize_gpu(names[0])
    if (
        not identity.core_found
        or identity.vendor == "Other"
        or identity.base_key in {"amd-radeon", "nvidia"}
    ):
        fallback = _extract_gpu(readme[:3000], folder.replace("-", " "))
        if fallback is not None:
            identity = fallback
    distinct = {normalize_gpu(name).base_key for name in names}
    mixed = len(distinct) > 1
    vram = None
    if gpus[0].get("memory_bytes"):
        vram = round(int(gpus[0]["memory_bytes"]) / (1024**3))
    if vram is None:
        vram = identity.vram_gb
    if vram:
        identity = GpuIdentity(
            key=f"{identity.base_key}-{vram}g"
            if identity.category != "integrated"
            else identity.base_key,
            base_key=identity.base_key,
            display=f"{identity.display.split(' ' + str(identity.vram_gb) + 'GB')[0]} {vram}GB"
            if identity.vram_gb
            else f"{identity.display} {vram}GB",
            vendor=identity.vendor,
            vram_gb=vram,
            count=len(gpus),
            category=identity.category,
            raw=names[0],
            aliases=names,
        )

    measurements: dict[str, Measurement] = {}
    for summary in results.get("summaries") or []:
        if summary.get("phase") != "performance":
            continue
        case_id = str(summary.get("case_id") or "")
        case = case_from_label(case_id)
        if not case:
            continue
        metric = summary.get("metric")
        median = summary.get("median")
        if median is None:
            continue
        key = None
        if metric == "decode_tps":
            key = f"decode_{case}"
        elif metric == "prompt_tps":
            key = f"prefill_{case}"
        elif metric == "ttft_s":
            key = f"ttft_{case}"
        if not key:
            continue
        measurements[key] = Measurement(
            value=float(median),
            minimum=summary.get("min"),
            maximum=summary.get("max"),
            n=summary.get("n"),
            case=case,
            unit="tokens/s" if metric != "ttft_s" else "s",
        )

    if not any(key.startswith(("decode_", "prefill_")) for key in measurements):
        return None

    model = results.get("model") or {}
    configuration = results.get("configuration") or {}
    software = results.get("software") or {}
    run = results.get("run") or {}
    started = run.get("started_at") or ""
    observation = Observation(
        id=f"docs-{folder}",
        source="docs",
        source_url=source_url,
        title=_title(readme, folder),
        reported_at=started[:10] or parse_date(folder),
        tier="standard",
        protocol_status=run.get("status"),
        gpu_key=None if mixed else identity.key,
        gpu_base_key=None if mixed else identity.base_key,
        gpu_name=identity.display if not mixed else " + ".join(names),
        gpu_count=len(gpus),
        gpu_names=[identity.display] if not mixed else names,
        vram_gb=vram,
        vendor=identity.vendor,
        category=identity.category,
        engine_version=software.get("engine_version"),
        model=model.get("id"),
        quant=model.get("quantization"),
        context_tokens=configuration.get("context_tokens"),
        measurements=measurements,
        confidence=1.0,
        notes=f"standard protocol {run.get('status')}"
        if run.get("status")
        else "standard protocol",
    )
    info = extract_hardware(readme[:6000])
    if hardware.get("cpu"):
        info = replace(info, cpu=str(hardware["cpu"]))
    if hardware.get("ram_bytes"):
        info = replace(info, ram_gb=round(int(hardware["ram_bytes"]) / (1024**3)))
    total_vram = None
    if gpus:
        total_vram = round(sum(int(gpu.get("memory_bytes") or 0) for gpu in gpus) / (1024**3)) or (
            vram * len(gpus) if vram else None
        )
    return enrich_observation(
        observation,
        hardware_text=readme[:6000],
        model_text=readme,
        full_text=readme,
        hardware=info,
        vram_total_gb=total_vram,
    )


def _title(readme: str, folder: str) -> str:
    for line in readme.splitlines():
        if line.startswith("# "):
            return clean_text(line[2:])
    return folder


def _standard_readme(readme: str, folder: str, source_url: str) -> Observation | None:
    sections = _sections(readme)
    hardware = _find_section(sections, "hardware")
    model_section = _find_section(sections, "model", "configuration")
    results_section = _find_section(sections, "results", "speed", "measurements")
    if not results_section:
        return None
    identity = _extract_gpu(hardware or readme[:3000], _title(readme, folder))
    if identity is None:
        return None
    measurements: dict[str, Measurement] = {}
    for table in markdown_tables(results_section):
        headers = table["headers"]
        prompt_col = _median_column(headers, _column(headers, "prompt tok/s", "prompt t/s"))
        decode_col = _median_column(headers, _column(headers, "decode tok/s", "decode t/s"))
        if prompt_col is None and decode_col is None:
            continue
        token_col = _column(headers, "prompt tokens", "actual prompt tokens")
        for row in table["rows"]:
            if not any(row):
                continue
            label = row[0] if row else ""
            tokens = (
                parse_token_count(row[token_col])
                if token_col is not None and token_col < len(row)
                else None
            )
            case = case_for_tokens(tokens) or case_from_label(label)
            if not case:
                continue
            if prompt_col is not None and prompt_col < len(row):
                _add_measurement(measurements, f"prefill_{case}", row[prompt_col], case)
            if decode_col is not None and decode_col < len(row):
                _add_measurement(measurements, f"decode_{case}", row[decode_col], case)
    if not any(key.startswith(("decode_", "prefill_")) for key in measurements):
        return None
    text = f"{hardware}\n{model_section}\n{readme[:2000]}"
    observation = Observation(
        id=f"docs-{folder}",
        source="docs",
        source_url=source_url,
        title=_title(readme, folder),
        reported_at=parse_date(readme[:3000]) or parse_date(folder),
        tier="standard",
        protocol_status=_protocol_status(readme),
        gpu_key=identity.key,
        gpu_base_key=identity.base_key,
        gpu_name=identity.display,
        gpu_count=identity.count,
        gpu_names=[identity.display],
        vram_gb=identity.vram_gb,
        vendor=identity.vendor,
        category=identity.category,
        engine_version=parse_engine_version(text),
        model=_extract_model(text, model_section),
        quant=_extract_quant(text, model_section),
        context_tokens=parse_context(text),
        measurements=measurements,
        confidence=0.9,
    )
    return enrich_observation(
        observation,
        hardware_text=hardware,
        model_text=model_section,
        full_text=readme,
    )


def parse_community_readme(readme: str, folder: str, source_url: str) -> Observation | None:
    sections = _sections(readme)
    hardware = _find_section(sections, "hardware")
    model_section = _find_section(sections, "model", "configuration")
    results_section = _find_section(sections, "results", "speed", "measurements")
    if not results_section:
        return None
    identity = _extract_gpu(hardware or readme[:3000], _title(readme, folder))
    if identity is None:
        return None
    measurements: dict[str, Measurement] = {}
    for table in markdown_tables(results_section):
        headers = table["headers"]
        header_text = " ".join(headers).lower()
        if any(word in header_text for word in ("baseline", "same-session", "change", "session")):
            continue
        prompt_col = _median_column(
            headers, _column(headers, "prompt tok/s", "prompt t/s", "prefill")
        )
        decode_col = _median_column(
            headers, _column(headers, "decode tok/s", "decode t/s", "generation")
        )
        if prompt_col is None and decode_col is None:
            continue
        token_col = _column(headers, "prompt tokens", "actual prompt tokens")
        runs_col = next(
            (
                i
                for i, header in enumerate(headers)
                if header.strip().lower() in {"runs", "valid runs", "requests"}
            ),
            None,
        )
        ttft_col = _median_column(headers, _column(headers, "ttft"))
        header_n = None
        runs_header = re.search(r"\((\d+)\s+runs?\)", " ".join(headers), re.I)
        if runs_header:
            header_n = int(runs_header.group(1))
        # Skip comparison tables that do not describe a concrete prompt size.
        if token_col is None and not any(
            case_from_label(row[0] if row else "") for row in table["rows"]
        ):
            continue
        for row in table["rows"]:
            if not any(row):
                continue
            label = row[0] if row else ""
            tokens = (
                parse_token_count(row[token_col])
                if token_col is not None and token_col < len(row)
                else None
            )
            case = case_for_tokens(tokens) or case_from_label(label)
            if not case:
                continue
            row_n = header_n
            if runs_col is not None and runs_col < len(row):
                parsed_n = parse_number(row[runs_col])
                if parsed_n is not None:
                    row_n = int(parsed_n)
            if prompt_col is not None and prompt_col < len(row):
                _add_measurement(measurements, f"prefill_{case}", row[prompt_col], case, row_n)
            if decode_col is not None and decode_col < len(row):
                _add_measurement(measurements, f"decode_{case}", row[decode_col], case, row_n)
            if ttft_col is not None and ttft_col < len(row):
                _add_measurement(measurements, f"ttft_{case}", row[ttft_col], case, row_n)
    if not any(key.startswith(("decode_", "prefill_")) for key in measurements):
        return None
    text_n = None
    run_words = {"two": 2, "three": 3, "four": 4, "five": 5, "six": 6}
    match = re.search(r"\b(\d+|two|three|four|five|six)\s+runs?\b", readme, re.I)
    if match:
        raw_n = match.group(1).lower()
        text_n = int(raw_n) if raw_n.isdigit() else run_words.get(raw_n)
    if text_n:
        for key, measurement in list(measurements.items()):
            if measurement.n is None:
                measurements[key] = measurement.model_copy(update={"n": text_n})
    text = f"{hardware}\n{model_section}\n{readme[:3000]}"
    protocol = _protocol_status(readme)
    standard = bool(re.search(r"\bProtocol\b", readme[:1200])) and protocol is not None
    observation = Observation(
        id=f"docs-{folder}",
        source="docs",
        source_url=source_url,
        title=_title(readme, folder),
        reported_at=parse_date(readme[:3000]) or parse_date(folder),
        tier="standard" if standard else "community",
        protocol_status=protocol,
        gpu_key=identity.key,
        gpu_base_key=identity.base_key,
        gpu_name=identity.display,
        gpu_count=identity.count,
        gpu_names=[identity.display],
        vram_gb=identity.vram_gb,
        vendor=identity.vendor,
        category=identity.category,
        engine_version=parse_engine_version(text),
        model=_extract_model(text, model_section),
        quant=_extract_quant(text, model_section),
        context_tokens=parse_context(text),
        measurements=measurements,
        confidence=0.9 if standard else 0.8,
    )
    return enrich_observation(
        observation,
        hardware_text=hardware,
        model_text=model_section,
        full_text=readme,
    )


def parse_folder(
    folder: dict[str, str],
    readme: str,
    results: dict[str, Any] | None,
    settings: Settings,
) -> Observation | None:
    source_url = f"https://github.com/{settings.repo}/tree/{settings.branch}/{folder['path']}"
    if results and results.get("format") == "strata-standard-benchmark":
        observation = parse_standard_results(results, folder["name"], source_url, readme)
        if observation:
            return observation
    if results and folder["name"].lower().find("standard") >= 0:
        # A standard-looking results.json that does not match the format should not
        # fall through to the looser README parser.
        return None
    if re.search(r"\bProtocol\b", readme[:1200]) and _protocol_status(readme):
        return _standard_readme(readme, folder["name"], source_url)
    return parse_community_readme(readme, folder["name"], source_url)


def fetch_docs_reports(
    settings: Settings, force: bool = False, limit: int | None = None
) -> list[Observation]:
    folders = list_report_folders(settings, force=force)
    folders = [
        folder
        for folder in folders
        if "community" in folder["name"].lower() or "standard" in folder["name"].lower()
    ]
    if limit:
        folders = folders[:limit]
    print(f"docs: {len(folders)} community/standard report folders")

    def work(folder: dict[str, str]) -> Observation | None:
        slug = folder["name"]
        with _client() as client:
            readme_url = f"{BASE_RAW}/{settings.repo}/{settings.branch}/{folder['path']}/README.md"
            readme_path = _cache_path("docs", slug, "README.md")
            readme = _get_text(client, readme_url, readme_path, force=force)
            if not readme:
                return None
            results = None
            if "standard" in slug.lower():
                results_url = (
                    f"{BASE_RAW}/{settings.repo}/{settings.branch}/{folder['path']}/results.json"
                )
                results_path = _cache_path("docs", slug, "results.json")
                raw = _get_text(client, results_url, results_path, force=force)
                if raw:
                    try:
                        results = json.loads(raw)
                    except json.JSONDecodeError:
                        results = None
            return parse_folder(folder, readme, results, settings)

    observations: list[Observation] = []
    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = {pool.submit(work, folder): folder for folder in folders}
        for future in as_completed(futures):
            try:
                observation = future.result()
            except Exception as exc:  # noqa: BLE001 - one bad report must not stop the crawl
                print(f"  parse failed for {futures[future]['name']}: {exc}")
                continue
            if observation:
                observations.append(observation)
    observations.sort(key=lambda item: (item.reported_at or "", item.id), reverse=True)
    print(f"docs: parsed {len(observations)} reports")
    DATA_DIR.joinpath("benchmarks").mkdir(parents=True, exist_ok=True)
    with DATA_DIR.joinpath("benchmarks", "docs-observations.jsonl").open(
        "w", encoding="utf-8"
    ) as fh:
        for observation in observations:
            fh.write(observation.model_dump_json() + "\n")
    return observations
