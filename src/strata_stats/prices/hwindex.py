from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import UTC, datetime
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

import httpx
import yaml

from ..config import CACHE_DIR, CONFIG_DIR, DATA_DIR, Settings
from ..normalize import GpuIdentity, normalize_gpu

CITATION = "Quelle: HWIndex (https://hwindex.de), Stand {date}."
USER_AGENT = "strata-stats/0.1 (+https://github.com/)"


@dataclass(frozen=True)
class HwIndexProduct:
    product_id: str
    name: str
    category: str
    identity: GpuIdentity
    median_30: float | None
    sales_30: int
    p25_30: float | None
    p75_30: float | None
    trend_7_30: float | None
    median_bin: float | None
    sales_bin: int
    median_all: float | None
    sales_all: int
    quality: str | None
    url: str


@dataclass(frozen=True)
class SelectedPrice:
    median: float
    price_type: str
    n: int


def _cache_path() -> Path:
    path = CACHE_DIR / "hwindex" / "preise.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def fetch_dataset(settings: Settings, force: bool = False) -> dict[str, Any]:
    cache = _cache_path()
    if cache.exists() and not force:
        return json.loads(cache.read_text(encoding="utf-8"))

    headers = {"User-Agent": USER_AGENT, "Accept": "application/json"}
    if cache.exists() and not force:
        # Conditional request support for manual runs. The CI path uses force.
        headers["If-Modified-Since"] = datetime.fromtimestamp(
            cache.stat().st_mtime, tz=UTC
        ).strftime("%a, %d %b %Y %H:%M:%S GMT")
    url = str(settings.prices.get("url", "https://hwindex.de/daten/preise.json"))
    with httpx.Client(headers=headers, timeout=30, follow_redirects=True) as client:
        response = client.get(url)
        if response.status_code == 304 and cache.exists():
            return json.loads(cache.read_text(encoding="utf-8"))
        response.raise_for_status()
        data = response.json()
    cache.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    return data


def _num(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _int(value: Any) -> int:
    try:
        return int(value or 0)
    except (TypeError, ValueError):
        return 0


def gpu_products(dataset: dict[str, Any]) -> list[HwIndexProduct]:
    products: list[HwIndexProduct] = []
    for raw in dataset.get("produkte") or []:
        category = str(raw.get("kategorie") or "")
        if "Grafikkarte" not in category:
            continue
        identity = normalize_gpu(str(raw.get("produkt") or ""))
        products.append(
            HwIndexProduct(
                product_id=str(raw.get("produkt_id") or ""),
                name=str(raw.get("produkt") or ""),
                category=category,
                identity=identity,
                median_30=_num(raw.get("median_30_tage")),
                sales_30=_int(raw.get("verkaeufe_30_tage")),
                p25_30=_num(raw.get("p25_30_tage")),
                p75_30=_num(raw.get("p75_30_tage")),
                trend_7_30=_num(raw.get("trend_7_zu_30_prozent")),
                median_bin=_num(raw.get("median_sofortkauf_30_tage")),
                sales_bin=_int(raw.get("verkaeufe_sofortkauf_30_tage")),
                median_all=_num(raw.get("median_alle_wege_30_tage")),
                sales_all=_int(raw.get("verkaeufe_alle_wege_30_tage")),
                quality=str(raw.get("datenqualitaet") or "") or None,
                url=str(raw.get("seite") or ""),
            )
        )
    return products


def build_index(products: list[HwIndexProduct]) -> dict[str, Any]:
    by_key: dict[str, list[HwIndexProduct]] = {}
    by_base: dict[str, list[HwIndexProduct]] = {}
    by_id = {product.product_id: product for product in products}
    for product in products:
        by_key.setdefault(product.identity.key, []).append(product)
        by_base.setdefault(product.identity.base_key, []).append(product)
    return {"by_key": by_key, "by_base": by_base, "by_id": by_id}


def match_gpu(gpu: dict[str, Any], index: dict[str, Any]) -> HwIndexProduct | None:
    hwindex_id = gpu.get("hwindex_id")
    if hwindex_id and hwindex_id in index["by_id"]:
        return index["by_id"][hwindex_id]

    identity = normalize_gpu(str(gpu.get("name") or gpu.get("id") or ""))
    key = str(gpu.get("id") or identity.key)
    exact = index["by_key"].get(key)
    if exact:
        return _prefer_product(exact, key)

    base = str(gpu.get("base_key") or identity.base_key)
    vram = gpu.get("vram_gb") or identity.vram_gb
    candidates = index["by_base"].get(base) or []
    if vram:
        same_vram = [p for p in candidates if p.identity.vram_gb == int(vram)]
        if len(same_vram) == 1:
            return same_vram[0]
    if len(candidates) == 1:
        return candidates[0]

    # Final fuzzy pass over display names. Keep this conservative.
    target = f"{gpu.get('name', '')}".lower()
    best: tuple[float, HwIndexProduct] | None = None
    for product in candidates:
        ratio = SequenceMatcher(None, target, product.identity.display.lower()).ratio()
        if best is None or ratio > best[0]:
            best = (ratio, product)
    if best and best[0] >= 0.92:
        return best[1]
    return None


def _prefer_product(products: list[HwIndexProduct], key: str) -> HwIndexProduct:
    def score(product: HwIndexProduct) -> tuple[int, int, int]:
        exact_id = int(product.product_id == key)
        explicit_vram = int(bool(re.search(r"\d+\s*G(?:B)?\b", product.name, re.I)))
        activity = product.sales_bin + product.sales_all
        return (exact_id, explicit_vram, activity)

    return max(products, key=score)


def select_price(product: HwIndexProduct, min_sales: int = 3) -> SelectedPrice | None:
    if product.sales_bin >= min_sales and product.median_bin:
        return SelectedPrice(product.median_bin, "sold_bin", product.sales_bin)
    if product.sales_all >= min_sales and product.median_all:
        return SelectedPrice(product.median_all, "sold_all", product.sales_all)
    return None


# A flat trailing window has an average sale age of half the window. In a market
# that moves several percent per week, the trailing median therefore describes a
# price from roughly two weeks ago. Cap the extrapolation so a noisy or extreme
# trend cannot produce an absurd estimate.
TREND_CLAMP_PCT = 12.0
ESTIMATE_CEILING_FACTOR = 1.35


def trend_adjusted_price(
    median: float,
    p25: float | None,
    p75: float | None,
    trend_7d_pct: float | None,
    window_days: int,
    n: int,
) -> dict[str, Any]:
    """Estimate today's price from a trailing median and its weekly trend.

    ``median`` is the trailing-window sold median; the returned
    ``current_estimate`` projects it forward by the window's average sale age.
    The estimate is clamped to the observed interquartile range (with headroom)
    so it stays anchored to real sales.
    """
    lag_days = window_days / 2
    if trend_7d_pct is None:
        return {
            "current_estimate": round(median, 2),
            "estimate_basis": "median",
            "lag_days": round(lag_days, 1),
            "estimate_confidence": "low",
        }

    trend = max(-TREND_CLAMP_PCT, min(TREND_CLAMP_PCT, float(trend_7d_pct)))
    estimate = median * (1 + trend / 100) ** (lag_days / 7)
    if p25:
        estimate = max(estimate, float(p25))
    if p75:
        estimate = min(estimate, float(p75) * ESTIMATE_CEILING_FACTOR)
    confidence = "low" if n < 10 or abs(float(trend_7d_pct)) > 15 else "normal"
    return {
        "current_estimate": round(estimate, 2),
        "estimate_basis": "trend_adjusted",
        "lag_days": round(lag_days, 1),
        "estimate_confidence": confidence,
    }


def load_registry(path: Path | None = None) -> list[dict[str, Any]]:
    path = path or (CONFIG_DIR / "gpus.yml")
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing; run `uv run strata-stats registry` first")
    with path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    return list(data.get("gpus") or [])


def update_prices(settings: Settings, force: bool = True) -> dict[str, Any]:
    dataset = fetch_dataset(settings, force=force)
    source_date = str(dataset.get("stand") or "")
    products = gpu_products(dataset)
    index = build_index(products)
    registry = load_registry()
    min_sales = int(settings.prices.get("min_sales", 3))
    window_days = int(settings.prices.get("window_days", 30))
    fetched_at = datetime.now(tz=UTC).isoformat(timespec="seconds")

    entries: dict[str, Any] = {}
    unmatched: list[str] = []
    no_data: list[str] = []
    for gpu in registry:
        gpu_id = str(gpu.get("id") or "")
        if not gpu_id or not gpu.get("price_eligible", True):
            continue
        product = match_gpu(gpu, index)
        if product is None:
            unmatched.append(gpu_id)
            continue
        if (
            product.identity.vram_gb
            and gpu.get("vram_gb")
            and product.identity.vram_gb != int(gpu["vram_gb"])
        ):
            no_data.append(f"{gpu_id}(vram-mismatch)")
            continue
        selected = select_price(product, min_sales=min_sales)
        if selected is None:
            no_data.append(gpu_id)
            continue
        match_quality = "exact" if product.identity.vram_gb == gpu.get("vram_gb") else "model"
        estimate = trend_adjusted_price(
            selected.median,
            product.p25_30,
            product.p75_30,
            product.trend_7_30,
            window_days,
            selected.n,
        )
        entries[gpu_id] = {
            "gpu_id": gpu_id,
            "hwindex_id": product.product_id,
            "median": selected.median,
            "currency": "EUR",
            "price_type": selected.price_type,
            "n": selected.n,
            "p25": product.p25_30,
            "p75": product.p75_30,
            "trend_7d_pct": product.trend_7_30,
            **estimate,
            "data_quality": product.quality,
            "source_date": source_date,
            "source_url": product.url,
            "source_name": "HWIndex",
            "marketplace": "ebay_de",
            "window_days": window_days,
            "attribution": CITATION.format(date=source_date),
            "match_quality": match_quality,
        }

    payload = {
        "source": "hwindex",
        "source_date": source_date,
        "fetched_at": fetched_at,
        "marketplace": "ebay_de",
        "currency": "EUR",
        "window_days": int(settings.prices.get("window_days", 30)),
        "price_kind": "sold",
        "attribution": CITATION.format(date=source_date),
        "gpus": entries,
    }

    DATA_DIR.joinpath("prices").mkdir(parents=True, exist_ok=True)
    latest_path = DATA_DIR / "prices" / "latest.json"
    previous: dict[str, Any] | None = None
    if latest_path.exists():
        try:
            previous = json.loads(latest_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            previous = None
    previous_date = previous.get("source_date") if previous else None
    if previous_date and source_date and previous_date > source_date:
        print(f"refusing to replace {previous_date} with older HWIndex date {source_date}")
        return previous
    if previous and previous.get("source_date") == source_date and previous.get("gpus") == entries:
        print(f"prices unchanged (source date {source_date})")
        return previous

    latest_path.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    (DATA_DIR / "prices" / "meta.json").write_text(
        json.dumps(
            {
                "source": "hwindex",
                "source_date": source_date,
                "fetched_at": fetched_at,
                "gpu_count": len(entries),
                "unmatched": sorted(unmatched),
                "no_data": sorted(no_data),
                "attribution": CITATION.format(date=source_date),
            },
            ensure_ascii=False,
            indent=1,
        ),
        encoding="utf-8",
    )
    history_dir = DATA_DIR / "prices" / "history"
    history_dir.mkdir(parents=True, exist_ok=True)
    if source_date:
        (history_dir / f"{source_date}.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8"
        )
    print(
        f"prices: {len(entries)} matched, {len(no_data)} without enough sales, "
        f"{len(unmatched)} unmapped (source date {source_date})"
    )
    return payload


def read_history() -> list[dict[str, Any]]:
    history_dir = DATA_DIR / "prices" / "history"
    if not history_dir.exists():
        return []
    out: list[dict[str, Any]] = []
    for path in sorted(history_dir.glob("*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue
        out.append(data)
    return out
