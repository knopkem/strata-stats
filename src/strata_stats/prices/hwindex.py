from __future__ import annotations

import json
import re
import statistics
import time
from contextlib import nullcontext
from dataclasses import dataclass
from datetime import UTC, date, datetime
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

import httpx
import yaml

from ..config import CACHE_DIR, CONFIG_DIR, DATA_DIR, Settings
from ..normalize import GpuIdentity, normalize_gpu

CITATION = "Quelle: HWIndex (https://hwindex.de), Stand {date}."
USER_AGENT = "strata-stats/0.1 (+https://github.com/knopkem/strata-stats)"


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


@dataclass(frozen=True)
class Sale:
    """One dated sale from an HWIndex product page."""

    sold_on: date
    price: float
    way: str  # bin | auction | proposal | unknown
    outlier: bool = False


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


# HWIndex publishes a 7-day median beside the 30-day median. Its
# ``trend_7_zu_30_prozent`` field is the relative change between the two:
#
#     trend = median_7d / median_30d - 1
#
# Both medians are computed from the same dated individual sales that the
# product pages list under "Letzte 30 Tage", so the 7-day median already
# reflects sales close to today. Recover it directly instead of treating the
# change as a weekly rate and compounding it over the 15-day midpoint of the
# 30-day window: that double-counts the move and projects roughly 24 days ahead.
RECENT_WINDOW_DAYS = 7
RECENT_LAG_DAYS = RECENT_WINDOW_DAYS / 2
TREND_CLAMP_PCT = 60.0
ESTIMATE_FLOOR_FACTOR = 0.6
ESTIMATE_CEILING_FACTOR = 1.4


def recent_price_estimate(
    median: float,
    p25: float | None,
    p75: float | None,
    trend_7d_pct: float | None,
    n: int,
) -> dict[str, Any]:
    """Estimate today's price from HWIndex's measured 7-day median.

    ``trend_7d_pct`` is the published change of the 7-day median versus the
    30-day median, not a weekly growth rate. Applying it once to the selected
    30-day median gives the median of the most recent seven days of sales.
    Thin samples and extreme moves are flagged, and the result is kept inside a
    loose band around the observed 30-day quartiles so one odd sale cannot
    dominate.
    """
    lag_days = RECENT_LAG_DAYS
    if trend_7d_pct is None:
        return {
            "current_estimate": round(median, 2),
            "estimate_basis": "median",
            "lag_days": round(lag_days, 1),
            "estimate_confidence": "low",
        }

    trend = max(-TREND_CLAMP_PCT, min(TREND_CLAMP_PCT, float(trend_7d_pct)))
    estimate = median * (1 + trend / 100)
    if p25:
        estimate = max(estimate, float(p25) * ESTIMATE_FLOOR_FACTOR)
    if p75:
        estimate = min(estimate, float(p75) * ESTIMATE_CEILING_FACTOR)
    confidence = "low" if n < 10 or abs(float(trend_7d_pct)) > 20 else "normal"
    return {
        "current_estimate": round(estimate, 2),
        "estimate_basis": "recent_median",
        "lag_days": round(lag_days, 1),
        "estimate_confidence": confidence,
    }


SALES_WINDOW_DAYS = 7
SALES_MIN_RECENT = 3
SALES_MAX_AGE_DAYS = 30
_SALE_SECTIONS = ("Letzte 30 Tage", "Mit angenommenem Preisvorschlag")


def _parse_euro(text: str) -> float | None:
    raw = text.replace("€", "").replace("\xa0", "").replace(" ", "").strip()
    if not raw:
        return None
    if re.fullmatch(r"\d{1,3}(?:\.\d{3})+(?:,\d+)?", raw):
        raw = raw.replace(".", "")
    try:
        return float(raw.replace(",", "."))
    except ValueError:
        return None


def _sale_way(cell: str) -> str:
    if "Sofortkauf" in cell:
        return "bin"
    if "Auktion" in cell:
        return "auction"
    if "Preisvorschlag" in cell:
        return "proposal"
    return "unknown"


def parse_sales_html(html: str) -> list[Sale]:
    """Parse the dated sales tables from an HWIndex product page.

    The main table ("Letzte 30 Tage") lists Buy-It-Now and auction sales; the
    second table lists accepted price proposals. HWIndex marks outliers in the
    row title and leaves them out of its medians, so we do the same.
    """
    sales: list[Sale] = []
    sections = re.finditer(
        r"<h2 class=['\"]hw-section__title['\"]>(.*?)</h2>(.*?)</section>",
        html,
        re.S,
    )
    for section in sections:
        title = re.sub(r"<[^>]+>", "", section.group(1)).strip()
        if title not in _SALE_SECTIONS:
            continue
        default_way = "proposal" if "Preisvorschlag" in title else "unknown"
        for row in re.findall(r"<tr>(.*?)</tr>", section.group(2), re.S):
            date_match = re.search(r"<time datetime=['\"]([^'\"]+)['\"]", row)
            price_match = re.search(
                r"class=['\"]hw-num['\"][^>]*>\s*<b>\s*([\d.,]+)\s*€\s*</b>",
                row,
            )
            if not date_match or not price_match:
                continue
            price = _parse_euro(price_match.group(1))
            if price is None:
                continue
            try:
                sold_on = date.fromisoformat(date_match.group(1)[:10])
            except ValueError:
                continue
            way_cell = re.search(r"data-label=['\"]Weg['\"]>(.*?)</td>", row, re.S)
            way = _sale_way(way_cell.group(1)) if way_cell else default_way
            if way == "unknown":
                way = default_way
            outlier = "hw-badge--outlier" in row or "Ausreißer" in row
            sales.append(Sale(sold_on=sold_on, price=price, way=way, outlier=outlier))
    return sales


def estimate_from_sales(
    sales: list[Sale],
    price_type: str,
    source_date: date,
    *,
    window_days: int = SALES_WINDOW_DAYS,
    max_window_days: int = 14,
    min_recent: int = SALES_MIN_RECENT,
) -> dict[str, Any] | None:
    """Estimate today's price from the dated sales on a product page.

    Only the sale types that make up the selected median are used: Buy-It-Now
    for ``sold_bin`` and Buy-It-Now + auction + accepted proposals for
    ``sold_all``. Rows HWIndex marks as outliers are ignored. The estimate is
    the measured median of sales in the smallest recent window that contains
    ``min_recent`` sales (7 days first, then ``max_window_days``), not a
    projection, so it follows the latest sales without compounding a trend.
    Returns ``None`` when even the widest window has too few usable sales, so
    the caller can keep the published 7-day-median fallback.
    """
    allowed = {"sold_bin": {"bin"}, "sold_all": {"bin", "auction", "proposal"}}.get(
        price_type, {"bin"}
    )
    kept = [
        sale
        for sale in sales
        if sale.way in allowed
        and not sale.outlier
        and 0 <= (source_date - sale.sold_on).days <= SALES_MAX_AGE_DAYS
    ]
    recent: list[Sale] = []
    chosen_window = 0
    for candidate in sorted({window_days, max_window_days}):
        recent = [
            sale
            for sale in kept
            if (source_date - sale.sold_on).days <= candidate
        ]
        if len(recent) >= min_recent:
            chosen_window = candidate
            break
    if not chosen_window:
        return None

    recent_median = statistics.median([sale.price for sale in recent])
    older = [
        sale
        for sale in kept
        if chosen_window < (source_date - sale.sold_on).days <= SALES_MAX_AGE_DAYS
    ]
    trend_pct: float | None = None
    if len(older) >= min_recent:
        older_median = statistics.median([sale.price for sale in older])
        if older_median > 0:
            trend_pct = (recent_median / older_median - 1) * 100
    confidence = (
        "low" if len(kept) < 10 or (trend_pct is not None and abs(trend_pct) > 20) else "normal"
    )
    return {
        "current_estimate": round(recent_median, 2),
        "estimate_basis": "recent_sales",
        "lag_days": round(chosen_window / 2, 1),
        "estimate_confidence": confidence,
        "recent_n": len(recent),
        "recent_window_days": chosen_window,
        "recent_sales_median": round(recent_median, 2),
        "recent_trend_pct": round(trend_pct, 1) if trend_pct is not None else None,
    }


def _sales_cache_path(
    source_date: str, product_id: str, cache_dir: Path | None = None
) -> Path:
    root = (cache_dir or CACHE_DIR) / "hwindex" / "sales" / (source_date or "unknown")
    return root / f"{product_id}.json"


def _load_cached_sales(path: Path) -> list[Sale] | None:
    if not path.exists():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    out: list[Sale] = []
    for raw in payload.get("sales") or []:
        try:
            out.append(
                Sale(
                    sold_on=date.fromisoformat(str(raw["date"])[:10]),
                    price=float(raw["price"]),
                    way=str(raw.get("way") or "unknown"),
                    outlier=bool(raw.get("outlier")),
                )
            )
        except (KeyError, TypeError, ValueError):
            continue
    return out


def _write_cached_sales(
    path: Path, product: HwIndexProduct, source_date: str, sales: list[Sale]
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "product_id": product.product_id,
        "source_date": source_date,
        "fetched_at": datetime.now(tz=UTC).isoformat(timespec="seconds"),
        "sales": [
            {
                "date": sale.sold_on.isoformat(),
                "price": sale.price,
                "way": sale.way,
                "outlier": sale.outlier,
            }
            for sale in sales
        ],
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")


def fetch_product_sales(
    client: httpx.Client | None,
    product: HwIndexProduct,
    *,
    source_date: str,
    allow_network: bool,
    cache_dir: Path | None = None,
    delay_seconds: float = 0.0,
) -> list[Sale] | None:
    """Load a product's dated sales, using a per-source-date cache.

    Cached pages are reused when present. With ``allow_network=False`` (the
    ``prices --cached`` path) a cache miss returns ``None`` instead of touching
    the network, so the caller falls back to the published median.
    """
    if not product.url:
        return None
    cache_path = _sales_cache_path(source_date, product.product_id, cache_dir)
    cached = _load_cached_sales(cache_path)
    if cached is not None:
        return cached
    if not allow_network or client is None:
        return None
    try:
        response = client.get(product.url)
        response.raise_for_status()
    except (httpx.HTTPError, ValueError):
        if delay_seconds:
            time.sleep(delay_seconds)
        return None
    if delay_seconds:
        time.sleep(delay_seconds)
    sales = parse_sales_html(response.text)
    if sales:
        _write_cached_sales(cache_path, product, source_date, sales)
    return sales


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
    recent_sales_enabled = bool(settings.prices.get("recent_sales", True))
    recent_window = int(settings.prices.get("recent_sales_window_days", SALES_WINDOW_DAYS))
    recent_max_window = int(settings.prices.get("recent_sales_max_window_days", 14))
    recent_min = int(settings.prices.get("recent_sales_min", SALES_MIN_RECENT))
    page_delay = float(settings.prices.get("page_delay_seconds", 0.25))
    try:
        source_day = (
            date.fromisoformat(source_date[:10])
            if source_date
            else datetime.now(tz=UTC).date()
        )
    except ValueError:
        source_day = datetime.now(tz=UTC).date()
    fetched_at = datetime.now(tz=UTC).isoformat(timespec="seconds")

    entries: dict[str, Any] = {}
    unmatched: list[str] = []
    no_data: list[str] = []
    recent_used = 0
    recent_fallback: list[str] = []

    client_context = (
        httpx.Client(
            headers={"User-Agent": USER_AGENT, "Accept": "text/html"},
            timeout=30,
            follow_redirects=True,
        )
        if recent_sales_enabled and force
        else nullcontext(None)
    )
    with client_context as client:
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
            match_quality = (
                "exact" if product.identity.vram_gb == gpu.get("vram_gb") else "model"
            )
            estimate = recent_price_estimate(
                selected.median,
                product.p25_30,
                product.p75_30,
                product.trend_7_30,
                selected.n,
            )
            if recent_sales_enabled:
                sales = fetch_product_sales(
                    client,
                    product,
                    source_date=source_date,
                    allow_network=force,
                    delay_seconds=page_delay,
                )
                page_estimate = (
                    estimate_from_sales(
                        sales,
                        selected.price_type,
                        source_day,
                        window_days=recent_window,
                        max_window_days=recent_max_window,
                        min_recent=recent_min,
                    )
                    if sales
                    else None
                )
                if page_estimate:
                    estimate = page_estimate
                    recent_used += 1
                else:
                    recent_fallback.append(gpu_id)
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
                "recent_sales_used": recent_used,
                "recent_sales_fallback": sorted(recent_fallback),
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
    if recent_sales_enabled:
        print(
            f"recent sales: {recent_used} from product pages, "
            f"{len(recent_fallback)} kept the published 7-day fallback"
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
