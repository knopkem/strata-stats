from strata_stats.normalize import normalize_gpu
from strata_stats.prices.hwindex import (
    HwIndexProduct,
    build_index,
    gpu_products,
    match_gpu,
    select_price,
    trend_adjusted_price,
)


def product(
    product_id: str,
    name: str,
    *,
    bin_median: float | None = 500,
    bin_sales: int = 5,
    all_median: float | None = 520,
    all_sales: int = 6,
) -> HwIndexProduct:
    return HwIndexProduct(
        product_id=product_id,
        name=name,
        category="Grafikkarten",
        identity=normalize_gpu(name),
        median_30=all_median,
        sales_30=all_sales,
        p25_30=400,
        p75_30=600,
        trend_7_30=1.2,
        median_bin=bin_median,
        sales_bin=bin_sales,
        median_all=all_median,
        sales_all=all_sales,
        quality="ordentlich",
        url=f"https://hwindex.de/produkte/{product_id}.html",
    )


def test_select_price_prefers_bin() -> None:
    selected = select_price(product("rtx-4090", "RTX 4090"))
    assert selected is not None
    assert selected.price_type == "sold_bin"
    assert selected.median == 500


def test_select_price_falls_back_to_all() -> None:
    selected = select_price(
        product("rtx-4090", "RTX 4090", bin_median=None, bin_sales=1, all_median=520, all_sales=6)
    )
    assert selected is not None
    assert selected.price_type == "sold_all"
    assert selected.median == 520


def test_select_price_requires_samples() -> None:
    selected = select_price(
        product("rtx-4090", "RTX 4090", bin_median=500, bin_sales=1, all_median=520, all_sales=2)
    )
    assert selected is None


def test_trend_adjustment_projects_rising_market() -> None:
    estimate = trend_adjusted_price(760, 749, 850, 7.5, 30, 13)
    assert estimate["estimate_basis"] == "trend_adjusted"
    assert estimate["estimate_confidence"] == "normal"
    assert 875 <= estimate["current_estimate"] <= 900


def test_trend_adjustment_projects_falling_market() -> None:
    estimate = trend_adjusted_price(760, 700, 850, -5, 30, 13)
    assert estimate["current_estimate"] < 760


def test_trend_adjustment_is_clamped_to_observed_range() -> None:
    estimate = trend_adjusted_price(760, 749, 850, 50, 30, 13)
    assert estimate["current_estimate"] <= 850 * 1.35
    assert estimate["estimate_confidence"] == "low"


def test_trend_adjustment_without_trend_returns_median() -> None:
    estimate = trend_adjusted_price(760, 749, 850, None, 30, 13)
    assert estimate["current_estimate"] == 760
    assert estimate["estimate_basis"] == "median"
    assert estimate["estimate_confidence"] == "low"


def test_trend_adjustment_flags_thin_samples() -> None:
    estimate = trend_adjusted_price(500, 450, 600, 4, 30, 7)
    assert estimate["current_estimate"] > 500
    assert estimate["estimate_confidence"] == "low"


def test_match_prefers_specific_variant() -> None:
    dataset = {
        "produkte": [
            {
                "produkt_id": "rtx-3060",
                "produkt": "RTX 3060",
                "kategorie": "Grafikkarten",
            },
            {
                "produkt_id": "rtx-3060-12g",
                "produkt": "RTX 3060 12G",
                "kategorie": "Grafikkarten",
            },
        ]
    }
    products = gpu_products(dataset)
    index = build_index(products)
    matched = match_gpu({"id": "rtx-3060-12g", "name": "RTX 3060 12GB", "vram_gb": 12}, index)
    assert matched is not None
    assert matched.product_id == "rtx-3060-12g"
