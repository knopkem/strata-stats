from strata_stats.normalize import normalize_gpu
from strata_stats.prices.hwindex import (
    HwIndexProduct,
    build_index,
    gpu_products,
    match_gpu,
    select_price,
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
