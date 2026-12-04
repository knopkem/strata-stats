from datetime import date
from pathlib import Path

from strata_stats.normalize import normalize_gpu
from strata_stats.prices.hwindex import (
    HwIndexProduct,
    Sale,
    _load_cached_sales,
    _write_cached_sales,
    estimate_from_sales,
    fetch_product_sales,
    parse_sales_html,
)

SOURCE_DATE = date(2026, 12, 4)

PAGE = """
<section>
  <h2 class='hw-section__title'>Preisverlauf</h2>
  <p>No sales table here.</p>
</section>
<section>
  <h2 class='hw-section__title'>Letzte 30 Tage</h2>
  <div class="hw-table-scroll">
    <table>
      <thead><tr><th class="hw-num">Preis inkl. Versand</th></tr></thead>
      <tbody>
        <tr><td data-label="Datum"><time datetime='2026-12-03'>03.12.2026</time></td>
          <td data-label="Titel">Card A</td>
          <td data-label="Preis inkl. Versand" class="hw-num"><b>1.100 €</b></td>
          <td data-label="Weg"><span class='hw-card__meta'>Sofortkauf</span></td></tr>
        <tr><td data-label="Datum"><time datetime='2026-12-02'>02.12.2026</time></td>
          <td data-label="Titel">Card B</td>
          <td data-label="Preis inkl. Versand" class="hw-num"><b>1.207 €</b></td>
          <td data-label="Weg"><span class='hw-card__meta'>Sofortkauf</span></td></tr>
        <tr><td data-label="Datum"><time datetime='2026-12-01'>01.12.2026</time></td>
          <td data-label="Titel">Card C</td>
          <td data-label="Preis inkl. Versand" class="hw-num"><b>1.199 €</b></td>
          <td data-label="Weg"><span class='hw-card__meta'>Sofortkauf</span></td></tr>
        <tr><td data-label="Datum"><time datetime='2026-11-28'>28.11.2026</time></td>
          <td data-label="Titel">Card D</td>
          <td data-label="Preis inkl. Versand" class="hw-num"><b>1.038 €</b></td>
          <td data-label="Weg"><span class='hw-card__meta'>Sofortkauf</span></td></tr>
        <tr><td data-label="Datum"><time datetime='2026-11-27'>27.11.2026</time></td>
          <td data-label="Titel">Auction</td>
          <td data-label="Preis inkl. Versand" class="hw-num"><b>1.080 €</b></td>
          <td data-label="Weg"><span class='hw-badge hw-badge--auction'>Auktion</span></td></tr>
        <tr><td data-label="Datum"><time datetime='2026-11-10'>10.11.2026</time></td>
          <td data-label="Titel"><span class='hw-badge hw-badge--outlier'>Ausreißer</span></td>
          <td data-label="Preis inkl. Versand" class="hw-num"><b>1.679 €</b></td>
          <td data-label="Weg"><span class='hw-card__meta'>Sofortkauf</span></td></tr>
      </tbody>
    </table>
  </div>
</section>
<section>
  <h2 class='hw-section__title'>Mit angenommenem Preisvorschlag</h2>
  <table>
    <tbody>
      <tr><td data-label="Datum"><time datetime='2026-12-02'>02.12.2026</time></td>
        <td data-label="Titel">Proposal</td>
        <td data-label="Preis inkl. Versand" class="hw-num"><b>1.088 €</b></td>
        <td data-label="Weg"><span class='hw-card__meta'>Preisvorschlag</span></td></tr>
    </tbody>
  </table>
</section>
"""


def test_parse_sales_html_reads_both_tables_and_flags_outliers() -> None:
    sales = parse_sales_html(PAGE)
    assert len(sales) == 7
    assert {sale.way for sale in sales} == {"bin", "auction", "proposal"}
    outlier = [sale for sale in sales if sale.price == 1679]
    assert len(outlier) == 1
    assert outlier[0].outlier is True


def test_estimate_from_sales_uses_recent_bin_and_skips_outliers() -> None:
    sales = parse_sales_html(PAGE)
    estimate = estimate_from_sales(sales, "sold_bin", SOURCE_DATE)
    assert estimate is not None
    assert estimate["estimate_basis"] == "recent_sales"
    assert estimate["recent_n"] == 4
    assert estimate["recent_window_days"] == 7
    # 1038, 1100, 1199, 1207 -> 1149.5
    assert estimate["current_estimate"] == 1149.5
    # No older BIN sales, so no recent-vs-older trend.
    assert estimate["recent_trend_pct"] is None


def test_estimate_from_sales_includes_proposals_for_sold_all() -> None:
    sales = parse_sales_html(PAGE)
    estimate = estimate_from_sales(sales, "sold_all", SOURCE_DATE)
    assert estimate is not None
    assert estimate["recent_n"] == 6
    # 1038, 1080 (auction), 1088 (proposal), 1100, 1199, 1207 -> 1094
    assert estimate["current_estimate"] == 1094.0


def test_estimate_from_sales_widens_window_when_seven_days_are_thin() -> None:
    sales = [
        Sale(date(2026, 12, 3), 1100.0, "bin"),  # 1 day
        Sale(date(2026, 11, 28), 1000.0, "bin"),  # 6 days
        Sale(date(2026, 11, 24), 900.0, "bin"),  # 10 days
        Sale(date(2026, 11, 20), 800.0, "bin"),  # 14 days
    ]
    estimate = estimate_from_sales(
        sales, "sold_bin", SOURCE_DATE, window_days=7, max_window_days=14
    )
    assert estimate is not None
    assert estimate["recent_n"] == 4
    assert estimate["recent_window_days"] == 14
    assert estimate["current_estimate"] == 950.0


def test_estimate_from_sales_returns_none_for_thin_recent_sample() -> None:
    sales = [
        Sale(date(2026, 12, 3), 1100.0, "bin"),
        Sale(date(2026, 11, 1), 1000.0, "bin"),
    ]
    assert estimate_from_sales(sales, "sold_bin", SOURCE_DATE, min_recent=3) is None


def test_estimate_from_sales_ignores_sales_after_the_source_date() -> None:
    sales = [
        Sale(date(2026, 12, 3), 1100.0, "bin"),
        Sale(date(2026, 12, 6), 9999.0, "bin"),
        Sale(date(2026, 12, 2), 1200.0, "bin"),
        Sale(date(2026, 12, 1), 1300.0, "bin"),
    ]
    estimate = estimate_from_sales(sales, "sold_bin", SOURCE_DATE)
    assert estimate is not None
    assert estimate["recent_n"] == 3
    assert estimate["current_estimate"] == 1200.0


def test_fetch_product_sales_uses_cache_and_refuses_network_when_disabled(
    tmp_path: Path,
) -> None:
    product = HwIndexProduct(
        product_id="rtx-test",
        name="RTX Test",
        category="Grafikkarten",
        identity=normalize_gpu("RTX Test"),
        median_30=1000,
        sales_30=5,
        p25_30=None,
        p75_30=None,
        trend_7_30=0.0,
        median_bin=1000,
        sales_bin=5,
        median_all=1000,
        sales_all=5,
        quality="ordentlich",
        url="https://hwindex.de/produkte/rtx-test.html",
    )
    sales = [Sale(date(2026, 12, 3), 1000.0, "bin")]

    # No cache and no network -> nothing; the caller keeps the published median.
    assert (
        fetch_product_sales(
            None,
            product,
            source_date="2026-12-04",
            allow_network=False,
            cache_dir=tmp_path,
        )
        is None
    )

    cache_path = tmp_path / "hwindex" / "sales" / "2026-12-04" / "rtx-test.json"
    _write_cached_sales(cache_path, product, "2026-12-04", sales)
    loaded = _load_cached_sales(cache_path)
    assert loaded == sales
    assert (
        fetch_product_sales(
            None,
            product,
            source_date="2026-12-04",
            allow_network=False,
            cache_dir=tmp_path,
        )
        == sales
    )
