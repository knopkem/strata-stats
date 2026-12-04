import type { Price } from './types';

export const eur = new Intl.NumberFormat('de-DE', {
  style: 'currency',
  currency: 'EUR',
  maximumFractionDigits: 0
});

export const eur2 = new Intl.NumberFormat('de-DE', {
  style: 'currency',
  currency: 'EUR',
  maximumFractionDigits: 2
});

export const num = new Intl.NumberFormat('en-US', {
  maximumFractionDigits: 1
});

export const int = new Intl.NumberFormat('en-US', {
  maximumFractionDigits: 0
});

export function speed(value: number | null | undefined): string {
  return value == null ? '—' : `${num.format(value)} tok/s`;
}

export function price(value: number | null | undefined): string {
  return value == null ? '—' : eur.format(value);
}

/**
 * Price to use for value comparisons. ``current_estimate`` is the measured
 * recent (7-day) sold median; fall back to the 30-day median when the pipeline
 * could not produce an estimate (older snapshots).
 */
export function priceNow(value: Price | null | undefined): number | null {
  if (!value) return null;
  return value.current_estimate ?? value.median ?? null;
}

/** True when ``priceNow`` is an estimate rather than the raw 30-day sold median. */
export function isEstimate(value: Price | null | undefined): boolean {
  if (!value || value.current_estimate == null) return false;
  return value.estimate_basis !== 'median';
}

/** Use the sale-list trend when available, otherwise HWIndex's published trend. */
export function priceTrend(value: Price | null | undefined): number | null | undefined {
  return value?.recent_trend_pct ?? value?.trend_7d_pct ?? null;
}

/** Human-readable basis for the current estimate. */
export function priceEstimateLabel(value: Price | null | undefined): string {
  if (!value) return 'sold median';
  if (value.estimate_basis === 'recent_sales') {
    const window = value.recent_window_days ? `${value.recent_window_days}d` : '';
    const n = value.recent_n != null ? ` · n=${value.recent_n}` : '';
    return `recent ${window} sold median${n}`;
  }
  if (value.estimate_basis === 'recent_median') return 'recent 7d sold median';
  if (value.estimate_basis === 'trend_adjusted') return 'trend-adjusted sold median';
  return '30d sold median';
}

export function priceDetail(value: Price | null | undefined): string {
  if (!value) return 'no price';
  const current = priceNow(value);
  if (current == null) return 'no price';
  const sold = value.median;
  const window = value.window_days ? ` (${value.window_days}d)` : '';
  if (value.current_estimate != null && sold != null && Math.abs(current - sold) >= 1) {
    return `${price(current)} now · ${price(sold)} sold${window}`;
  }
  return `${price(sold)} sold${window}`;
}

export function trendLabel(value: number | null | undefined): string {
  if (value == null || Math.abs(value) < 3) return '';
  return `${value > 0 ? '↑' : '↓'} ${num.format(Math.abs(value))}%/wk`;
}

export function pct(value: number | null | undefined): string {
  return value == null ? '—' : `${num.format(value)}`;
}

export function shortDate(value: string | null | undefined): string {
  if (!value) return '—';
  const parsed = new Date(`${value.slice(0, 10)}T00:00:00Z`);
  if (Number.isNaN(parsed.getTime())) return value;
  return new Intl.DateTimeFormat('de-DE', { day: '2-digit', month: 'short', year: 'numeric' }).format(
    parsed
  );
}

export function caseLabel(value: string | null | undefined): string {
  if (!value) return '';
  if (value === 'short') return 'short chat';
  if (value === 'mixed') return 'mixed cases';
  if (value === 'custom') return 'custom case';
  return `${value.toUpperCase()} prompt`;
}

export function priceTypeLabel(value: string | undefined): string {
  return value === 'sold_all' ? 'all sale types' : 'Buy It Now sales';
}
