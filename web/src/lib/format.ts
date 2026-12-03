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
