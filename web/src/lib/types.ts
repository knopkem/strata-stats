export interface Metric {
  median: number;
  p25: number;
  p75: number;
  n_reports: number;
  n_eff: number;
  case: string;
  cases: Record<string, number>;
  excluded?: number;
  estimated?: boolean;
}

export interface Combo {
  score: number;
  pct_decode: number;
  pct_prefill: number;
  weights: { prefill: number; decode: number };
}

export interface Price {
  gpu_id: string;
  hwindex_id: string;
  median: number;
  currency: string;
  price_type: 'sold_bin' | 'sold_all';
  n: number;
  p25: number | null;
  p75: number | null;
  trend_7d_pct: number | null;
  /** Recent sold median from the product-page sales, or the published 7-day fallback. */
  current_estimate: number | null;
  /**
   * ``recent_sales`` uses the dated product-page sales; ``recent_median`` is the
   * published 7-day fallback; ``trend_adjusted`` is kept for older snapshots.
   */
  estimate_basis: 'recent_sales' | 'recent_median' | 'trend_adjusted' | 'median';
  lag_days: number | null;
  estimate_confidence: 'normal' | 'low';
  /** Present when the estimate came from the product-page sale list. */
  recent_n?: number;
  recent_window_days?: number;
  recent_sales_median?: number;
  recent_trend_pct?: number | null;
  data_quality: string | null;
  source_date: string;
  source_url: string;
  source_name: string;
  marketplace: string;
  window_days: number;
  attribution: string;
  match_quality?: 'exact' | 'model';
}

export interface Value {
  combo_per_1000_eur: number;
  price_eur: number;
  price_basis: 'current_estimate' | 'median';
  price_sold_eur: number | null;
}

export type Residency = 'resident' | 'ram_resident' | 'low_ram' | 'oversized' | 'unknown';

export interface Config {
  key: string;
  model: string;
  weights: 'ista' | 'unsloth' | 'gyro' | 'other' | 'mixed';
  quant: string;
  residency: Residency;
  ram_bucket: string | null;
  ram_gb: number | null;
  gpu_count: number;
  expert_gb: number | null;
  normalized?: boolean;
  estimated?: boolean;
  reference_quant?: string;
  source_quants?: string[];
  decode: Metric | null;
  prefill: Metric | null;
  combo: Combo | null;
  combo_n: number;
  case_key?: string;
  n_reports: number;
  latest_report_at: string | null;
  source_ids: string[];
  value: Value | null;
}

export interface Gpu {
  id: string;
  name: string;
  vendor: string;
  vram_gb: number | null;
  category: string;
  hwindex_id: string | null;
  aliases: string[];
  reports_count: number;
  latest_report_at: string | null;
  price: Price | null;
  configs: Config[];
  normalized_configs: Config[];
}

export interface Measurement {
  value: number;
  minimum: number | null;
  maximum: number | null;
  n: number | null;
  case: string;
  unit: string;
}

export interface Benchmark {
  id: string;
  source: 'docs' | 'issue' | 'pull_request';
  source_url: string;
  title: string;
  reported_at: string | null;
  tier: 'standard' | 'community' | 'ad_hoc' | 'unverified';
  protocol_status: string | null;
  gpu_key: string | null;
  gpu_base_key: string | null;
  gpu_name: string;
  gpu_count: number;
  gpu_names: string[];
  vram_gb: number | null;
  vendor: string;
  category: string;
  engine_version: string | null;
  model: string | null;
  quant: string | null;
  context_tokens: number | null;
  measurements: Record<string, Measurement>;
  confidence: number;
  outlier: boolean;
  outlier_reason: string | null;
  notes: string | null;
  gpu_id: string | null;
  model_family: string;
  model_group: string;
  weights: 'ista' | 'unsloth' | 'gyro' | 'other' | 'mixed';
  cpu: string | null;
  ram_gb: number | null;
  ram_type: string | null;
  ram_speed_mts: number | null;
  model_size_gb: number | null;
  quant_bits: number | null;
  residency: Residency;
  residency_evidence: string | null;
  ram_bucket: string;
  config_key: string | null;
}

export interface PriceHistoryPoint {
  source_date: string;
  gpus: Record<
    string,
    { median: number; current_estimate?: number | null; trend_7d_pct?: number | null; n: number; price_type: string }
  >;
}

export interface PricesPayload {
  latest: {
    source: string;
    source_date: string | null;
    fetched_at: string | null;
    marketplace: string;
    currency: string;
    window_days: number;
    price_kind: string;
    attribution: string;
    gpus: Record<string, Price>;
  };
  history: PriceHistoryPoint[];
}

export interface Meta {
  generated_at: string;
  benchmarks_updated_at: string | null;
  prices_updated_at: string | null;
  counts: {
    gpus: number;
    reports: number;
    single_gpu_reports: number;
    outlier_reports?: number;
    priced_gpus: number;
    configs: number;
    normalized_configs: number;
    estimated_configs: number;
    priced_configs: number;
    value_configs?: number;
    normalized_value_configs: number;
    resident_configs: number;
    ram_resident_configs: number;
    low_ram_configs: number;
    oversized_configs: number;
    unknown_residency_configs: number;
  };
  sources: {
    benchmarks: { name: string; url: string };
    prices: {
      name: string;
      url: string;
      methodology: string;
      citation: string;
      marketplace: string;
      kind: string;
      window_days: number;
    };
  };
  models: {
    default: string;
    counts: Record<string, number>;
  };
  weights: {
    default: string;
    counts: Record<string, number>;
  };
  quants: {
    default: string;
    counts: Record<string, number>;
  };
  residency: {
    default: string;
    counts: Record<string, number>;
  };
  methodology: {
    version: string;
    combo_weights: { prefill: number; decode: number };
    recency_half_life_days: number;
    tier_weights: Record<string, number>;
    interpolation: string;
    reference_quant?: string;
    reference_expert_gb?: number;
  };
}
