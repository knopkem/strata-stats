<script lang="ts">
  import { onMount } from 'svelte';
  import { asset } from '$app/paths';
  import Chart from '$lib/Chart.svelte';
  import { caseLabel, isEstimate, num, price, priceDetail, priceEstimateLabel, priceNow, priceTrend, priceTypeLabel, shortDate, speed, trendLabel } from '$lib/format';
  import type {
    Benchmark,
    Config,
    Gpu,
    Measurement,
    Meta,
    PricesPayload,
    Residency
  } from '$lib/types';

  type Tab = 'overview' | 'cards' | 'configs' | 'value' | 'reports' | 'methodology';
  type MetricKey = 'combo' | 'decode' | 'prefill';
  type SortKey =
    | 'name'
    | 'model'
    | 'weights'
    | 'quant'
    | 'regime'
    | 'ram'
    | 'vram'
    | 'decode'
    | 'prefill'
    | 'combo'
    | 'price'
    | 'value';
  type ValueSortKey =
    | 'name'
    | 'weights'
    | 'quant'
    | 'regime'
    | 'ram'
    | 'price'
    | 'n'
    | 'decode'
    | 'prefill'
    | 'combo'
    | 'value';
  type ReportSortKey =
    | 'date'
    | 'gpu'
    | 'model'
    | 'weights'
    | 'quant'
    | 'regime'
    | 'ram'
    | 'engine'
    | 'decode'
    | 'prefill';
  type CardSortKey = 'name' | 'vendor' | 'vram' | 'price' | 'reports' | 'configs' | 'status';

  interface Entry {
    key: string;
    gpu: Gpu;
    config: Config;
  }

  interface RankedEntry {
    entry: Entry;
    count: number;
  }

  interface CardRow {
    gpu: Gpu;
    configs: number;
    classes: string[];
    flashValid: number;
    flashAny: number;
    outliers: number;
    multiGpu: number;
  }

  let loading = true;
  let error = '';
  let gpus: Gpu[] = [];
  let benchmarks: Benchmark[] = [];
  let prices: PricesPayload | null = null;
  let meta: Meta | null = null;

  let activeTab: Tab = 'overview';
  let query = '';
  const modelClasses = [
    'qwen3.8-flash-next',
    'coder-qwen3.8',
    'gyro-s-qwen3.8',
    'gyro-m-qwen3.8'
  ] as const;
  type ModelClass = (typeof modelClasses)[number];
  let modelClass: ModelClass = 'qwen3.8-flash-next';
  let quant = 'all';
  let prefillCase = '4k';
  let residencyFilter: 'valid' | 'all' | Residency = 'valid';
  let ramFilter = 'all';
  let vendor = 'all';
  let category = 'all';
  let valueMetric: MetricKey = 'combo';
  let budget = 0;
  let benchQuery = '';
  let benchTier = 'all';
  let sortKey: SortKey = 'combo';
  let sortDir = -1;
  let valueSortKey: ValueSortKey = 'value';
  let valueSortDir = -1;
  let reportSortKey: ReportSortKey = 'date';
  let reportSortDir = -1;
  let cardSortKey: CardSortKey = 'name';
  let cardSortDir = 1;
  let selectedGpu: Gpu | null = null;
  let selectedConfig: Config | null = null;

  const tabs: Tab[] = ['overview', 'cards', 'configs', 'value', 'reports', 'methodology'];
  const prefillCaseOrder = ['4k', '8k', '16k', '32k', '2k', '128k'];
  const residencyOrder: Residency[] = [
    'resident',
    'ram_resident',
    'low_ram',
    'oversized',
    'unknown'
  ];
  const INK = '#17130e';
  const PAPER = '#d6ccba';
  const MUTED = '#5d5548';
  const ACCENT = '#cf4a1f';
  const BLUE = '#234b91';
  const TEAL = '#14625b';
  const PURPLE = '#65408f';
  const OLIVE = '#536b2b';
  const RED = '#9e2f24';
  const AMBER = '#a65f00';

  onMount(async () => {
    try {
      const names = ['gpus', 'benchmarks', 'prices', 'meta'] as const;
      const responses = await Promise.all(
        names.map((name) => fetch(asset(`data/${name}.json`)))
      );
      for (const response of responses) {
        if (!response.ok) throw new Error(`Could not load ${response.url}`);
      }
      const [gpuData, benchmarkData, priceData, metaData] = await Promise.all(
        responses.map((response) => response.json())
      );
      gpus = gpuData;
      benchmarks = benchmarkData;
      prices = priceData;
      meta = metaData;
    } catch (err) {
      error = err instanceof Error ? err.message : String(err);
    } finally {
      loading = false;
    }
  });

  function selectTab(tab: Tab): void {
    activeTab = tab;
    if (typeof window !== 'undefined') window.scrollTo(0, 0);
  }

  function modelLabel(value: string): string {
    if (value === 'qwen3.8-flash-next') return 'Qwen3.8 Flash';
    if (value === 'coder-qwen3.8') return 'Qwen3.8 Coder (pruned)';
    if (value === 'swift-qwen3.8') return 'Qwen3.8 Swift';
    if (value === 'gyro-s-qwen3.8') return 'Qwen3.8 Gyro-S';
    if (value === 'gyro-m-qwen3.8') return 'Qwen3.8 Gyro-M';
    if (value === 'gyro-qwen3.8') return 'Qwen3.8 Gyro';
    if (value === 'deepseek') return 'DeepSeek';
    if (value === 'inkling') return 'Inkling';
    if (value === 'hy4') return 'Hy4';
    if (value === 'ornith') return 'Ornith';
    if (value === 'unknown') return 'Unknown model';
    return value;
  }

  function residencyLabel(value: string): string {
    if (value === 'resident') return 'VRAM resident';
    if (value === 'ram_resident') return 'RAM resident';
    if (value === 'low_ram') return 'Low-RAM / partial';
    if (value === 'oversized') return 'Oversized (SSD)';
    return 'Unknown residency';
  }

  function rankColor(value: string): string {
    return value === 'resident' ? PAPER : residencyColor(value);
  }

  function residencyColor(value: string): string {
    if (value === 'resident') return INK;
    if (value === 'ram_resident') return BLUE;
    if (value === 'low_ram') return AMBER;
    if (value === 'oversized') return RED;
    return MUTED;
  }

  function seriesColor(entry: Entry): string {
    if (entry.config.residency !== 'ram_resident') {
      return residencyColor(entry.config.residency);
    }
    if (entry.config.ram_bucket === '32GB') return RED;
    if (entry.config.ram_bucket === '64GB') return BLUE;
    if (entry.config.ram_bucket === '96GB') return TEAL;
    if (entry.config.ram_bucket === '128GB') return PURPLE;
    if (entry.config.ram_bucket === '>128GB') return OLIVE;
    return MUTED;
  }

  function residencySymbol(value: string): string {
    if (value === 'resident') return 'circle';
    if (value === 'ram_resident') return 'triangle';
    if (value === 'low_ram') return 'diamond';
    if (value === 'oversized') return 'rect';
    return 'roundRect';
  }

  function seriesKey(entry: Entry): string {
    if (entry.config.residency === 'resident') return 'VRAM';
    const ram = entry.config.ram_bucket ?? 'RAM ?';
    if (entry.config.residency === 'ram_resident') return `RAM ${ram}`;
    return `${residencyLabel(entry.config.residency)} ${ram}`;
  }

  function entryLabel(entry: Entry): string {
    const config = entry.config;
    const ram = config.residency === 'resident' ? 'VRAM' : (config.ram_bucket ?? 'RAM ?');
    const estimated = config.estimated ? ' · est.' : '';
    return `${entry.gpu.name} · ${ram}${estimated}`;
  }

  function estimateLabel(config: Config): string {
    if (!config.estimated) return '';
    const sources = (config.source_quants ?? []).join(' + ');
    return sources
      ? `Estimated at IQ3_S-class from ${sources}`
      : 'Estimated at IQ3_S-class';
  }

  function matchesQuery(gpu: Gpu, needle: string): boolean {
    if (!needle) return true;
    const haystack = [gpu.name, gpu.vendor, gpu.id, ...(gpu.aliases ?? [])]
      .join(' ')
      .toLowerCase();
    return needle
      .toLowerCase()
      .split(/\s+/)
      .filter(Boolean)
      .every((part) => haystack.includes(part));
  }

  function comboValue(entry: Entry): number | null {
    return entry.config.combo?.score ?? null;
  }

  function rawSpeed(entry: Entry): number | null {
    const decode = entry.config.decode;
    const prefill = entry.config.prefill;
    if (!decode || !prefill) return null;
    if (decode.case !== 'short' || prefill.case !== effectivePrefillCase) return null;
    if (decode.median <= 0 || prefill.median <= 0) return null;
    return Math.pow(prefill.median, 0.6) * Math.pow(decode.median, 0.4);
  }

  function speedIndexValue(entry: Entry): number | null {
    const value = rawSpeed(entry);
    if (value == null || !fastestMax) return null;
    return Math.round((value / fastestMax) * 1000) / 10;
  }

  function metricValue(entry: Entry, metric: MetricKey): number | null {
    if (metric === 'combo') return comboValue(entry);
    if (metric === 'decode') return entry.config.decode?.median ?? null;
    return entry.config.prefill?.median ?? null;
  }

  function metricUnit(metric: MetricKey): string {
    return metric === 'combo' ? 'combo pts' : 'tok/s';
  }

  function valuePer1000(entry: Entry, metric: MetricKey): number | null {
    const value = metricValue(entry, metric);
    const euro = priceNow(entry.gpu.price);
    if (value == null || !euro) return null;
    return value / (euro / 1000);
  }

  function valueUnit(metric: MetricKey): string {
    return metric === 'combo' ? 'combo pts / €1k' : 'tok/s / €1k';
  }

  function performanceExplanation(entry: Entry): string {
    const priceEur = priceNow(entry.gpu.price);
    const parts = [
      `Decode ${speed(entry.config.decode?.median)}${entry.config.decode ? ` (${caseLabel(entry.config.decode.case)})` : ''}`,
      `Prefill ${speed(entry.config.prefill?.median)}${entry.config.prefill ? ` (${caseLabel(entry.config.prefill.case)})` : ''}`,
      entry.config.combo
        ? `Combo ${num.format(entry.config.combo.score)}/100 (${entry.config.combo_n} peers; ${num.format(entry.config.combo.weights.prefill * 100)}% prefill / ${num.format(entry.config.combo.weights.decode * 100)}% decode)`
        : 'Combo not defined'
    ];
    if (priceEur) {
      parts.push(
        `GPU price ${priceDetail(entry.gpu.price)}${trendLabel(priceTrend(entry.gpu.price)) ? ` ${trendLabel(priceTrend(entry.gpu.price))}` : ''} (${priceTypeLabel(entry.gpu.price?.price_type)}, n=${entry.gpu.price?.n ?? '—'})`
      );
    } else {
      parts.push('No matched German used price');
    }
    if (entry.config.estimated) {
      parts.push(
        `Estimated from ${entry.config.source_quants?.join(' / ') || entry.config.reference_quant || 'the reference quant'}`
      );
    }
    return parts.join(' · ');
  }

  function fastestExplanation(entry: Entry): string {
    const priceEur = priceNow(entry.gpu.price);
    const index = speedIndexValue(entry);
    const parts = [
      `Decode ${speed(entry.config.decode?.median)}${entry.config.decode ? ` (${caseLabel(entry.config.decode.case)})` : ''}`,
      `Prefill ${speed(entry.config.prefill?.median)}${entry.config.prefill ? ` (${caseLabel(entry.config.prefill.case)})` : ''}`,
      index != null
        ? `Speed index ${num.format(index)}/100 = ${caseLabel(effectivePrefillCase)} prefill^0.6 × short decode^0.4, normalized to the fastest configuration in this slice (60% prefill / 40% decode)`
        : 'Speed index unavailable; needs both decode and prefill'
    ];
    if (priceEur) {
      parts.push(
        `GPU price ${priceDetail(entry.gpu.price)}${trendLabel(priceTrend(entry.gpu.price)) ? ` ${trendLabel(priceTrend(entry.gpu.price))}` : ''} (${priceTypeLabel(entry.gpu.price?.price_type)}, n=${entry.gpu.price?.n ?? '—'})`
      );
    } else {
      parts.push('No matched German used price');
    }
    if (entry.config.estimated) {
      parts.push(
        `Estimated from ${entry.config.source_quants?.join(' / ') || entry.config.reference_quant || 'the reference quant'}`
      );
    }
    return parts.join(' · ');
  }

  function valueExplanation(entry: Entry, metric: MetricKey): string {
    const priceEur = priceNow(entry.gpu.price);
    const metricVal = metricValue(entry, metric);
    const value = valuePer1000(entry, metric);
    const parts = [performanceExplanation(entry)];
    if (value != null && metricVal != null && priceEur) {
      parts.push(
        `Value = ${num.format(metricVal)}${metric === 'combo' ? ' pts' : ' tok/s'} / (${num.format(priceEur)} ${isEstimate(entry.gpu.price) ? 'est.' : 'sold'} / 1000) = ${num.format(value)} ${valueUnit(metric)}`
      );
    }
    return parts.join(' · ');
  }

  function residencyOptionsIn(entries: Entry[]): Residency[] {
    const values = new Set(entries.map((entry) => entry.config.residency));
    return residencyOrder.filter((value) => values.has(value));
  }

  function classQuants(model: string): string[] {
    const quants = new Set<string>();
    for (const gpu of gpus) {
      for (const config of gpu.configs ?? []) {
        if (config.model !== model) continue;
        if (config.quant === 'unknown') continue;
        quants.add(config.quant);
      }
    }
    return [...quants].sort();
  }

  function setModelClass(value: string): void {
    modelClass = value as ModelClass;
    const quants = classQuants(value);
    quant = value === 'qwen3.8-flash-next' ? 'all' : (quants[0] ?? 'all');
    prefillCase = '4k';
    residencyFilter = 'valid';
    ramFilter = 'all';
  }

  function setQuant(value: string): void {
    quant = value;
    if (value !== 'all') prefillCase = '4k';
    const pool =
      value === 'all'
        ? normalizedEntries
        : allEntries.filter((entry) => entry.config.quant === value);
    const regions = residencyOptionsIn(pool);
    if (
      residencyFilter !== 'all' &&
      residencyFilter !== 'valid' &&
      !regions.includes(residencyFilter)
    ) {
      residencyFilter = 'valid';
    }
    ramFilter = 'all';
  }

  function resetFilters(): void {
    query = '';
    modelClass = 'qwen3.8-flash-next';
    quant = 'all';
    prefillCase = '4k';
    residencyFilter = 'valid';
    ramFilter = 'all';
    vendor = 'all';
    category = 'all';
    budget = 0;
    valueMetric = 'combo';
  }

  function arrowFor(active: boolean, direction: number): string {
    return active ? (direction > 0 ? '↑' : '↓') : '';
  }

  function sortBy(key: SortKey): void {
    if (sortKey === key) {
      sortDir *= -1;
    } else {
      sortKey = key;
      sortDir =
        key === 'name' || key === 'model' || key === 'weights' || key === 'quant'
          ? 1
          : key === 'regime' || key === 'ram'
            ? 1
            : -1;
    }
  }

  function sortValueBy(key: ValueSortKey): void {
    if (valueSortKey === key) {
      valueSortDir *= -1;
    } else {
      valueSortKey = key;
      valueSortDir =
        key === 'name' || key === 'weights' || key === 'quant' || key === 'regime' || key === 'ram'
          ? 1
          : -1;
    }
  }

  function sortReportsBy(key: ReportSortKey): void {
    if (reportSortKey === key) {
      reportSortDir *= -1;
    } else {
      reportSortKey = key;
      reportSortDir =
        key === 'gpu' ||
        key === 'model' ||
        key === 'weights' ||
        key === 'quant' ||
        key === 'regime' ||
        key === 'ram' ||
        key === 'engine'
          ? 1
          : -1;
    }
  }

  function sortCardsBy(key: CardSortKey): void {
    if (cardSortKey === key) {
      cardSortDir *= -1;
    } else {
      cardSortKey = key;
      cardSortDir = key === 'price' || key === 'reports' || key === 'configs' ? -1 : 1;
    }
  }

  function cardStatus(row: CardRow): { label: string; tone: string } {
    if (row.flashValid > 0 && row.gpu.price) {
      return { label: 'Flash · charted', tone: 'community' };
    }
    if (row.flashValid > 0) {
      return { label: 'Flash · no price', tone: '' };
    }
    if (row.flashAny > 0) {
      return { label: 'Flash · non-valid', tone: 'ad_hoc' };
    }
    if (row.configs > 0) {
      return { label: 'Other class', tone: 'ad_hoc' };
    }
    if (row.multiGpu > 0) {
      return { label: 'multi-GPU only', tone: 'ad_hoc' };
    }
    if (row.gpu.reports_count > 0) {
      return { label: 'reports only', tone: '' };
    }
    return { label: 'no configs', tone: '' };
  }

  function compareCardRows(
    a: CardRow,
    b: CardRow,
    key: CardSortKey,
    direction: number
  ): number {
    if (key === 'name') return a.gpu.name.localeCompare(b.gpu.name) * direction;
    if (key === 'vendor') return a.gpu.vendor.localeCompare(b.gpu.vendor) * direction;
    if (key === 'vram') return compareNumbers(a.gpu.vram_gb, b.gpu.vram_gb, direction);
    if (key === 'price') {
      return compareNumbers(priceNow(a.gpu.price), priceNow(b.gpu.price), direction);
    }
    if (key === 'reports') return compareNumbers(a.gpu.reports_count, b.gpu.reports_count, direction);
    if (key === 'configs') return compareNumbers(a.configs, b.configs, direction);
    return compareNumbers(a.classes.length, b.classes.length, direction);
  }

  function compareNumbers(
    left: number | null | undefined,
    right: number | null | undefined,
    direction: number
  ): number {
    if (left == null && right == null) return 0;
    if (left == null) return 1;
    if (right == null) return -1;
    return (left - right) * direction;
  }

  function compareValueEntries(
    a: Entry,
    b: Entry,
    key: ValueSortKey,
    direction: number
  ): number {
    if (key === 'name') return a.gpu.name.localeCompare(b.gpu.name) * direction;
    if (key === 'weights') {
      return weightsLabel(a.config.weights).localeCompare(weightsLabel(b.config.weights)) * direction;
    }
    if (key === 'quant') return a.config.quant.localeCompare(b.config.quant) * direction;
    if (key === 'regime') {
      return (
        (residencyOrder.indexOf(a.config.residency) -
          residencyOrder.indexOf(b.config.residency)) *
        direction
      );
    }
    if (key === 'ram') {
      return (a.config.ram_bucket ?? '').localeCompare(b.config.ram_bucket ?? '') * direction;
    }
    if (key === 'price') {
      return compareNumbers(priceNow(a.gpu.price), priceNow(b.gpu.price), direction);
    }
    if (key === 'n') return compareNumbers(a.gpu.price?.n, b.gpu.price?.n, direction);
    if (key === 'decode') {
      return compareNumbers(a.config.decode?.median, b.config.decode?.median, direction);
    }
    if (key === 'prefill') {
      return compareNumbers(a.config.prefill?.median, b.config.prefill?.median, direction);
    }
    if (key === 'combo') return compareNumbers(comboValue(a), comboValue(b), direction);
    return compareNumbers(
      valuePer1000(a, valueMetric),
      valuePer1000(b, valueMetric),
      direction
    );
  }

  function compareReportRows(
    a: Benchmark,
    b: Benchmark,
    key: ReportSortKey,
    direction: number
  ): number {
    if (key === 'date') return (a.reported_at ?? '').localeCompare(b.reported_at ?? '') * direction;
    if (key === 'gpu') return a.gpu_name.localeCompare(b.gpu_name) * direction;
    if (key === 'model') {
      return modelLabel(a.model_family).localeCompare(modelLabel(b.model_family)) * direction;
    }
    if (key === 'weights') {
      return weightsLabel(a.weights).localeCompare(weightsLabel(b.weights)) * direction;
    }
    if (key === 'quant') return (a.quant ?? '').localeCompare(b.quant ?? '') * direction;
    if (key === 'regime') {
      return residencyLabel(a.residency).localeCompare(residencyLabel(b.residency)) * direction;
    }
    if (key === 'ram') return a.ram_bucket.localeCompare(b.ram_bucket) * direction;
    if (key === 'engine') {
      return (a.engine_version ?? '').localeCompare(b.engine_version ?? '') * direction;
    }
    if (key === 'decode') {
      return compareNumbers(benchmarkDecode(a)?.value, benchmarkDecode(b)?.value, direction);
    }
    return compareNumbers(benchmarkPrefill(a)?.value, benchmarkPrefill(b)?.value, direction);
  }

  function openGpu(gpu: Gpu, config: Config | null = null): void {
    selectedGpu = gpu;
    selectedConfig = config;
  }

  function closeGpu(): void {
    selectedGpu = null;
    selectedConfig = null;
  }

  function handleKeydown(event: KeyboardEvent): void {
    if (event.key === 'Escape' && selectedGpu) closeGpu();
  }

  function esc(value: unknown): string {
    return String(value ?? '')
      .replaceAll('&', '&amp;')
      .replaceAll('<', '&lt;')
      .replaceAll('>', '&gt;')
      .replaceAll('"', '&quot;');
  }

  function tooltip(entry: Entry): string {
    const config = entry.config;
    const gpu = entry.gpu;
    const priceValue = gpu.price;
    return `<div style="font-weight:750;font-size:13px;color:#f3efe4;margin-bottom:4px">${esc(
      gpu.name
    )}</div>
    <div style="color:#6b6458;font-size:11px;margin-bottom:7px">${esc(
      modelLabel(config.model)
    )} · ${esc(weightsLabel(config.weights))} · ${esc(config.quant)}${config.estimated ? ' est.' : ''} · ${esc(residencyLabel(config.residency))}${
      config.residency === 'resident' ? '' : ` · ${esc(config.ram_bucket ?? 'RAM ?')}`
    }</div>
    ${
      config.estimated
        ? `<div style="color:#b26a00;font-size:10px;margin-bottom:6px">${esc(estimateLabel(config))}</div>`
        : ''
    }
    <div style="font-size:12px;line-height:1.7;color:#c8d6e4">
      decode <b style="color:#f3efe4">${
        config.decode ? speed(config.decode.median) : '—'
      }</b>${config.decode ? `<span style="color:#6b6458"> · ${caseLabel(config.decode.case)}</span>` : ''}<br/>
      prefill <b style="color:#f3efe4">${
        config.prefill ? speed(config.prefill.median) : '—'
      }</b>${config.prefill ? `<span style="color:#6b6458"> · ${caseLabel(config.prefill.case)}</span>` : ''}<br/>
      combo <b style="color:#e34a1b">${
        config.combo ? num.format(config.combo.score) : 'not enough peers'
      }</b>
      ${config.combo ? `<span style="color:#6b6458"> · ${config.combo_n} comparable configs</span>` : ''}<br/>
      used price <b style="color:#f3efe4">${
        priceValue ? price(priceNow(priceValue)) : 'no data'
      }</b>
      ${priceValue ? `<span style="color:#6b6458"> · n=${priceValue.n} · ${shortDate(priceValue.source_date)}</span>` : ''}
      ${isEstimate(priceValue) ? `<br/><span style="color:#6b6458;font-size:10px">${priceEstimateLabel(priceValue)} · from ${price(priceValue?.median)} sold${trendLabel(priceTrend(priceValue)) ? ` · ${trendLabel(priceTrend(priceValue))}` : ''}</span>` : ''}
    </div>`;
  }

  function valueTooltip(entry: Entry): string {
    const priceEur = priceNow(entry.gpu.price);
    const metricVal = metricValue(entry, valueMetric);
    const value = valuePer1000(entry, valueMetric);
    const base = tooltip(entry);
    if (value == null || metricVal == null || !priceEur) {
      return `${base}<div style="margin-top:7px;padding-top:7px;border-top:1px solid #3a342b;font-size:11px;color:#b26a00">value unavailable</div>`;
    }
    return `${base}<div style="margin-top:7px;padding-top:7px;border-top:1px solid #3a342b;font-size:11px;color:#c8d6e4">
      value <b style="color:#f3efe4">${num.format(value)}</b> ${valueUnit(valueMetric)}<br/>
      <span style="color:#6b6458">${num.format(metricVal)}${valueMetric === 'combo' ? ' pts' : ' tok/s'} / (${num.format(priceEur)} ${isEstimate(entry.gpu.price) ? 'est.' : 'sold'} / 1000)</span>
    </div>`;
  }

  function seriesGroups(entries: Entry[]): [string, Entry[]][] {
    const groups = new Map<string, Entry[]>();
    for (const entry of entries) {
      const key = seriesKey(entry);
      groups.set(key, [...(groups.get(key) ?? []), entry]);
    }
    return [...groups.entries()].sort(([a], [b]) => a.localeCompare(b));
  }

  $: allEntries = gpus.flatMap((gpu) =>
    (gpu.configs ?? [])
      .filter((config) => config.model === modelClass)
      .map((config) => ({
        key: `${gpu.id}|${config.key}`,
        gpu,
        config
      }))
  );

  $: normalizedEntries = gpus.flatMap((gpu) =>
    (gpu.normalized_configs ?? [])
      .filter((config) => config.model === modelClass)
      .map((config) => ({
        key: `${gpu.id}|${config.key}`,
        gpu,
        config
      }))
  );

  $: quantOptions = allEntries.length ? quantOptionsFor(modelClass) : [];
  $: prefillCaseOptions = [
    ...new Set(
      normalizedEntries
        .map((entry) => entry.config.prefill?.case)
        .filter((value): value is string => Boolean(value))
    )
  ].sort(
    (left, right) => prefillCaseOrder.indexOf(left) - prefillCaseOrder.indexOf(right)
  );
  $: effectivePrefillCase = prefillCaseOptions.includes(prefillCase)
    ? prefillCase
    : (prefillCaseOptions[0] ?? '4k');
  $: prefillCaseCounts = Object.fromEntries(
    prefillCaseOptions.map((caseName) => [
      caseName,
      normalizedEntries.filter((entry) => entry.config.prefill?.case === caseName).length
    ])
  ) as Record<string, number>;
  $: activeEntries =
    quant === 'all'
      ? normalizedEntries.filter(
          (entry) =>
            !entry.config.prefill ||
            entry.config.prefill.case === effectivePrefillCase
        )
      : allEntries.filter((entry) => entry.config.quant === quant);
  $: residencyOptions = residencyOptionsIn(activeEntries);
  $: ramOptions = [
    ...new Set(
      activeEntries
        .map((entry) => entry.config.ram_bucket)
        .filter((value): value is string => Boolean(value))
    )
  ].sort();

  $: filteredEntries = activeEntries.filter((entry) => {
    if (residencyFilter === 'valid') {
      if (!['resident', 'ram_resident'].includes(entry.config.residency)) return false;
    } else if (
      residencyFilter !== 'all' &&
      entry.config.residency !== residencyFilter
    ) {
      return false;
    }
    if (ramFilter !== 'all' && entry.config.ram_bucket !== ramFilter) return false;
    if (vendor !== 'all' && entry.gpu.vendor !== vendor) return false;
    if (category !== 'all' && entry.gpu.category !== category) return false;
    return matchesQuery(entry.gpu, query);
  });

  $: chartEntries = filteredEntries.filter(
    (entry) =>
      entry.config.decode?.case === 'short' &&
      entry.config.prefill?.case === effectivePrefillCase
  );
  $: pricedEntries = filteredEntries.filter(
    (entry) =>
      entry.gpu.price &&
      metricValue(entry, valueMetric) != null &&
      (!budget || (priceNow(entry.gpu.price) ?? Infinity) <= budget)
  );
  $: pricedCount = filteredEntries.filter((entry) => entry.gpu.price).length;
  $: uniqueGpuCount = new Set(filteredEntries.map((entry) => entry.gpu.id)).size;
  $: residencyCounts = Object.fromEntries(
    residencyOrder
      .map((value) => {
        const count = filteredEntries.filter((e) => e.config.residency === value).length;
        return [value, count] as const;
      })
      .filter(([, count]) => count > 0)
  ) as Record<string, number>;

  $: bestValue = viewSortedBestValue(filteredEntries, valueMetric, budget);
  $: bestValueSamples = bestValue.reduce((sum, row) => sum + row.count, 0);
  $: valueRows = [...pricedEntries].sort((a, b) =>
    compareValueEntries(a, b, valueSortKey, valueSortDir)
  );
  $: comboEntries = filteredEntries.filter((entry) => comboValue(entry) != null);
  $: fastestEntries = filteredEntries.filter((entry) => rawSpeed(entry) != null);
  $: fastestMax = fastestEntries.reduce(
    (maximum, entry) => Math.max(maximum, rawSpeed(entry) ?? 0),
    0
  );
  $: fastest = groupedFastest(fastestEntries);
  $: fastestSamples = fastest.reduce((sum, row) => sum + row.count, 0);
  $: comboChartHeight = `${Math.max(470, comboEntries.length * 24 + 70)}px`;

  $: tableRows = [...filteredEntries].sort((a, b) => {
    let left: number | string = 0;
    let right: number | string = 0;
    if (sortKey === 'name') {
      left = a.gpu.name;
      right = b.gpu.name;
    } else if (sortKey === 'model') {
      left = modelLabel(a.config.model);
      right = modelLabel(b.config.model);
    } else if (sortKey === 'weights') {
      left = weightsLabel(a.config.weights);
      right = weightsLabel(b.config.weights);
    } else if (sortKey === 'quant') {
      left = a.config.quant;
      right = b.config.quant;
    } else if (sortKey === 'regime') {
      left = a.config.residency;
      right = b.config.residency;
    } else if (sortKey === 'ram') {
      left = a.config.ram_bucket ?? '';
      right = b.config.ram_bucket ?? '';
    } else if (sortKey === 'vram') {
      left = a.gpu.vram_gb ?? -1;
      right = b.gpu.vram_gb ?? -1;
    } else if (sortKey === 'decode') {
      left = a.config.decode?.median ?? -1;
      right = b.config.decode?.median ?? -1;
    } else if (sortKey === 'prefill') {
      left = a.config.prefill?.median ?? -1;
      right = b.config.prefill?.median ?? -1;
    } else if (sortKey === 'combo') {
      left = comboValue(a) ?? -1;
      right = comboValue(b) ?? -1;
    } else if (sortKey === 'price') {
      left = priceNow(a.gpu.price) ?? Infinity;
      right = priceNow(b.gpu.price) ?? Infinity;
    } else {
      left = valuePer1000(a, valueMetric) ?? -1;
      right = valuePer1000(b, valueMetric) ?? -1;
    }
    if (typeof left === 'string' || typeof right === 'string') {
      return String(left).localeCompare(String(right)) * sortDir;
    }
    return (left - right) * sortDir;
  });

  $: filteredReportRows = benchmarks.filter((row) => {
    if (benchTier !== 'all' && row.tier !== benchTier) return false;
    if (!benchQuery) return true;
    const haystack = [
      row.title,
      row.gpu_name,
      row.model_family,
      row.quant,
      row.residency,
      row.ram_gb,
      row.engine_version
    ]
      .filter(Boolean)
      .join(' ')
      .toLowerCase();
    return benchQuery
      .toLowerCase()
      .split(/\s+/)
      .filter(Boolean)
      .every((part) => haystack.includes(part));
  });

  $: benchmarkRows = [...filteredReportRows].sort((a, b) =>
    compareReportRows(a, b, reportSortKey, reportSortDir)
  );

  $: cardRows = gpus.map((gpu) => {
    const reports = benchmarks.filter(
      (row) => row.gpu_id === gpu.id || row.gpu_key === gpu.id
    );
    const flashConfigs = gpu.configs.filter(
      (config) => config.model === 'qwen3.8-flash-next'
    );
    return {
      gpu,
      configs: gpu.configs.length,
      classes: [...new Set(gpu.configs.map((config) => config.model))],
      flashValid: flashConfigs.filter((config) =>
        ['resident', 'ram_resident'].includes(config.residency)
      ).length,
      flashAny: flashConfigs.length,
      outliers: reports.filter((row) => row.outlier).length,
      multiGpu: reports.filter((row) => row.gpu_count > 1).length
    };
  });

  $: filteredCards = cardRows
    .filter((row) => {
      if (vendor !== 'all' && row.gpu.vendor !== vendor) return false;
      if (category !== 'all' && row.gpu.category !== category) return false;
      return matchesQuery(row.gpu, query);
    })
    .sort((a, b) => compareCardRows(a, b, cardSortKey, cardSortDir));

  $: selectedReports = selectedGpu
    ? benchmarks.filter(
        (row) =>
          row.gpu_id === selectedGpu?.id ||
          (row.gpu_key != null && row.gpu_key === selectedGpu?.id)
      )
    : [];

  $: selectedOutliers = selectedReports.filter((row) => row.outlier);
  $: drawerConfig = selectedGpu
    ? (selectedConfig ??
      selectedGpu.normalized_configs?.[0] ??
      selectedGpu.configs[0] ??
      null)
    : null;
  $: drawerEntry =
    selectedGpu && drawerConfig
      ? {
          key: `${selectedGpu.id}|${drawerConfig.key}`,
          gpu: selectedGpu,
          config: drawerConfig
        }
      : null;

  $: performanceOption = makePerformanceOption(chartEntries);
  $: barOption = makeBarOption(chartEntries);
  $: valueOption = makeValueOption(pricedEntries, valueMetric);

  function quantOptionsFor(model: string): string[] {
    const counts = new Map<string, number>();
    for (const entry of allEntries) {
      if (entry.config.model !== model) continue;
      if (entry.config.quant === 'unknown') continue;
      counts.set(entry.config.quant, (counts.get(entry.config.quant) ?? 0) + 1);
    }
    return [...counts.entries()]
      .sort((a, b) => b[1] - a[1])
      .map(([value]) => value);
  }

  function classLabel(value: string): string {
    if (value === 'qwen3.8-flash-next') return 'Qwen3.8 Flash';
    if (value === 'coder-qwen3.8') return 'Qwen3.8 Coder';
    if (value === 'gyro-s-qwen3.8') return 'Qwen3.8 Gyro-S';
    if (value === 'gyro-m-qwen3.8') return 'Qwen3.8 Gyro-M';
    return value;
  }

  function weightsLabel(value: string): string {
    if (value === 'ista') return 'ISTA-DASLab';
    if (value === 'unsloth') return 'Unsloth';
    if (value === 'mixed') return 'ISTA + Unsloth';
    if (value === 'gyro') return 'AgentionAI';
    return 'Other weights';
  }

  function viewSortedBestValue(
    entries: Entry[],
    metric: MetricKey,
    cap: number
  ): RankedEntry[] {
    const groups = new Map<string, Entry[]>();
    for (const entry of entries) {
      if (valuePer1000(entry, metric) == null) continue;
      if (cap && (priceNow(entry.gpu.price) ?? Infinity) > cap) continue;
      groups.set(entry.gpu.id, [...(groups.get(entry.gpu.id) ?? []), entry]);
    }
    return [...groups.values()]
      .map((group) => {
        const best = group.reduce((current, candidate) =>
          (valuePer1000(candidate, metric) ?? 0) > (valuePer1000(current, metric) ?? 0)
            ? candidate
            : current
        );
        return { entry: best, count: group.length };
      })
      .sort(
        (a, b) =>
          (valuePer1000(b.entry, metric) ?? 0) - (valuePer1000(a.entry, metric) ?? 0)
      );
  }

  function groupedFastest(entries: Entry[]): RankedEntry[] {
    const groups = new Map<string, Entry[]>();
    for (const entry of entries) {
      if (rawSpeed(entry) == null) continue;
      groups.set(entry.gpu.id, [...(groups.get(entry.gpu.id) ?? []), entry]);
    }
    return [...groups.values()]
      .map((group) => {
        const best = group.reduce((current, candidate) =>
          (rawSpeed(candidate) ?? 0) > (rawSpeed(current) ?? 0) ? candidate : current
        );
        return { entry: best, count: group.length };
      })
      .sort((a, b) => (rawSpeed(b.entry) ?? 0) - (rawSpeed(a.entry) ?? 0));
  }

  function makePerformanceOption(entries: Entry[]) {
    const groups = seriesGroups(entries);
    const top = new Set(
      [...entries]
        .sort((a, b) => (comboValue(b) ?? 0) - (comboValue(a) ?? 0))
        .slice(0, 6)
        .map((entry) => entry.key)
    );
    return {
      backgroundColor: 'transparent',
      textStyle: { fontFamily: 'IBM Plex Mono, SFMono-Regular, Menlo, monospace' },
      animationDuration: 450,
      grid: { left: 60, right: 26, top: 30, bottom: 54 },
      legend: {
        top: 0,
        textStyle: { color: '#5d5548', fontSize: 10 },
        icon: 'circle',
        itemWidth: 9,
        itemHeight: 9
      },
      tooltip: {
        trigger: 'item',
        confine: true,
        backgroundColor: '#17130e',
        borderColor: '#17130e',
        borderWidth: 1,
        padding: 12,
        formatter: (params: any) => (params?.data?.entry ? tooltip(params.data.entry) : '')
      },
      xAxis: {
        type: 'log',
        name: 'Prefill tok/s',
        nameLocation: 'middle',
        nameGap: 34,
        nameTextStyle: { color: '#5d5548', fontSize: 11 },
        axisLine: { lineStyle: { color: '#17130e' } },
        axisLabel: {
          color: '#5d5548',
          fontSize: 10,
          formatter: (value: number) => (value >= 1000 ? `${num.format(value / 1000)}k` : `${value}`)
        },
        splitLine: { lineStyle: { color: 'rgba(21, 19, 15, 0.12)' } }
      },
      yAxis: {
        type: 'log',
        name: 'Decode tok/s',
        nameLocation: 'middle',
        nameGap: 42,
        nameTextStyle: { color: '#5d5548', fontSize: 11 },
        axisLine: { lineStyle: { color: '#17130e' } },
        axisLabel: {
          color: '#5d5548',
          fontSize: 10,
          formatter: (value: number) => (value >= 1000 ? `${num.format(value / 1000)}k` : `${value}`)
        },
        splitLine: { lineStyle: { color: 'rgba(21, 19, 15, 0.12)' } }
      },
      series: groups.map(([name, items]) => ({
        name,
        type: 'scatter',
        symbol: residencySymbol(items[0].config.residency),
        symbolSize: 11,
        itemStyle: { color: seriesColor(items[0]) },
        emphasis: { scale: 1.8, itemStyle: { borderColor: '#17130e', borderWidth: 1 } },
        labelLayout: { hideOverlap: true },
        data: items.map((entry) => ({
          value: [entry.config.prefill!.median, entry.config.decode!.median],
          entry,
          itemStyle: entry.config.estimated
            ? {
                color: 'transparent',
                borderColor: seriesColor(entry),
                borderWidth: 2,
                opacity: 0.85
              }
            : undefined,
          label: {
            show: top.has(entry.key),
            formatter: entry.gpu.name,
            position: 'top',
            color: '#5d5548',
            fontSize: 10
          }
        }))
      }))
    };
  }

  function makeBarOption(entries: Entry[]) {
    const top = [...entries]
      .filter((entry) => comboValue(entry) != null)
      .sort((a, b) => (comboValue(b) ?? 0) - (comboValue(a) ?? 0))
      .slice(0, 15);
    return {
      backgroundColor: 'transparent',
      textStyle: { fontFamily: 'IBM Plex Mono, SFMono-Regular, Menlo, monospace' },
      animationDuration: 450,
      grid: { left: 220, right: 30, top: 12, bottom: 30 },
      tooltip: {
        trigger: 'item',
        confine: true,
        backgroundColor: '#17130e',
        borderColor: '#17130e',
        borderWidth: 1,
        padding: 12,
        formatter: (params: any) => (params?.data?.entry ? tooltip(params.data.entry) : '')
      },
      xAxis: {
        type: 'value',
        min: 0,
        max: 100,
        name: 'combo index',
        nameTextStyle: { color: '#5d5548', fontSize: 10 },
        axisLine: { show: false },
        axisTick: { show: false },
        axisLabel: { color: '#5d5548', fontSize: 10 },
        splitLine: { lineStyle: { color: 'rgba(21, 19, 15, 0.12)' } }
      },
      yAxis: {
        type: 'category',
        inverse: true,
        data: top.map(entryLabel),
        axisLine: { show: false },
        axisTick: { show: false },
        axisLabel: { color: '#5d5548', fontSize: 10, width: 205, interval: 0, overflow: 'truncate' }
      },
      series: [
        {
          type: 'bar',
          barMaxWidth: 16,
          data: top.map((entry) => ({
            value: comboValue(entry) ?? 0,
            entry,
            itemStyle: {
              color: seriesColor(entry),
              opacity: entry.config.estimated ? 0.55 : 1,
              borderColor: entry.config.estimated ? '#17130e' : 'transparent',
              borderWidth: entry.config.estimated ? 1 : 0,
              borderRadius: [0, 4, 4, 0]
            }
          })),
          label: {
            show: true,
            position: 'right',
            color: '#5d5548',
            fontSize: 10,
            formatter: (params: any) => num.format(params.value)
          }
        }
      ]
    };
  }

  function makeValueOption(entries: Entry[], metric: MetricKey) {
    const groups = seriesGroups(entries);
    const series: any[] = [];
    for (const [name, items] of groups) {
      const color = seriesColor(items[0]);
      series.push({
        name,
        type: 'scatter',
        symbol: residencySymbol(items[0].config.residency),
        symbolSize: 12,
        itemStyle: { color },
        emphasis: { scale: 1.8, itemStyle: { borderColor: '#17130e', borderWidth: 1 } },
        data: items.map((entry) => ({
          value: [priceNow(entry.gpu.price), metricValue(entry, metric)],
          entry,
          itemStyle: entry.config.estimated
            ? {
                color: 'transparent',
                borderColor: color,
                borderWidth: 2,
                opacity: 0.85
              }
            : undefined
        }))
      });
      const frontier: { entry: Entry; value: number }[] = [];
      let best = -Infinity;
      for (const entry of [...items].sort(
        (a, b) => (priceNow(a.gpu.price) ?? 0) - (priceNow(b.gpu.price) ?? 0)
      )) {
        const value = metricValue(entry, metric);
        if (value == null) continue;
        if (value > best) {
          best = value;
          frontier.push({ entry, value });
        }
      }
      if (frontier.length > 1) {
        series.push({
          name: `${name} frontier`,
          type: 'line',
          step: 'end',
          symbol: 'none',
          silent: true,
          lineStyle: { color, width: 1.3, type: 'dashed', opacity: 0.75 },
          data: frontier.map((point) => [priceNow(point.entry.gpu.price), point.value])
        });
      }
    }
    return {
      backgroundColor: 'transparent',
      textStyle: { fontFamily: 'IBM Plex Mono, SFMono-Regular, Menlo, monospace' },
      animationDuration: 450,
      grid: { left: 60, right: 26, top: 30, bottom: 54 },
      legend: {
        top: 0,
        textStyle: { color: '#5d5548', fontSize: 10 },
        icon: 'circle',
        itemWidth: 9,
        itemHeight: 9,
        data: groups.map(([name]) => name)
      },
      tooltip: {
        trigger: 'item',
        confine: true,
        backgroundColor: '#17130e',
        borderColor: '#17130e',
        borderWidth: 1,
        padding: 12,
        formatter: (params: any) => (params?.data?.entry ? valueTooltip(params.data.entry) : '')
      },
      xAxis: {
        type: 'value',
        name: 'GPU price · current est. (€)',
        nameLocation: 'middle',
        nameGap: 34,
        nameTextStyle: { color: '#5d5548', fontSize: 11 },
        axisLine: { lineStyle: { color: '#17130e' } },
        axisLabel: {
          color: '#5d5548',
          fontSize: 10,
          formatter: (value: number) =>
            value >= 1000 ? `€${num.format(value / 1000)}k` : `€${value}`
        },
        splitLine: { lineStyle: { color: 'rgba(21, 19, 15, 0.12)' } }
      },
      yAxis: {
        type: 'value',
        name: metric === 'combo' ? 'combo index' : `${metric} tok/s`,
        nameLocation: 'middle',
        nameGap: 40,
        nameTextStyle: { color: '#5d5548', fontSize: 11 },
        axisLine: { lineStyle: { color: '#17130e' } },
        axisLabel: { color: '#5d5548', fontSize: 10 },
        splitLine: { lineStyle: { color: 'rgba(21, 19, 15, 0.12)' } }
      },
      series
    };
  }

  function priceHistoryOption(gpu: Gpu) {
    const points =
      prices?.history
        .map((snapshot) => ({
          date: snapshot.source_date,
          median: snapshot.gpus[gpu.id]?.median,
          estimate: snapshot.gpus[gpu.id]?.current_estimate ?? null
        }))
        .filter((point) => point.median != null) ?? [];
    if (points.length < 2) return null;
    const hasEstimate = points.some((point) => point.estimate != null);
    return {
      backgroundColor: 'transparent',
      textStyle: { fontFamily: 'IBM Plex Mono, SFMono-Regular, Menlo, monospace' },
      grid: { left: 52, right: 20, top: 18, bottom: 36 },
      tooltip: {
        trigger: 'axis',
        backgroundColor: '#17130e',
        borderColor: '#17130e',
        borderWidth: 1,
        textStyle: { color: '#d6ccba', fontSize: 11 },
        formatter: (params: any) => {
          const rows = (Array.isArray(params) ? params : [params])
            .map((item: any) => `${item.marker} ${item.seriesName}: <b>${price(item.value)}</b>`)
            .join('<br/>');
          return `${params[0]?.axisValue}<br/>${rows}`;
        }
      },
      xAxis: {
        type: 'category',
        data: points.map((point) => shortDate(point.date)),
        axisLine: { lineStyle: { color: '#17130e' } },
        axisLabel: { color: '#5d5548', fontSize: 9 }
      },
      yAxis: {
        type: 'value',
        axisLine: { show: false },
        axisLabel: {
          color: '#5d5548',
          fontSize: 10,
          formatter: (value: number) => `€${num.format(value)}`
        },
        splitLine: { lineStyle: { color: 'rgba(21, 19, 15, 0.12)' } }
      },
      series: [
        {
          name: 'sold (30d)',
          type: 'line',
          data: points.map((point) => point.median),
          smooth: true,
          symbolSize: 6,
          lineStyle: { color: '#cf4a1f', width: 2 },
          itemStyle: { color: '#cf4a1f' },
          areaStyle: { color: 'rgba(207, 74, 31, 0.12)' }
        },
        ...(hasEstimate
          ? [
              {
                name: 'current est.',
                type: 'line',
                data: points.map((point) => point.estimate),
                smooth: true,
                symbolSize: 5,
                lineStyle: { color: '#2f6f8f', width: 1.6, type: 'dashed' },
                itemStyle: { color: '#2f6f8f' }
              }
            ]
          : [])
      ]
    };
  }

  function benchmarkMetric(row: Benchmark, keys: string[]): Measurement | null {
    for (const key of keys) {
      const value = row.measurements?.[key];
      if (value) return value;
    }
    return null;
  }

  function benchmarkDecode(row: Benchmark): Measurement | null {
    return benchmarkMetric(row, [
      'decode_short',
      'decode_4k',
      'decode_16k',
      'decode_8k',
      'decode_32k',
      'decode_128k',
      'decode_custom'
    ]);
  }

  function measurementSpeed(measurement: Measurement | null): string {
    if (!measurement) return '—';
    if (
      measurement.n &&
      measurement.n > 1 &&
      measurement.minimum != null &&
      measurement.maximum != null &&
      measurement.maximum > measurement.minimum
    ) {
      return `${speed(measurement.value)} (${num.format(measurement.minimum)}–${num.format(measurement.maximum)})`;
    }
    return speed(measurement.value);
  }

  function benchmarkPrefill(row: Benchmark): Measurement | null {
    return benchmarkMetric(row, [
      'prefill_4k',
      'prefill_8k',
      'prefill_16k',
      'prefill_32k',
      'prefill_2k'
    ]);
  }

  function currentPriceDate(): string {
    return prices?.latest?.source_date ?? meta?.prices_updated_at ?? '';
  }

  function currentBenchmarkDate(): string {
    return meta?.benchmarks_updated_at ?? '';
  }

  function countLabel(value: string): string {
    return `${value} ${value === '1' ? 'config' : 'configs'}`;
  }
</script>

<svelte:head>
  <title>Strata GPU Stats — performance meets the German used market</title>
  <meta
    name="description"
    content="Configuration-level Strata benchmarks joined with completed German used-GPU prices from eBay.de."
  />
</svelte:head>

<svelte:window on:keydown={handleKeydown} />

<header class="header">
  <div class="header-inner">
    <div class="brand">
      <div class="brand-mark">S/S</div>
      <div class="brand-text">
        <div class="brand-title">Strata / GPU Stats</div>
        <div class="brand-sub">Performance × German used market</div>
      </div>
    </div>

    <nav class="nav" aria-label="Sections">
      {#each tabs as tab}
        <button class:active={activeTab === tab} on:click={() => selectTab(tab)}>
          {tab === 'configs' ? 'Configurations' : tab === 'reports' ? 'Reports' : tab[0].toUpperCase() + tab.slice(1)}
        </button>
      {/each}
    </nav>

    <div class="header-spacer"></div>
    <div class="header-actions">
      <a
        class="github-link"
        href="https://github.com/knopkem/strata-stats"
        target="_blank"
        rel="noreferrer"
        aria-label="View source on GitHub"
        title="View source on GitHub"
      >
        <svg viewBox="0 0 16 16" width="18" height="18" aria-hidden="true" focusable="false">
          <path
            fill="currentColor"
            d="M8 0C3.58 0 0 3.58 0 8c0 3.54 2.29 6.53 5.47 7.59.4.07.55-.17.55-.38 0-.19-.01-.82-.01-1.49-2.01.37-2.53-.49-2.69-.94-.09-.23-.48-.94-.82-1.13-.28-.15-.68-.52-.01-.53.63-.01 1.08.58 1.23.82.72 1.21 1.87.87 2.33.66.07-.52.28-.87.51-1.07-1.78-.2-3.64-.89-3.64-3.95 0-.87.31-1.59.82-2.15-.08-.2-.36-1.02.08-2.12 0 0 .67-.21 2.2.82.64-.18 1.32-.27 2-.27.68 0 1.36.09 2 .27 1.53-1.04 2.2-.82 2.2-.82.44 1.1.16 1.92.08 2.12.51.56.82 1.27.82 2.15 0 3.07-1.87 3.75-3.65 3.95.29.25.54.73.54 1.48 0 1.07-.01 1.93-.01 2.2 0 .21.15.46.55.38A8.013 8.013 0 0 0 16 8c0-4.42-3.58-8-8-8Z"
          />
        </svg>
      </a>
      <div class="search">
        <span class="search-icon">⌕</span>
        <input
          type="search"
          placeholder="Search GPU, alias, vendor…"
          aria-label="Search GPUs"
          bind:value={query}
        />
      </div>
    </div>
  </div>
</header>

<main class="shell">
  {#if loading}
    <div class="loading">
      <div>
        <div class="spinner"></div>
        Loading configuration-level data…
      </div>
    </div>
  {:else if error}
    <div class="error">
      <div>
        <strong>Could not load the data.</strong>
        <p>{error}</p>
        <p class="muted">Run <span class="mono">uv run strata-stats export</span> and reload.</p>
      </div>
    </div>
  {:else}
    {#if activeTab === 'overview'}
    <section class="hero">
      <div>
        <div class="eyebrow">Unofficial · configuration index</div>
        <h1>Strata performance<br />meets the German<br /><span>used market.</span></h1>
        <p>
          Configuration-level benchmarks separated by model, quantization, memory residency, and
          system RAM — joined with completed eBay.de sold prices. VRAM- and RAM-resident runs stay
          apart; estimated points are marked.
        </p>
        <div class="badges">
          <span class="badge accent">Germany · eBay.de sold prices</span>
          <span class="badge green">Regime separated</span>
          <span class="badge">Estimated points flagged</span>
          <span class="badge">Last report <strong>{shortDate(currentBenchmarkDate())}</strong></span>
        </div>
      </div>

      <div class="freshness">
        <div class="freshness-head">
          <span>Vol. {meta?.methodology?.version ?? '0.4'} / live index</span>
          <span>{shortDate(currentPriceDate())}</span>
        </div>
        <div class="freshness-row">
          <span>Prices</span>
          <strong>eBay.de sold · 30 days ending {shortDate(currentPriceDate())} · value on recent sold median</strong>
        </div>
        <div class="freshness-row">
          <span>Value coverage</span>
          <strong>
            {meta?.counts?.priced_gpus ?? 0} GPUs · {meta?.counts?.value_configs ?? 0} measured /
            {meta?.counts?.normalized_value_configs ?? 0} normalized
          </strong>
        </div>
        <div class="freshness-row">
          <span>Configurations</span>
          <strong>
            {meta?.counts?.configs ?? 0} measured · {meta?.counts?.normalized_configs ?? 0} normalized
            · {meta?.counts?.reports ?? 0} reports
          </strong>
        </div>
        <div class="freshness-row">
          <span>Default view</span>
          <strong>Qwen3.8 Flash · all cards · valid</strong>
        </div>
      </div>
    </section>
    {/if}

    {#if activeTab !== 'reports' && activeTab !== 'methodology' && activeTab !== 'cards'}
      <div class="toolbar">
        <span class="toolbar-label">Class</span>
        <select
          class="select"
          value={modelClass}
          on:change={(event) => setModelClass(event.currentTarget.value)}
          aria-label="Model class"
        >
          {#each modelClasses as option}
            <option value={option}>{classLabel(option)}</option>
          {/each}
        </select>

        <span class="toolbar-label">Quant</span>
        <select
          class="select"
          value={quant}
          on:change={(event) => setQuant(event.currentTarget.value)}
          title="All cards are normalized to the IQ3_S-class expert footprint; choose a quant for measured-only data"
        >
          {#if modelClass === 'qwen3.8-flash-next'}
            <option value="all">All cards · IQ3_S-class</option>
          {/if}
          {#each quantOptions as option}
            <option value={option}>{option}</option>
          {/each}
        </select>

        {#if quant === 'all' && prefillCaseOptions.length}
          <span class="toolbar-label">Context</span>
          <select
            class="select"
            value={effectivePrefillCase}
            on:change={(event) => (prefillCase = event.currentTarget.value)}
            aria-label="Prefill context"
            title="Compare cards at the same measured prefill context"
          >
            {#each prefillCaseOptions as option}
              <option value={option}>{caseLabel(option)} prefill · {prefillCaseCounts[option] ?? 0}</option>
            {/each}
          </select>
        {/if}

        <span class="toolbar-label">Residency</span>
        <select
          class="select"
          bind:value={residencyFilter}
          aria-label="Memory residency"
        >
          <option value="valid">Valid (VRAM + RAM)</option>
          <option value="all">All classes</option>
          {#each residencyOptions as option}
            <option value={option}>{residencyLabel(option)}</option>
          {/each}
        </select>

        <span class="toolbar-label">RAM</span>
        <select class="select" bind:value={ramFilter} aria-label="System RAM class">
          <option value="all">All RAM classes</option>
          {#each ramOptions as option}
            <option value={option}>{option}</option>
          {/each}
        </select>

        <span class="toolbar-label">Vendor</span>
        <div class="chip-row">
          <button class:active={vendor === 'all'} class="chip" on:click={() => (vendor = 'all')}>All</button>
          {#each [...new Set(gpus.map((gpu) => gpu.vendor))].sort() as item}
            <button class:active={vendor === item} class="chip" on:click={() => (vendor = item)}>{item}</button>
          {/each}
        </div>

        <select class="select" bind:value={category} aria-label="Category">
          <option value="all">All categories</option>
          <option value="discrete">Desktop</option>
          <option value="datacenter">Datacenter</option>
          <option value="mobile">Mobile</option>
          <option value="integrated">Integrated</option>
        </select>

        <button class="chip" on:click={resetFilters}>Reset</button>
        <span class="badge">{filteredEntries.length} configs · {uniqueGpuCount} GPUs</span>
      </div>

      <div class="note" style="margin-bottom:14px">
        <strong>{classLabel(modelClass)} · {quant === 'all' ? 'all cards' : quant}</strong> ·
        {residencyFilter === 'valid'
          ? 'valid configs only (VRAM resident + RAM resident)'
          : residencyFilter === 'all'
            ? 'all residency classes, shown as separate series'
            : residencyLabel(residencyFilter)}.
        {#if quant === 'all'}
          Each card is normalized to the IQ3_S-class expert footprint (50 GB). ISTA-DASLab and Unsloth
          weights are merged by expert size. Hollow points are estimated from the available quants;
          switch to a specific quant for measured-only data.
        {:else}
          Measured-only data for {quant}; cards without that quant are hidden.
        {/if}
        {#if residencyFilter === 'valid'}
          Low-RAM/partial and oversized configurations are hidden. Choose “All classes” to inspect them.
        {/if}
        {#if residencyFilter === 'all' && filteredEntries.length > 0 && !residencyCounts.resident}
          No VRAM-resident configs exist for this class/quant.
        {/if}
      </div>
    {/if}

    {#if activeTab === 'overview'}
      <section class="kpis">
        <div class="kpi">
          <div class="kpi-label">Configurations</div>
          <div class="kpi-value">{filteredEntries.length}</div>
          <div class="kpi-note">{uniqueGpuCount} GPUs in this slice</div>
        </div>
        <div class="kpi">
          <div class="kpi-label">Priced configs</div>
          <div class="kpi-value">{pricedCount}</div>
          <div class="kpi-note">{pricedEntries.length} with {valueMetric} in this slice</div>
        </div>
        <div class="kpi" title={bestValue[0] ? valueExplanation(bestValue[0].entry, valueMetric) : ''}>
          <div class="kpi-label">Best value</div>
          <div class="kpi-value small">{bestValue[0]?.entry.gpu.name ?? '—'}</div>
          <div class="kpi-note">
            {bestValue[0] && valuePer1000(bestValue[0].entry, valueMetric) != null
              ? `${num.format(valuePer1000(bestValue[0].entry, valueMetric)!)} ${valueUnit(valueMetric)}`
              : 'no value data'}
          </div>
        </div>
        <div class="kpi">
          <div class="kpi-label">Fastest GPU</div>
          <div class="kpi-value small">{fastest[0]?.entry.gpu.name ?? '—'}</div>
          <div class="kpi-note">
            {fastest[0]
              ? `${speed(fastest[0].entry.config.decode?.median)} decode · ${speed(fastest[0].entry.config.prefill?.median)} prefill`
              : 'no complete speed data'}
          </div>
        </div>
      </section>

      <div class="grid two">
        <section class="panel">
          <div class="panel-head">
            <div>
              <h2 class="panel-title">Best value by GPU</h2>
              <p class="panel-sub">Only GPUs with a matched used price and a {valueMetric === 'combo' ? 'combo' : valueMetric} score can appear: {bestValue.length} of {uniqueGpuCount} GPUs qualify. The Fastest GPUs list includes unpriced cards. {bestValueSamples} priced configs; best configuration per GPU. Scroll.</p>
            </div>
            <span class="badge green">eBay.de</span>
          </div>
          <div class="panel-body">
            {#if bestValue.length}
              <div class="list list-scroll">
                {#each bestValue as row, index}
                  <button class="rank-row" title={valueExplanation(row.entry, valueMetric)} on:click={() => openGpu(row.entry.gpu, row.entry.config)}>
                    <span class="rank-index">{index + 1}</span>
                    <span class="rank-main">
                      <span class="rank-name">{row.entry.gpu.name}</span>
                      <span class="rank-meta">
                        {residencyLabel(row.entry.config.residency)}
                        {row.entry.config.ram_bucket ? ` · ${row.entry.config.ram_bucket}` : ''}
                        · {priceDetail(row.entry.gpu.price)} · n={row.entry.gpu.price?.n ?? '—'}
                        · {row.entry.config.quant}{row.entry.config.estimated ? ' est.' : ''}
                        {#if row.count > 1} · best of {row.count} configs{/if}
                      </span>
                    </span>
                    <span class="rank-value">
                      <strong>{valuePer1000(row.entry, valueMetric) != null ? num.format(valuePer1000(row.entry, valueMetric)!) : '—'}</strong>
                      <span>{valueUnit(valueMetric)}</span>
                    </span>
                  </button>
                {/each}
              </div>
            {:else}
              <div class="note">No priced configurations in this slice. Try another quant or residency class.</div>
            {/if}
          </div>
        </section>

        <section class="panel">
          <div class="panel-head">
            <div>
              <h2 class="panel-title">Fastest GPUs</h2>
              <p class="panel-sub">Ranked by a raw speed index: <code>prefill^0.6 × decode^0.4</code>, using <strong>short decode and {caseLabel(effectivePrefillCase)} prefill</strong> only, scaled so the fastest card in this slice is 100. This uses no cross-group combo percentiles and never mixes prefill contexts. The default valid slice excludes low-RAM and oversized runs; select All classes to include them. Estimated points are marked. {fastest.length} GPUs · {fastestSamples} configurations; best configuration per GPU. Price is not required here. Scroll.</p>
            </div>
            <span class="badge accent">60% prefill / 40% decode</span>
          </div>
          <div class="panel-body">
            {#if fastest.length}
              <div class="list list-scroll">
                {#each fastest as row, index}
                  <button class="rank-row" title={fastestExplanation(row.entry)} on:click={() => openGpu(row.entry.gpu, row.entry.config)}>
                    <span class="rank-index">{index + 1}</span>
                    <span class="rank-main">
                      <span class="rank-name">{row.entry.gpu.name}</span>
                      <span class="rank-meta">
                        {residencyLabel(row.entry.config.residency)}
                        {row.entry.config.ram_bucket ? ` · ${row.entry.config.ram_bucket}` : ''}
                        · decode {speed(row.entry.config.decode?.median)}
                        · prefill {speed(row.entry.config.prefill?.median)}
                        · {row.entry.config.quant}{row.entry.config.estimated ? ' est.' : ''}
                        {#if row.count > 1} · best of {row.count} configs{/if}
                      </span>
                    </span>
                    <span class="rank-value">
                      <strong>{speedIndexValue(row.entry) != null ? num.format(speedIndexValue(row.entry)!) : '—'}</strong>
                      <span>/ 100 speed</span>
                    </span>
                  </button>
                {/each}
              </div>
            {:else}
              <div class="note">No configuration has both decode and prefill speed in this slice.</div>
            {/if}
          </div>
        </section>
      </div>

      <div class="grid two" style="margin-top:16px">
        <section class="panel">
          <div class="panel-head">
            <div>
              <h2 class="panel-title">Residency coverage</h2>
              <p class="panel-sub">The same GPU can appear in more than one class when reports differ.</p>
            </div>
          </div>
          <div class="panel-body">
            <div class="list">
              {#each Object.entries(residencyCounts) as [key, count]}
                <div class="rank-row" style="cursor:default">
                  <span class="rank-index" style={`color:${rankColor(key)}`}>●</span>
                  <span class="rank-main">
                    <span class="rank-name">{residencyLabel(key)}</span>
                    <span class="rank-meta">{countLabel(String(count))} in this slice</span>
                  </span>
                  <span class="rank-value"><strong>{count}</strong></span>
                </div>
              {/each}
            </div>
          </div>
        </section>

        <section class="panel">
          <div class="panel-head">
            <div>
              <h2 class="panel-title">What the memory regime means</h2>
              <p class="panel-sub">Read this before comparing a 16 GB card with a 24/48 GB card.</p>
            </div>
          </div>
          <div class="panel-body note" style="margin:14px 18px 18px">
            <strong>VRAM resident</strong> means model, KV, and expert cache fit in VRAM; decode is GPU-bound.
            <strong>RAM resident</strong> means the documented expert footprint fits in system RAM with the
            documented headroom; this is valid and system-level. <strong>Low-RAM/partial</strong> means it
            fits RAM+VRAM but some experts may come from disk. <strong>Oversized</strong> means it does not fit;
            the model must stream from SSD. A 16 GB RX 6800 XT with 64 GB RAM running Qwen3.8 IQ3_S or
            Unsloth UD-IQ3_XXS is RAM resident; UD-IQ4_XS is low-RAM, and UD-Q4_K_XL is oversized.
          </div>
        </section>
      </div>

      <section class="panel" style="margin-top:16px">
        <div class="panel-head">
          <div>
            <h2 class="panel-title">Performance map</h2>
            <p class="panel-sub">Each point is a configuration. Hover for model, quant, regime, RAM, and price.</p>
          </div>
          <span class="badge">{chartEntries.length} configs with decode + prefill</span>
        </div>
        <div class="chart-wrap">
          {#if chartEntries.length}
            <Chart option={performanceOption} height="450px" label="Configuration performance map" onSelect={(payload) => openGpu(payload.gpu, payload.config)} />
          {:else}
            <div class="note" style="margin:14px 8px">No configurations with both decode and prefill in this slice.</div>
          {/if}
        </div>
      </section>
    {:else if activeTab === 'cards'}
      <section class="panel">
        <div class="panel-head">
          <div>
            <h2 class="panel-title">GPU directory</h2>
            <p class="panel-sub">
              Every card in the registry. Main charts require a single-GPU Qwen3.8 Flash
              configuration with valid residency; value lists also require a matched used price.
              The Classes and Status columns show why a card is outside that default slice.
            </p>
          </div>
          <span class="badge">{filteredCards.length} cards</span>
        </div>
        <div class="panel-body" style="padding-top:0">
          <div class="note" style="margin:0 0 12px">
            <strong>multi-GPU only</strong> means the card has benchmark reports but no single-GPU
            configuration. <strong>Other class</strong> means its configs are Coder, Gyro, Inkling,
            or unknown-model data. <strong>Flash · non-valid</strong> means low-RAM or oversized
            configs. None of these are silently mixed into the default single-GPU Flash charts.
          </div>
        </div>
        <div class="table-wrap">
          <table class="table">
            <thead>
              <tr>
                <th class:sorted={cardSortKey === 'name'} on:click={() => sortCardsBy('name')}>GPU<span class="arrow">{arrowFor(cardSortKey === 'name', cardSortDir)}</span></th>
                <th class:sorted={cardSortKey === 'vendor'} on:click={() => sortCardsBy('vendor')}>Vendor<span class="arrow">{arrowFor(cardSortKey === 'vendor', cardSortDir)}</span></th>
                <th class="num" class:sorted={cardSortKey === 'vram'} on:click={() => sortCardsBy('vram')}>VRAM<span class="arrow">{arrowFor(cardSortKey === 'vram', cardSortDir)}</span></th>
                <th class="num" class:sorted={cardSortKey === 'price'} on:click={() => sortCardsBy('price')}>Price<span class="arrow">{arrowFor(cardSortKey === 'price', cardSortDir)}</span></th>
                <th class="num" class:sorted={cardSortKey === 'reports'} on:click={() => sortCardsBy('reports')}>Reports<span class="arrow">{arrowFor(cardSortKey === 'reports', cardSortDir)}</span></th>
                <th class="num" class:sorted={cardSortKey === 'configs'} on:click={() => sortCardsBy('configs')}>Configs<span class="arrow">{arrowFor(cardSortKey === 'configs', cardSortDir)}</span></th>
                <th class:sorted={cardSortKey === 'status'} on:click={() => sortCardsBy('status')}>Classes<span class="arrow">{arrowFor(cardSortKey === 'status', cardSortDir)}</span></th>
                <th>Status</th>
              </tr>
            </thead>
            <tbody>
              {#each filteredCards as row}
                {@const status = cardStatus(row)}
                <tr on:click={() => openGpu(row.gpu, row.gpu.normalized_configs?.[0] ?? row.gpu.configs[0] ?? null)} on:keydown={(event) => event.key === 'Enter' && openGpu(row.gpu, row.gpu.normalized_configs?.[0] ?? row.gpu.configs[0] ?? null)} tabindex="0">
                  <td class="name">{row.gpu.name}</td>
                  <td class="small">{row.gpu.vendor}</td>
                  <td class="num">{row.gpu.vram_gb ? `${row.gpu.vram_gb} GB` : '—'}</td>
                  <td class="num" title={row.gpu.price ? priceDetail(row.gpu.price) : ''}>{row.gpu.price ? price(priceNow(row.gpu.price)) : '—'}</td>
                  <td class="num">
                    {row.gpu.reports_count}
                    {#if row.multiGpu}<span class="muted small"> · {row.multiGpu} multi</span>{/if}
                  </td>
                  <td class="num">{row.configs}</td>
                  <td class="small">
                    {row.classes.length ? row.classes.map((value) => modelLabel(value)).join(' · ') : '—'}
                  </td>
                  <td>
                    <span class="tag {status.tone}">{status.label}</span>
                    {#if row.outliers}<span class="tag outlier" style="margin-left:4px">{row.outliers} outlier</span>{/if}
                  </td>
                </tr>
              {/each}
            </tbody>
          </table>
        </div>
      </section>
    {:else if activeTab === 'configs'}
      <div class="grid two">
        <section class="panel">
          <div class="panel-head">
            <div>
              <h2 class="panel-title">Decode vs prefill</h2>
              <p class="panel-sub">Log axes. Series are memory regimes; point labels are the top combos.</p>
            </div>
            <span class="badge">{residencyFilter === 'all' ? 'Separate regime series' : residencyFilter === 'valid' ? 'Valid configs' : residencyLabel(residencyFilter)}</span>
          </div>
          <div class="chart-wrap">
            {#if chartEntries.length}
              <Chart option={performanceOption} height="470px" label="Configuration performance map" onSelect={(payload) => openGpu(payload.gpu, payload.config)} />
            {:else}
              <div class="note" style="margin:14px 8px">No configurations with both decode and prefill in this slice.</div>
            {/if}
          </div>
        </section>

        <section class="panel">
          <div class="panel-head">
            <div>
              <h2 class="panel-title">Combo index</h2>
              <p class="panel-sub">Percentile ranks within the same class, quant, residency, and RAM group. The all-cards group merges weights by expert size. All {comboEntries.length} samples are shown; scroll the chart.</p>
            </div>
            <span class="badge">0–100 relative</span>
          </div>
          <div class="chart-wrap">
            {#if comboEntries.length}
              <div class="chart-scroll">
                <Chart option={barOption} height={comboChartHeight} label="Configuration combo leaderboard" onSelect={(payload) => openGpu(payload.gpu, payload.config)} />
              </div>
            {:else}
              <div class="note" style="margin:14px 8px">No configuration has at least two comparable peers; combo is not defined.</div>
            {/if}
          </div>
        </section>
      </div>

      <section class="panel" style="margin-top:16px">
        <div class="panel-head">
          <div>
            <h2 class="panel-title">Configuration table</h2>
            <p class="panel-sub">One row per GPU/config. {meta?.counts?.outlier_reports ?? 0} outlier report(s) excluded from aggregation. Missing a card? See the <button class="inline-link" on:click={() => selectTab('cards')}>Cards directory</button>. Click a header to sort; click a row for sources.</p>
          </div>
          <span class="badge">{tableRows.length} rows</span>
        </div>
        <div class="table-wrap">
          {#if tableRows.length}
          <table class="table">
            <thead>
              <tr>
                <th class:sorted={sortKey === 'name'} on:click={() => sortBy('name')}>GPU<span class="arrow">{arrowFor(sortKey === 'name', sortDir)}</span></th>
                <th class:sorted={sortKey === 'weights'} on:click={() => sortBy('weights')}>Weights<span class="arrow">{arrowFor(sortKey === 'weights', sortDir)}</span></th>
                <th class:sorted={sortKey === 'quant'} on:click={() => sortBy('quant')}>Quant<span class="arrow">{arrowFor(sortKey === 'quant', sortDir)}</span></th>
                <th class:sorted={sortKey === 'regime'} on:click={() => sortBy('regime')}>Residency<span class="arrow">{arrowFor(sortKey === 'regime', sortDir)}</span></th>
                <th class:sorted={sortKey === 'ram'} on:click={() => sortBy('ram')}>RAM<span class="arrow">{arrowFor(sortKey === 'ram', sortDir)}</span></th>
                <th class:sorted={sortKey === 'vram'} on:click={() => sortBy('vram')}>VRAM<span class="arrow">{arrowFor(sortKey === 'vram', sortDir)}</span></th>
                <th class:sorted={sortKey === 'decode'} on:click={() => sortBy('decode')}>Decode<span class="arrow">{arrowFor(sortKey === 'decode', sortDir)}</span></th>
                <th class:sorted={sortKey === 'prefill'} on:click={() => sortBy('prefill')}>Prefill<span class="arrow">{arrowFor(sortKey === 'prefill', sortDir)}</span></th>
                <th class:sorted={sortKey === 'combo'} on:click={() => sortBy('combo')}>Combo<span class="arrow">{arrowFor(sortKey === 'combo', sortDir)}</span></th>
                <th class:sorted={sortKey === 'price'} on:click={() => sortBy('price')}>GPU price<span class="arrow">{arrowFor(sortKey === 'price', sortDir)}</span></th>
                <th class:sorted={sortKey === 'value'} on:click={() => sortBy('value')}>Value<span class="arrow">{arrowFor(sortKey === 'value', sortDir)}</span></th>
              </tr>
            </thead>
            <tbody>
              {#each tableRows as entry}
                <tr on:click={() => openGpu(entry.gpu, entry.config)} on:keydown={(event) => event.key === 'Enter' && openGpu(entry.gpu, entry.config)} tabindex="0">
                  <td class="name">{entry.gpu.name}</td>
                  <td class="small">{weightsLabel(entry.config.weights)}</td>
                  <td class="small">
                    {entry.config.quant}
                    {#if entry.config.estimated}<span class="tag" style="margin-left:5px">est.</span>{/if}
                  </td>
                  <td><span class="tag" style={`border-color:${residencyColor(entry.config.residency)}55;color:${residencyColor(entry.config.residency)}`}>{residencyLabel(entry.config.residency)}</span></td>
                  <td class="small">{entry.config.ram_bucket ?? '—'}</td>
                  <td class="num">{entry.gpu.vram_gb ? `${entry.gpu.vram_gb} GB` : '—'}</td>
                  <td class="num">
                    {entry.config.decode ? speed(entry.config.decode.median) : '—'}
                    {#if entry.config.decode}<span class="muted small"> · {caseLabel(entry.config.decode.case)}</span>{/if}
                  </td>
                  <td class="num">
                    {entry.config.prefill ? speed(entry.config.prefill.median) : '—'}
                    {#if entry.config.prefill}<span class="muted small"> · {caseLabel(entry.config.prefill.case)}</span>{/if}
                  </td>
                  <td class="num">{comboValue(entry) != null ? num.format(comboValue(entry)!) : '—'}</td>
                  <td class="num" title={entry.gpu.price ? priceDetail(entry.gpu.price) : ''}>{entry.gpu.price ? price(priceNow(entry.gpu.price)) : '—'}</td>
                  <td class="num value-hint" title={valueExplanation(entry, valueMetric)}>{valuePer1000(entry, valueMetric) != null ? num.format(valuePer1000(entry, valueMetric)!) : '—'}</td>
                </tr>
              {/each}
            </tbody>
          </table>
          {:else}
            <div class="note" style="margin:14px 18px">No configurations in this slice.</div>
          {/if}
        </div>
      </section>
    {:else if activeTab === 'value'}
      <div class="toolbar">
        <span class="toolbar-label">Metric</span>
        <div class="segmented">
          <button class:active={valueMetric === 'combo'} on:click={() => (valueMetric = 'combo')}>Combo</button>
          <button class:active={valueMetric === 'decode'} on:click={() => (valueMetric = 'decode')}>Decode</button>
          <button class:active={valueMetric === 'prefill'} on:click={() => (valueMetric = 'prefill')}>Prefill</button>
        </div>
        <span class="toolbar-label">Budget</span>
        <select class="select" bind:value={budget} aria-label="Budget">
          <option value={0}>No limit</option>
          <option value={500}>≤ €500</option>
          <option value={750}>≤ €750</option>
          <option value={1000}>≤ €1,000</option>
          <option value={1500}>≤ €1,500</option>
          <option value={2000}>≤ €2,000</option>
          <option value={3000}>≤ €3,000</option>
          <option value={5000}>≤ €5,000</option>
        </select>
        <span class="badge green">Germany · sold · GPU-only price</span>
      </div>

      <section class="panel">
        <div class="panel-head">
          <div>
            <h2 class="panel-title">Price / performance</h2>
            <p class="panel-sub">
              {valueMetric === 'combo' ? 'Combo index' : `${valueMetric} speed`} vs GPU price.
              Pareto lines are computed separately within each memory regime/RAM series.
            </p>
          </div>
          <span class="badge">Data ending {shortDate(currentPriceDate())}</span>
        </div>
        <div class="chart-wrap">
          {#if pricedEntries.length}
            <Chart option={valueOption} height="520px" label="Configuration price performance" onSelect={(payload) => openGpu(payload.gpu, payload.config)} />
          {:else}
            <div class="note" style="margin:14px 8px">No priced configurations with this metric in the slice.</div>
          {/if}
        </div>
        <div class="panel-body" style="padding-top:0">
          <div class="price-note">
            <strong>{pricedEntries.length} priced configs</strong>
            <span>·</span>
            <span>GPU-only price; system RAM is not included in the price.</span>
            <span>·</span>
            <a href={meta?.sources?.prices?.methodology ?? 'https://hwindex.de/methodik.html'} target="_blank" rel="noreferrer">HWIndex methodology</a>
          </div>
        </div>
      </section>

      <div class="grid two" style="margin-top:16px">
        <section class="panel">
          <div class="panel-head">
            <div>
              <h2 class="panel-title">Best value by GPU</h2>
              <p class="panel-sub">Only GPUs with a matched used price and a {valueMetric === 'combo' ? 'combo' : valueMetric} score can appear: {bestValue.length} of {uniqueGpuCount} GPUs qualify. The Fastest GPUs list includes unpriced cards. {bestValueSamples} priced configs; best configuration per GPU. Scroll.</p>
            </div>
          </div>
          <div class="panel-body">
            <div class="list list-scroll">
              {#each bestValue as row, index}
                <button class="rank-row" title={valueExplanation(row.entry, valueMetric)} on:click={() => openGpu(row.entry.gpu, row.entry.config)}>
                  <span class="rank-index">{index + 1}</span>
                  <span class="rank-main">
                    <span class="rank-name">{row.entry.gpu.name}</span>
                    <span class="rank-meta">
                      {residencyLabel(row.entry.config.residency)}
                      {row.entry.config.ram_bucket ? ` · ${row.entry.config.ram_bucket}` : ''}
                      · {priceDetail(row.entry.gpu.price)} · {row.entry.config.quant}
                      {row.entry.config.estimated ? ' est.' : ''}
                      {#if row.count > 1} · best of {row.count} configs{/if}
                    </span>
                  </span>
                  <span class="rank-value">
                    <strong>{valuePer1000(row.entry, valueMetric) != null ? num.format(valuePer1000(row.entry, valueMetric)!) : '—'}</strong>
                    <span>{valueUnit(valueMetric)}</span>
                  </span>
                </button>
              {/each}
            </div>
          </div>
        </section>

        <section class="panel">
          <div class="panel-head">
            <div>
              <h2 class="panel-title">Regime coverage</h2>
              <p class="panel-sub">Do not compare across series; each has its own Pareto line.</p>
            </div>
          </div>
          <div class="panel-body">
            <div class="list">
              {#each Object.entries(residencyCounts) as [key, count]}
                <div class="rank-row" style="cursor:default">
                  <span class="rank-index" style={`color:${rankColor(key)}`}>●</span>
                  <span class="rank-main">
                    <span class="rank-name">{residencyLabel(key)}</span>
                    <span class="rank-meta">{countLabel(String(count))} with this residency in the slice</span>
                  </span>
                  <span class="rank-value"><strong>{count}</strong></span>
                </div>
              {/each}
            </div>
          </div>
        </section>
      </div>

      <section class="panel" style="margin-top:16px">
        <div class="panel-head">
          <div>
            <h2 class="panel-title">Priced configurations</h2>
            <p class="panel-sub">One row per GPU/config. Click a header to sort; open a row for source reports and price samples.</p>
          </div>
          <span class="badge">{pricedEntries.length} rows</span>
        </div>
        <div class="table-wrap">
          <table class="table">
            <thead>
              <tr>
                <th class:sorted={valueSortKey === 'name'} on:click={() => sortValueBy('name')}>GPU<span class="arrow">{arrowFor(valueSortKey === 'name', valueSortDir)}</span></th>
                <th class:sorted={valueSortKey === 'weights'} on:click={() => sortValueBy('weights')}>Weights<span class="arrow">{arrowFor(valueSortKey === 'weights', valueSortDir)}</span></th>
                <th class:sorted={valueSortKey === 'quant'} on:click={() => sortValueBy('quant')}>Quant<span class="arrow">{arrowFor(valueSortKey === 'quant', valueSortDir)}</span></th>
                <th class:sorted={valueSortKey === 'regime'} on:click={() => sortValueBy('regime')}>Residency<span class="arrow">{arrowFor(valueSortKey === 'regime', valueSortDir)}</span></th>
                <th class:sorted={valueSortKey === 'ram'} on:click={() => sortValueBy('ram')}>RAM<span class="arrow">{arrowFor(valueSortKey === 'ram', valueSortDir)}</span></th>
                <th class="num" class:sorted={valueSortKey === 'price'} on:click={() => sortValueBy('price')}>GPU price<span class="arrow">{arrowFor(valueSortKey === 'price', valueSortDir)}</span></th>
                <th class="num" class:sorted={valueSortKey === 'n'} on:click={() => sortValueBy('n')}>n<span class="arrow">{arrowFor(valueSortKey === 'n', valueSortDir)}</span></th>
                <th class="num" class:sorted={valueSortKey === 'decode'} on:click={() => sortValueBy('decode')}>Decode<span class="arrow">{arrowFor(valueSortKey === 'decode', valueSortDir)}</span></th>
                <th class="num" class:sorted={valueSortKey === 'prefill'} on:click={() => sortValueBy('prefill')}>Prefill<span class="arrow">{arrowFor(valueSortKey === 'prefill', valueSortDir)}</span></th>
                <th class="num" class:sorted={valueSortKey === 'combo'} on:click={() => sortValueBy('combo')}>Combo<span class="arrow">{arrowFor(valueSortKey === 'combo', valueSortDir)}</span></th>
                <th class="num" class:sorted={valueSortKey === 'value'} on:click={() => sortValueBy('value')}>Value<span class="arrow">{arrowFor(valueSortKey === 'value', valueSortDir)}</span></th>
              </tr>
            </thead>
            <tbody>
              {#each valueRows as entry}
                <tr on:click={() => openGpu(entry.gpu, entry.config)} on:keydown={(event) => event.key === 'Enter' && openGpu(entry.gpu, entry.config)} tabindex="0">
                  <td class="name">{entry.gpu.name}</td>
                  <td class="small">{weightsLabel(entry.config.weights)}</td>
                  <td class="small">
                    {entry.config.quant}
                    {#if entry.config.estimated}<span class="tag" style="margin-left:5px">est.</span>{/if}
                  </td>
                  <td class="small">{residencyLabel(entry.config.residency)}</td>
                  <td class="small">{entry.config.ram_bucket ?? '—'}</td>
                  <td class="num" title={entry.gpu.price ? priceDetail(entry.gpu.price) : ''}>{price(priceNow(entry.gpu.price))}</td>
                  <td class="num muted">{entry.gpu.price?.n ?? '—'}</td>
                  <td class="num">
                    {entry.config.decode ? speed(entry.config.decode.median) : '—'}
                    {#if entry.config.decode}<span class="muted small"> · {caseLabel(entry.config.decode.case)}</span>{/if}
                  </td>
                  <td class="num">
                    {entry.config.prefill ? speed(entry.config.prefill.median) : '—'}
                    {#if entry.config.prefill}<span class="muted small"> · {caseLabel(entry.config.prefill.case)}</span>{/if}
                  </td>
                  <td class="num">{comboValue(entry) != null ? num.format(comboValue(entry)!) : '—'}</td>
                  <td class="num value-hint" title={valueExplanation(entry, valueMetric)}>{valuePer1000(entry, valueMetric) != null ? num.format(valuePer1000(entry, valueMetric)!) : '—'}</td>
                </tr>
              {/each}
            </tbody>
          </table>
        </div>
      </section>
    {:else if activeTab === 'reports'}
      <div class="toolbar">
        <span class="toolbar-label">Tier</span>
        <div class="segmented">
          <button class:active={benchTier === 'all'} on:click={() => (benchTier = 'all')}>All</button>
          <button class:active={benchTier === 'standard'} on:click={() => (benchTier = 'standard')}>Standard</button>
          <button class:active={benchTier === 'community'} on:click={() => (benchTier = 'community')}>Community</button>
          <button class:active={benchTier === 'ad_hoc'} on:click={() => (benchTier = 'ad_hoc')}>Ad hoc</button>
        </div>
        <div class="search" style="min-width:280px">
          <span class="search-icon">⌕</span>
          <input type="search" placeholder="Filter reports, model, quant, RAM…" bind:value={benchQuery} />
        </div>
        <span class="badge">{benchmarkRows.length} reports</span>
      </div>

      <section class="panel">
        <div class="panel-head">
          <div>
            <h2 class="panel-title">Source reports</h2>
            <p class="panel-sub">Every row links to the original report. Click a header to sort; headline measurements are as reported. Outlier rows are excluded from configuration charts.</p>
          </div>
        </div>
        <div class="table-wrap">
          <table class="table">
            <thead>
              <tr>
                <th class:sorted={reportSortKey === 'date'} on:click={() => sortReportsBy('date')}>Date<span class="arrow">{arrowFor(reportSortKey === 'date', reportSortDir)}</span></th>
                <th class:sorted={reportSortKey === 'gpu'} on:click={() => sortReportsBy('gpu')}>GPU<span class="arrow">{arrowFor(reportSortKey === 'gpu', reportSortDir)}</span></th>
                <th class:sorted={reportSortKey === 'model'} on:click={() => sortReportsBy('model')}>Model<span class="arrow">{arrowFor(reportSortKey === 'model', reportSortDir)}</span></th>
                <th class:sorted={reportSortKey === 'weights'} on:click={() => sortReportsBy('weights')}>Weights<span class="arrow">{arrowFor(reportSortKey === 'weights', reportSortDir)}</span></th>
                <th class:sorted={reportSortKey === 'quant'} on:click={() => sortReportsBy('quant')}>Quant<span class="arrow">{arrowFor(reportSortKey === 'quant', reportSortDir)}</span></th>
                <th class:sorted={reportSortKey === 'regime'} on:click={() => sortReportsBy('regime')}>Residency<span class="arrow">{arrowFor(reportSortKey === 'regime', reportSortDir)}</span></th>
                <th class:sorted={reportSortKey === 'ram'} on:click={() => sortReportsBy('ram')}>RAM<span class="arrow">{arrowFor(reportSortKey === 'ram', reportSortDir)}</span></th>
                <th class:sorted={reportSortKey === 'engine'} on:click={() => sortReportsBy('engine')}>Engine<span class="arrow">{arrowFor(reportSortKey === 'engine', reportSortDir)}</span></th>
                <th class="num" class:sorted={reportSortKey === 'decode'} on:click={() => sortReportsBy('decode')}>Decode<span class="arrow">{arrowFor(reportSortKey === 'decode', reportSortDir)}</span></th>
                <th class="num" class:sorted={reportSortKey === 'prefill'} on:click={() => sortReportsBy('prefill')}>Prefill<span class="arrow">{arrowFor(reportSortKey === 'prefill', reportSortDir)}</span></th>
                <th>Source</th>
              </tr>
            </thead>
            <tbody>
              {#each benchmarkRows as row}
                <tr class:outlier-row={row.outlier} title={row.outlier_reason ?? ''}>
                  <td class="muted small">{shortDate(row.reported_at)}</td>
                  <td>
                    <span class="name">{row.gpu_name}</span>
                    {#if row.gpu_count > 1}<span class="tag" style="margin-left:6px">{row.gpu_count}×</span>{/if}
                    {#if row.outlier}<span class="tag outlier" style="margin-left:6px">outlier</span>{/if}
                  </td>
                  <td class="small">{modelLabel(row.model_family)}</td>
                  <td class="small">{weightsLabel(row.weights)}</td>
                  <td class="small">{row.quant ?? '—'}</td>
                  <td class="small">{residencyLabel(row.residency)}</td>
                  <td class="small">{row.ram_bucket}</td>
                  <td class="mono small">{row.engine_version ?? '—'}</td>
                  <td class="num">{measurementSpeed(benchmarkDecode(row))}</td>
                  <td class="num">{measurementSpeed(benchmarkPrefill(row))}</td>
                  <td><a href={row.source_url} target="_blank" rel="noreferrer" class="small">Open ↗</a></td>
                </tr>
              {/each}
            </tbody>
          </table>
        </div>
      </section>
    {:else}
      <div class="method">
        <h1 class="method-title">Methodology</h1>
        <p>
          This site is an independent, static view of public Strata community reports and German
          used-GPU prices. It is not affiliated with Strata or HWIndex.
        </p>

        <div class="callout">
          <strong>v0.3 — configuration-level and fit-aware.</strong> A GPU is not the unit. The unit is a
          configuration: GPU set, VRAM, model, quant, context, memory residency, and system RAM.
          There is no median across quants or across VRAM/RAM regimes.
        </div>

        <h2>Why</h2>
        <p>
          A 16 GB card cannot hold Qwen3.8-Flash-Next in VRAM, but it can hold the model in
          <strong>system RAM</strong>. That is a valid, system-level result; decode is limited by
          DDR4/DDR5 bandwidth and the CPU, not necessarily by SSD reads. The invalid case is when the
          chosen quant does not fit RAM+VRAM at all and the engine must stream experts from the SSD.
        </p>
        <p>
          The fit check uses the model sizes and headroom published in Strata's
          <a href="https://github.com/Niko1221/Strata/blob/main/docs/MODELS.md" target="_blank" rel="noreferrer">MODELS.md</a>
          and <a href="https://github.com/Niko1221/Strata/blob/main/docs/QUANTS.md" target="_blank" rel="noreferrer">QUANTS.md</a>.
          ISTA-DASLab IQ3_S has a 54.8 GB payload and ~50 GB of experts; with the documented ~10 GB
          headroom it fits in 64 GB RAM. Unsloth UD-IQ3_XXS has ~46.8 GB of experts and 16 GB headroom,
          so it also fits 64 GB; UD-IQ4_XS needs ~72 GB and is low-RAM on 64 GB, while UD-Q4_K_XL is
          oversized. The n-gram/PLE table can be memory-mapped by design and is not counted as expert spill.
        </p>

        <h2>Residency classes</h2>
        <ul>
          <li><strong>VRAM resident</strong> — model + KV + expert cache fit in VRAM; decode is GPU-bound.</li>
          <li><strong>RAM resident</strong> — documented expert footprint fits in system RAM with headroom; valid, system-level.</li>
          <li><strong>Low-RAM/partial</strong> — fits RAM+VRAM but some experts may be read from disk; slower and variable.</li>
          <li><strong>Oversized</strong> — does not fit RAM+VRAM; experts must stream from SSD. Not a full-speed result.</li>
          <li><strong>Unknown</strong> — insufficient model/RAM/VRAM data.</li>
        </ul>
        <p>
          Residency is inferred from the official model-size table (with a parsed model size as fallback for
          unknown models), VRAM/RAM capacity, and explicit report wording. It is a classification, not a
          measurement; the evidence string is kept with every observation.
        </p>

        <h2>Which class is charted</h2>
        <p>
          The <strong>Class</strong> selector exposes Qwen3.8 Flash, Coder, Gyro-S, and Gyro-M. Swift is
          an ISTA-DASLab fine-tune and is merged into Flash. Coder, Gyro-S, and Gyro-M are pruned
          low-memory editions with a single quantization each, so they are shown as measured class views
          rather than normalized into Flash.
        </p>
        <p>
          ISTA-DASLab and Unsloth weights share the Flash all-cards view. At the same expert footprint
          their performance is treated as comparable; Unsloth quants are larger because they preserve
          more precision, so they land at larger sizes instead of forming a separate performance regime.
        </p>

        <h2>Aggregation</h2>
        <p>
          Exact reports are grouped by <code>(GPU, model, weights source, quant, residency, RAM class)</code>.
          Each group gets a recency-weighted median with tier weights and outlier removal. The combo index
          is computed only inside a group, and only when at least two comparable configurations exist.
          A single report gets raw decode/prefill but no relative combo. The normalized all-cards group
          merges the two weights sources by expert size.
        </p>
        <p>
          <strong>Fastest GPUs</strong> does not use the combo index. It ranks only configurations that
          have both <strong>short decode and the selected prefill context</strong> by a raw speed index
          <code>&lt;context&gt; prefill^0.6 × short decode^0.4</code>, normalized so the fastest card in
          the current slice is 100. The 60% prefill / 40% decode weighting matches the combo weights, but
          the raw speed index is comparable across residency and RAM groups because it does not use
          within-group percentiles and never mixes contexts. The Context selector offers 4K by default
          and 8K/16K/32K/128K where measured.
        </p>
        <p>
          A decode-only probe is flagged as an outlier and excluded from configuration aggregation when it
          is at least 1.6× faster than the median of complete same-GPU, model, quant, residency, RAM, and
          engine-version reports on the same decode case, or when the report notes identify a vision-encoder
          or microbenchmark probe. This catches secondary experiments such as vision A/B probes without
          discarding legitimate decode-only reports that have no complete peer. Flagged reports remain
          visible in the Reports tab with an outlier badge.
        </p>
        <p>
          The default view is <strong>Qwen3.8 Flash · all cards · valid</strong>: VRAM-resident and
          RAM-resident series are shown separately; low-RAM and oversized configurations are hidden until
          you choose “All classes”. Change the class, quant, residency, or RAM filter to inspect a
          different configuration.
        </p>

        <h2>Interpolation</h2>
        <p>
          The <strong>All cards</strong> view normalizes each card to the IQ3_S-class expert footprint
          (50 GB). Exact IQ3_S measurements are used unchanged. When a card has measurements around the
          reference size, decode and prefill are log-linearly interpolated between them. For cards measured
          on only one side, decode is projected with the class-wide median speed-versus-size slope and
          prefill keeps its measured value. Normalized comparisons use <strong>short decode and one
          selected prefill context</strong>; the Context selector defaults to 4K and offers 8K/16K/32K/128K
          where measured. A card without the selected context stays out of that comparison rather than
          being compared against a different context. Exact aggregates use a recency-weighted median
          (90-day half-life), not a simple average. Estimated points are hollow and marked “est.”; the
          tooltip lists the source quant or quants. <strong>IQ3_S in this normalized view is the
          comparison baseline, not a recommendation to use the ISTA IQ3_S file.</strong> Unsloth
          UD-IQ3_XXS is a separate pack and remains available as an exact measured configuration.
        </p>
        <p>
          This is cross-quant normalization, not cross-class or cross-residency interpolation. Model
          classes, residency classes, and RAM classes remain separate; the all-cards view merges weights
          sources by expert size. Switching to a specific quant shows only measured configurations, with
          no estimates. Context interpolation remains limited to measured short/decode and 4K/16K prefill
          cases.
        </p>

        <h2>Prices</h2>
        <p>
          Price data comes from <a href="https://hwindex.de" target="_blank" rel="noreferrer">HWIndex</a>,
          which derives medians from completed eBay.de sales over a trailing 30-day window. The
          primary figure is the completed Sofortkauf (Buy-It-Now) median; if that sample is below
          three sales, the all-sale-types median is used. The current estimate is read from the
          dated sales on the HWIndex product page: the same sale types as the selected median,
          outliers removed, and the median of the most recent window with at least three sales
          (7 days, widening to 14). If that is unavailable, the published 7-day median is used.
          The site shows sample size, quartiles, data-quality label, and source date.
        </p>
        <p>
          Prices are <strong>GPU-only</strong>. In a RAM-resident configuration the system RAM, CPU, and
          motherboard matter too; those are not included in the price or the value score. Treat
          RAM-resident price/performance as a rough system guide, not a GPU-only bargain.
        </p>
        <p>
          The value score is <code>selected metric / (GPU current estimate / 1000)</code>. Hover a best-value
          row or open a GPU detail to see the decode, prefill, combo, GPU price, and the exact division
          used. Outlier reports are excluded from configuration aggregation and value lists.
        </p>
        <p><strong>Citation:</strong> {meta?.sources?.prices?.citation ?? 'Quelle: HWIndex (https://hwindex.de).'}</p>

        <h2>Sources and limits</h2>
        <ul>
          <li>
            <a href="https://github.com/Niko1221/Strata/tree/main/docs/bench-results" target="_blank" rel="noreferrer">
              Niko1221/Strata — docs/bench-results
            </a>
            (MIT repository; report content belongs to its authors)
          </li>
          <li>
            <a href="https://hwindex.de/methodik.html" target="_blank" rel="noreferrer">HWIndex methodology</a>
            and <a href="https://hwindex.de/daten/preise.json" target="_blank" rel="noreferrer">public price JSON</a>
          </li>
          <li>Benchmarks are self-reported, not controlled lab tests.</li>
          <li>Residency is inferred; a report can be misclassified when its wording is ambiguous.</li>
          <li>Freeform issue reports and custom README tables still need the local LLM extraction pass.</li>
        </ul>
      </div>
    {/if}

    <footer class="footer">
      <div>
        Unofficial community project · not affiliated with Strata or HWIndex · prices are sold medians, not asking prices.
      </div>
      <div>
        Data: <a href="https://github.com/Niko1221/Strata" target="_blank" rel="noreferrer">Strata reports</a>
        · <a href="https://hwindex.de" target="_blank" rel="noreferrer">HWIndex</a>
        · generated {shortDate(meta?.generated_at)}
      </div>
    </footer>
  {/if}
</main>

{#if selectedGpu}
  <div class="drawer-backdrop" on:click={closeGpu} role="presentation"></div>
  <aside class="drawer" aria-label={`${selectedGpu.name} details`}>
    <div class="drawer-head">
      <div>
        <h2 class="drawer-title">{selectedGpu.name}</h2>
        <div class="drawer-sub">
          {selectedGpu.vendor} · {selectedGpu.category}
          {#if selectedGpu.vram_gb} · {selectedGpu.vram_gb} GB VRAM{/if}
          · {selectedGpu.reports_count} reports
        </div>
      </div>
      <button class="icon-button" on:click={closeGpu} aria-label="Close details">×</button>
    </div>

    <div class="drawer-section">
      <div class="section-label">Configurations</div>
      {#if selectedOutliers.length}
        <div class="outlier-note">
          {selectedOutliers.length} outlier report{selectedOutliers.length === 1 ? '' : 's'} for this GPU
          {selectedOutliers.length === 1 ? 'is' : 'are'} excluded from configuration charts and value lists.
          See Source reports below.
        </div>
      {/if}
      <div class="table-wrap" style="max-height:300px">
        <table class="table">
          <thead>
            <tr>
              <th>Model</th>
              <th>Weights</th>
              <th>Quant</th>
              <th>Residency</th>
              <th>RAM</th>
              <th class="num">Decode</th>
              <th class="num">Prefill</th>
              <th class="num">Combo</th>
              <th class="num">n</th>
            </tr>
          </thead>
          <tbody>
            {#each selectedGpu.configs as config}
              <tr class:selected-row={drawerConfig?.key === config.key} on:click={() => (selectedConfig = config)}>
                <td class="small">{modelLabel(config.model)}</td>
                <td class="small">{weightsLabel(config.weights)}</td>
                <td class="small">{config.quant}</td>
                <td class="small">{residencyLabel(config.residency)}</td>
                <td class="small">{config.ram_bucket ?? '—'}</td>
                <td class="num">
                  {config.decode ? speed(config.decode.median) : '—'}
                  {#if config.decode}<span class="muted small"> · {caseLabel(config.decode.case)}</span>{/if}
                </td>
                <td class="num">
                  {config.prefill ? speed(config.prefill.median) : '—'}
                  {#if config.prefill}<span class="muted small"> · {caseLabel(config.prefill.case)}</span>{/if}
                </td>
                <td class="num">{config.combo ? num.format(config.combo.score) : '—'}</td>
                <td class="num">{config.n_reports}</td>
              </tr>
            {/each}
            {#if selectedGpu.configs.length === 0}
              <tr><td colspan="9" class="muted">No single-GPU configuration parsed; price-only card.</td></tr>
            {/if}
          </tbody>
        </table>
      </div>
    </div>

    {#if drawerConfig && drawerEntry}
      <div class="drawer-section">
        <div class="section-label">Selected configuration</div>
        <div class="drawer-config-title">
          {modelLabel(drawerConfig.model)} · {weightsLabel(drawerConfig.weights)} · {drawerConfig.quant}
          · {residencyLabel(drawerConfig.residency)}
          {drawerConfig.ram_bucket ? ` · ${drawerConfig.ram_bucket}` : ''}
          {#if drawerConfig.normalized}<span class="tag" style="margin-left:6px">normalized</span>{/if}
          {#if drawerConfig.estimated}<span class="tag" style="margin-left:6px">est.</span>{/if}
        </div>
        <div class="stat-grid">
          <div class="stat">
            <div class="stat-label">Decode</div>
            <div class="stat-value" style="font-size:22px">{drawerConfig.decode ? num.format(drawerConfig.decode.median) : '—'}</div>
            <div class="stat-note">{drawerConfig.decode ? `tok/s · ${caseLabel(drawerConfig.decode.case)}` : 'not measured'}</div>
          </div>
          <div class="stat">
            <div class="stat-label">Prefill</div>
            <div class="stat-value" style="font-size:22px">{drawerConfig.prefill ? num.format(drawerConfig.prefill.median) : '—'}</div>
            <div class="stat-note">{drawerConfig.prefill ? `tok/s · ${caseLabel(drawerConfig.prefill.case)}` : 'not measured'}</div>
          </div>
          <div class="stat">
            <div class="stat-label">Combo</div>
            <div class="stat-value" style="font-size:22px">{drawerConfig.combo ? num.format(drawerConfig.combo.score) : '—'}</div>
            <div class="stat-note">
              {drawerConfig.combo
                ? `/ 100 · ${drawerConfig.combo_n} peers · ${num.format(drawerConfig.combo.weights.prefill * 100)}% prefill / ${num.format(drawerConfig.combo.weights.decode * 100)}% decode`
                : 'needs ≥2 comparable peers'}
            </div>
          </div>
        </div>
        <div class="value-breakdown">
          {#if valuePer1000(drawerEntry, valueMetric) != null}
            <div class="value-breakdown-row">
              <span>Value</span>
              <strong>{num.format(valuePer1000(drawerEntry, valueMetric)!)} {valueUnit(valueMetric)}</strong>
            </div>
            <div class="value-formula">
              {num.format(metricValue(drawerEntry, valueMetric) ?? 0)}{valueMetric === 'combo' ? ' combo pts' : ' tok/s'}
              ÷ ({price(priceNow(drawerEntry.gpu.price))} {isEstimate(drawerEntry.gpu.price) ? 'est.' : 'sold'} / 1000)
              = {num.format(valuePer1000(drawerEntry, valueMetric)!)}
            </div>
            <div class="value-note">
              {priceTypeLabel(drawerEntry.gpu.price?.price_type)} · n={drawerEntry.gpu.price?.n ?? '—'} ·
              {shortDate(drawerEntry.gpu.price?.source_date)} · GPU-only price{isEstimate(drawerEntry.gpu.price) ? ` · recent 7d median from ${price(drawerEntry.gpu.price?.median)} sold` : ''}.
            </div>
          {:else}
            <div class="note" style="margin:0">No matched German used price for this configuration, so no value score.</div>
          {/if}
          {#if drawerConfig.estimated}
            <div class="value-note">
              Estimated normalization: {estimateLabel(drawerConfig)}.
            </div>
          {/if}
        </div>
      </div>
    {/if}

    <div class="drawer-section">
      <div class="section-label">Used market · eBay.de</div>
      {#if selectedGpu.price}
        <div class="stat-grid">
          <div class="stat">
            <div class="stat-label">Current estimate</div>
            <div class="stat-value">{price(priceNow(selectedGpu.price))}</div>
            <div class="stat-note">{trendLabel(priceTrend(selectedGpu.price)) || 'flat trend'} · {priceEstimateLabel(selectedGpu.price)}{selectedGpu.price.estimate_confidence === 'low' ? ' · low confidence' : ''}</div>
          </div>
          <div class="stat">
            <div class="stat-label">Sold median</div>
            <div class="stat-value">{price(selectedGpu.price.median)}</div>
            <div class="stat-note">{priceTypeLabel(selectedGpu.price.price_type)} · {selectedGpu.price.window_days}d</div>
          </div>
          <div class="stat">
            <div class="stat-label">Sample</div>
            <div class="stat-value">{selectedGpu.price.n}</div>
            <div class="stat-note">{shortDate(selectedGpu.price.source_date)}</div>
          </div>
          <div class="stat">
            <div class="stat-label">Middle 50%</div>
            <div class="stat-value" style="font-size:15px">
              {selectedGpu.price.p25 ? price(selectedGpu.price.p25) : '—'} – {selectedGpu.price.p75 ? price(selectedGpu.price.p75) : '—'}
            </div>
            <div class="stat-note">{selectedGpu.price.data_quality ?? 'quality unknown'}</div>
          </div>
        </div>
        <div class="price-note" style="margin-top:10px">
          <strong>{selectedGpu.price.source_name}</strong>
          <span>·</span>
          <span>30-day sold median · current estimate is the recent sold median · GPU-only</span>
          <span>·</span>
          <a href={selectedGpu.price.source_url} target="_blank" rel="noreferrer">Source & sample sales ↗</a>
        </div>
      {:else}
        <div class="note">No usable HWIndex price for this card yet.</div>
      {/if}
    </div>

    <div class="drawer-section">
      <div class="section-label">Price history</div>
      {#if priceHistoryOption(selectedGpu)}
        <Chart option={priceHistoryOption(selectedGpu)} height="220px" label={`${selectedGpu.name} price history`} />
      {:else}
        <div class="note">Price history builds as daily snapshots accumulate.</div>
      {/if}
    </div>

    <div class="drawer-section">
      <div class="section-label">Source reports</div>
      <div class="table-wrap" style="max-height:430px">
        <table class="table">
          <thead>
            <tr>
              <th>Date</th>
              <th>Weights</th>
              <th>Quant</th>
              <th>Residency</th>
              <th>RAM</th>
              <th class="num">Decode</th>
              <th class="num">Prefill</th>
              <th>Source</th>
            </tr>
          </thead>
          <tbody>
            {#each selectedReports as row}
              <tr class:outlier-row={row.outlier} title={row.outlier_reason ?? ''}>
                <td class="muted small">
                  {shortDate(row.reported_at)}
                  {#if row.outlier}<span class="tag outlier" style="margin-left:6px">outlier</span>{/if}
                </td>
                <td class="small">{modelLabel(row.model_family)}</td>
                <td class="small">{row.quant ?? '—'}</td>
                <td class="small">{residencyLabel(row.residency)}</td>
                <td class="small">{row.ram_bucket}</td>
                <td class="num">{measurementSpeed(benchmarkDecode(row))}</td>
                <td class="num">{measurementSpeed(benchmarkPrefill(row))}</td>
                <td><a href={row.source_url} target="_blank" rel="noreferrer" class="small">Open ↗</a></td>
              </tr>
            {/each}
          </tbody>
        </table>
      </div>
    </div>

    <div class="drawer-section">
      <div class="provenance">
        <span>Combo is relative only within the same class, quant, residency, and RAM group. In the all-cards view it is computed inside the normalized IQ3_S-class group, which merges weights by expert size.</span>
        <span>·</span>
        <span>Residency is inferred from the report.</span>
      </div>
    </div>
  </aside>
{/if}
