# strata-stats

> **Live dashboard:** **[https://knopkem.github.io/strata-stats/](https://knopkem.github.io/strata-stats/)**

Community GPU benchmarks and German used-market value for [Strata](https://github.com/Niko1221/Strata).

**Unofficial.** Not affiliated with the Strata project or with HWIndex.

The site answers three questions with one static GitHub Pages deployment:

1. **How fast is this GPU under Strata?** Decode, prefill, TTFT, and a combined index.
2. **What does it cost on the German used market?** Median of completed eBay.de sales, not asking prices.
3. **What is the best performance per euro?** Price/performance tables, a Pareto frontier, and a budget filter.

## Current scope

- **Benchmarks:** public Strata reports from `docs/bench-results`, plus the GitHub issue/pull-request crawler and local LLM extractor.
- **Configuration-level:** results are grouped by GPU, model, weights source, quant, context, memory residency, and system RAM class. There is no headline median across quants or across VRAM/RAM regimes.
- **Prices:** Germany only, via [HWIndex](https://hwindex.de). HWIndex derives medians from completed eBay.de sales over a trailing 30-day window, with a separate Sofortkauf/BIN median. The BIN median is used when it has at least three sales; otherwise the all-sale-types median is used.
- **No eBay API key, no Kleinanzeigen scraping, no US marketplace yet.** This is deliberate: Germany has a clean, citable sold-price source and the price charts can refresh entirely in CI.

## What is in the box

```text
src/strata_stats/        Python pipeline
  benchmark/docs.py      deterministic parser for docs/bench-results
  benchmark/github.py    issue/PR crawler and cache
  benchmark/llm.py       OpenAI-compatible local LLM extraction
  benchmark/registry.py  GPU normalization, canonical keys, HWIndex matching
  benchmark/gpu_merge.py optional local-LLM duplicate adjudication
  benchmark/aggregate.py weighted medians, percentiles, site export
  prices/hwindex.py      HWIndex fetch, product-page sale parsing, matching, snapshots
  cli.py                 strata-stats command
web/                     SvelteKit + ECharts static site
data/                    committed normalized data and price snapshots
config/gpus.yml          generated GPU registry
config/gpu_overrides.yml manual corrections
config/gpu_merges.yml    confirmed GPU aliases (optional, generated)
.github/workflows/       CI, daily HWIndex refresh, Pages deploy
scripts/                 local benchmark update + launchd template
```

## Quick start

Requirements: Python 3.12+, [uv](https://docs.astral.sh/uv/), Node 22+, pnpm.

```sh
uv sync --extra dev
cd web && pnpm install && cd ..

# Parse the structured community reports and build the GPU registry
uv run strata-stats benchmarks
uv run strata-stats registry

# Fetch the current HWIndex snapshot (public JSON; no key)
uv run strata-stats prices

# Write web/static/data/*.json
uv run strata-stats export

# Preview
cd web && pnpm dev
```

The committed data means you can also just run `cd web && pnpm dev` without fetching anything first.

## Commands

| Command | What it does |
|---|---|
| `uv run strata-stats benchmarks --force` | Re-fetch and parse `docs/bench-results` (community + standard folders). |
| `uv run strata-stats registry` | Rebuild `config/gpus.yml` from observations and HWIndex matches. |
| `uv run strata-stats registry --check` | Exit non-zero when unresolved duplicate-looking GPUs remain. |
| `uv run strata-stats registry --llm` | Ask the local LLM to confirm remaining duplicate candidates and persist merges. |
| `uv run strata-stats prices` | Fetch HWIndex, select BIN/all-sales medians, write latest + history. |
| `uv run strata-stats export` | Aggregate and write `web/static/data/{gpus,benchmarks,prices,meta}.json`. |
| `uv run strata-stats github --limit 100` | Cache recent benchmark issues and pull requests (open and closed). |
| `uv run strata-stats github --all --force` | Full initial issue/PR crawl. Needs `GITHUB_TOKEN` for comments and rate limits. |
| `uv run strata-stats extract` | Run local LLM extraction over cached issues and pull requests. Needs `OPENAI_BASE_URL`. |
| `uv run strata-stats all` | Benchmarks + registry + prices + export. |

## Benchmark aggregation

A GPU is not the unit. The unit is a **configuration**:

```text
GPU set + VRAM
model + weights source + quant
context
memory residency
system RAM class
```

Reports are grouped by that key. A group gets a recency-weighted median with tier weights and robust outlier removal. The default view is **Qwen3.8 Flash · all cards · valid configs**: every card is projected to the IQ3_S-class expert footprint, with VRAM-resident and RAM-resident series shown separately. Low-RAM and oversized configurations are available under “All classes”.

Cards that cannot appear in that default slice are still listed in the **Cards** directory with their reports, price, configurations, and a status such as `multi-GPU only`, `Other class`, or `Flash · non-valid`. A HWIndex price alone does not create a benchmark row; the card still needs a chartable single-GPU configuration.

Repeated measurements for the same metric and context are combined with their median; the source row keeps the minimum, maximum, and sample count so noisy probes remain visible. A decode-only probe is flagged and excluded from configuration aggregation when it is at least 1.6× faster than the median of complete same-GPU, model, quant, residency, RAM, and engine-version reports on the same context case, or when the report notes identify a vision-encoder or microbenchmark probe. Flagged reports stay in the Reports tab with an outlier badge.

The **Class** selector exposes **Qwen3.8 Flash**, **Coder**, **Gyro-S**, and **Gyro-M**. Swift is an ISTA-DASLab fine-tune that behaves like Flash and is merged into it. Coder, Gyro-S, and Gyro-M are pruned low-memory editions with one quantization each, so they are shown as measured class views rather than normalized into Flash.

ISTA-DASLab and Unsloth weights share the Flash all-cards view. At the same expert footprint their performance is treated as comparable; Unsloth quants are larger because they preserve more precision, so they land at larger sizes instead of forming a separate performance regime.

### GPU identity and consolidation

Every report is reduced to a canonical GPU model plus a **per-card** VRAM size. The registry merges:

- board-partner and vendor prefixes (`AMD Radeon AI PRO R9700`, `ASUS TURBO Radeon AI PRO R9700`, and `Radeon AI PRO R9700`);
- marketing prefixes (`GeForce`, `Radeon`) and case differences;
- total VRAM from multi-GPU reports (a `2x RTX 2080 Ti 11GB` report storing `22GB` becomes `11GB` per card);
- heterogeneous systems, which are kept as reports but excluded from single-GPU configuration charts.

Genuine variants stay separate: VRAM size, `Ti`/`Super`/`XT`/`XTX`/`GRE`, Ada/Blackwell, Pro, laptop/mobile, and modded capacities such as `RTX 4090 48GB` or `RTX 2080 Ti 22GB`.

The default registry build is deterministic. If a future spelling still produces a near-duplicate, `registry --check` reports it. `registry --llm` sends only those candidate pairs to the local model, caches each decision, and writes confirmed aliases to `config/gpu_merges.yml`; the next build applies them automatically. `config/gpu_overrides.yml` remains the manual escape hatch for names, HWIndex links, and price eligibility.

### Residency classes

| Class | Meaning |
|---|---|
| `resident` | model + KV + expert cache fit in VRAM; decode is GPU-bound |
| `ram_resident` | documented expert footprint fits in system RAM with headroom; valid, system-level |
| `low_ram` | fits RAM+VRAM but some experts may be read from disk; slower and variable |
| `oversized` | does not fit RAM+VRAM; experts must stream from SSD; not a full-speed result |
| `unknown` | insufficient model/RAM/VRAM data |

The fit check uses the model sizes and headroom published in Strata's [MODELS.md](https://github.com/Niko1221/Strata/blob/main/docs/MODELS.md) and [QUANTS.md](https://github.com/Niko1221/Strata/blob/main/docs/QUANTS.md). For example, ISTA-DASLab IQ3_S has a 54.8 GB payload and ~50 GB of experts; with the documented ~10 GB headroom it fits in 64 GB RAM. Unsloth UD-IQ3_XXS has ~46.8 GB of experts and 16 GB headroom, so it also fits 64 GB; UD-IQ4_XS needs ~72 GB and is low-RAM on 64 GB, while UD-Q4_K_XL is oversized.

A 16 GB card running Qwen3.8-Flash-Next can be perfectly valid in a 64 GB system: it is **RAM resident**, system-level, and limited by RAM/CPU rather than the GPU. Only the `oversized` case (model larger than RAM+VRAM) must stream experts from SSD. The n-gram/PLE table can be memory-mapped by design and is not counted as expert spill.

Residency is inferred from the model-size table, VRAM/RAM capacity, and explicit report wording. It is a classification, not a measurement; the evidence string is stored with every observation.

The combo index is a percentile score computed **only inside a group with at least two comparable configurations**:

```text
0.6 × percentile(prefill) + 0.4 × percentile(decode)
```

A single configuration gets raw decode/prefill but no relative combo. The **Fastest GPUs** list is separate from the combo index: it ranks configurations that have both **short decode and the selected prefill context** by a raw speed index, `<context> prefill^0.6 × short decode^0.4`, normalized so the fastest card in the current slice is 100. The normalized all-cards view offers the measured prefill contexts (default 4K; 8K, 16K, 32K and 128K where available). It never mixes contexts, and a card without the selected context stays out of that comparison. The **All cards** view normalizes each card to the IQ3_S-class expert footprint (50 GB): exact IQ3_S measurements are used unchanged; measurements around the reference are log-linearly interpolated; for single-sided measurements, decode is projected with the class-wide median speed-versus-size slope and prefill keeps its measured value. Estimated points are marked `est.` and list their source quants. Exact configuration aggregates use a recency-weighted median with a 90-day half-life and tier/confidence weights. When an exact IQ3_S point exists in a group it is used directly and other quants do not drag it down. The default **valid** view excludes low-RAM and oversized runs; an exact IQ3_S result measured only in one of those classes is available under the corresponding residency filter, not as a replacement for a valid estimate. The IQ3_S footprint in the all-cards view is a **comparison baseline, not a recommended download**; Unsloth UD-IQ3_XXS is a separate pack and its exact measured rows remain available under that quant name.

The price/performance value is:

```text
value = selected metric / (GPU current estimate / 1000)
```

Hover a best-value row or open a GPU detail to see the decode, prefill, combo, GPU price, and the exact division used. Outlier reports are excluded from these values.

This is cross-quant normalization, not cross-class or cross-residency interpolation. Model classes, residency classes, and RAM classes stay separate. Switching to a specific quant shows measured-only data; Coder, Gyro-S, and Gyro-M have one quant each. Normalized comparisons use short decode and one selected prefill context at a time; 4K is the default, and 8K/16K/32K/128K are available where measured. The same context is never compared against a different one.

## Price method

HWIndex publishes `https://hwindex.de/daten/preise.json` with fields including:

- `median_sofortkauf_30_tage` — completed Buy-It-Now sales;
- `median_alle_wege_30_tage` — all completed sale types;
- `trend_7_zu_30_prozent` — the measured 7-day median relative to the 30-day median;
- sample counts, p25/p75, and a data-quality label.

The pipeline selects BIN if `verkaeufe_sofortkauf_30_tage >= 3`, otherwise all sales if that sample is large enough. Cards with fewer than three sales get no price. The site shows the source date, sample size, quartiles, quality label, and a link to the HWIndex product page.

**Current estimate.** For each priced card the pipeline reads the dated sales table on its HWIndex product page (one request per card, cached by source date). It keeps only the sale types behind the selected median — Buy-It-Now for `sold_bin`, or Buy-It-Now + auction + accepted proposals for `sold_all` — drops the rows HWIndex marks as outliers, and uses the median of the most recent window with at least three sales. The window starts at 7 days and widens to 14 days for thin cards. That median is a measured recent price, so it follows the latest sales without projecting them. HWIndex caps the visible sale table at the most recent rows, so for very liquid cards the window can effectively cover fewer than seven days; the median is then based on the latest listed sales.

If the page cannot be read, or even the 14-day window has fewer than three sales, the pipeline falls back to HWIndex's published 7-day median, recovered from `trend_7_zu_30_prozent`:

```text
fallback = median_30 × (1 + trend_7_zu_30_prozent / 100)
```

The old estimate treated that 7-vs-30 change as a weekly growth rate and compounded it over the 15-day midpoint of the 30-day window; that double-counted the move and projected roughly 24 days ahead. The fallback is not compounded. Samples below ten sales or extreme moves above 20% are marked low-confidence, and the label shows which window was used.

Configuration lives under `prices:` in `config/settings.yml`: `recent_sales` (on/off), `recent_sales_window_days`, `recent_sales_max_window_days`, `recent_sales_min`, and `page_delay_seconds` (a small delay between page requests). `prices --cached` uses cached page data and never touches the network.

**These are sold medians, not active asking prices.** They are still estimates: eBay.de only, 30-day smoothing, seller-declared condition, and no verification of mining history or warranty. Mobile/integrated cards usually have no standalone used price.

Citation: `Quelle: HWIndex (https://hwindex.de), Stand YYYY-MM-DD.`

## Local LLM extraction

The deterministic parser handles standard results and most community READMEs. Freeform issues and pull requests need the local model. The pipeline is provider-agnostic and speaks the OpenAI-compatible API:

```sh
cp .env.example .env
# edit OPENAI_BASE_URL, OPENAI_API_KEY, OPENAI_MODEL, GITHUB_TOKEN
# .env is loaded automatically; real environment variables take precedence.

uv run strata-stats github --all --force   # only if the GitHub cache is missing
uv run strata-stats extract --dry-run      # list candidates, no endpoint calls
uv run strata-stats extract --limit 5      # smoke-test the endpoint and parser
uv run strata-stats extract                # fill missing benchmark issues/PRs
uv run strata-stats benchmarks
uv run strata-stats registry
uv run strata-stats export
```

By default `extract` considers cached benchmark-titled issues and all cached pull requests that do not already have a deterministic observation. PR titles are not required to contain “benchmark”, because results submissions often use titles like “add RX 6800 XT results”. This avoids replacing good standard parses with LLM output. Use `--all` to re-extract entries that are already parsed, `--any-issue` to include issues with non-benchmark titles, and `--force` to ignore cached LLM responses.

If the cache predates pull-request ingestion, run `uv run strata-stats github --all --force` once. The search backfill now includes PRs; later incremental runs only fetch entries updated since the last sync.

The LLM returns strict JSON. Every measurement must include a verbatim source quote, and the pipeline drops values that cannot be grounded in the source text. The initial full backfill can take hours on a local GPU; it caches by content hash and is resumable by re-running `extract`.

## Automation

### Prices (GitHub Actions)

`.github/workflows/prices.yml` runs daily at 04:17 UTC and can be triggered manually. It:

1. fetches the public HWIndex JSON;
2. reads the dated sales table from each matched product page (one request per priced card, with a small delay);
3. writes `data/prices/latest.json` and a dated history snapshot;
4. runs the export;
5. commits only when the price data actually changed.

HWIndex publishes a new source date roughly daily. When the fetched `Stand` date and the derived prices are unchanged, the job exits without a commit. Flat days still cost the JSON request plus one page request per priced card. The site history keeps the most recent 120 snapshots daily and downsamples older ones to one per week, which keeps `prices.json` bounded.

No secrets are required. The commit triggers `.github/workflows/deploy.yml`, which builds the SvelteKit site and deploys it to GitHub Pages.

The site always shows the HWIndex source date. To run it manually:

```sh
gh workflow run prices.yml --repo knopkem/strata-stats
```

### Benchmarks (local Mac)

The benchmark side needs the local LLM, so it runs on your machine:

```sh
./scripts/update-benchmarks.sh
```

The script pulls `main`, fetches recent benchmark issues and pull requests (open and closed), extracts only missing entries, rebuilds the registry and site data, and pushes a `data(benchmarks)` commit if anything changed. If the LLM endpoint is down, extraction is skipped and the deterministic docs pipeline still runs.

A launchd template is at `scripts/de.strata-stats.benchmarks.plist`. It runs weekly on Monday at 06:15 local time. Install it without editing the tracked template:

```sh
sed "s|/Users/YOUR_USER/projects/strata-stats|$PWD|" \
  scripts/de.strata-stats.benchmarks.plist \
  > ~/Library/LaunchAgents/de.strata-stats.benchmarks.plist

launchctl bootout gui/$(id -u) ~/Library/LaunchAgents/de.strata-stats.benchmarks.plist 2>/dev/null || true
launchctl bootstrap gui/$(id -u) ~/Library/LaunchAgents/de.strata-stats.benchmarks.plist

# Run once now to test
launchctl kickstart -k gui/$(id -u)/de.strata-stats.benchmarks
tail -f /tmp/strata-stats-benchmarks.log
```

The local model endpoint in `.env` must be reachable when the job runs. macOS may delay a missed run until the machine wakes. If you prefer cron:

```cron
15 6 * * 1 cd /path/to/strata-stats && ./scripts/update-benchmarks.sh >>/tmp/strata-stats-benchmarks.log 2>&1
```

Weekly is a sensible cadence: by default `extract` only processes new benchmark-titled issues and new pull requests, so each run is incremental. Use `uv run strata-stats extract --dry-run` to see the remaining queue.

The script does not touch `data/prices`; the CI job does not touch `data/benchmarks`. Separate paths keep the two update streams from fighting.

### GitHub Pages setup

The build workflow always compiles the site and uploads a downloadable `site-build` artifact. Publishing to Pages is gated so a private repository without Pages support does not fail the run.

1. Create the repository and push `main`.
2. **Public repository:** Pages is enabled automatically by `actions/configure-pages` and deployed on each push.
3. **Private repository:** GitHub Pages requires a plan that supports private Pages. Once Pages is enabled, add a repository variable `ENABLE_PAGES=true` under **Settings → Secrets and variables → Actions → Variables**. You can also run the workflow manually and check **Deploy to GitHub Pages**.
4. If Pages is unavailable, download the `site-build` artifact from the workflow run and preview it locally; the Python/Web CI jobs stay green.
5. The deploy workflow uses `BASE_PATH=/<repo-name>`, which is correct for `https://<user>.github.io/<repo>/`.
6. For a custom domain or a user/organization page, set `BASE_PATH` to an empty string in `.github/workflows/deploy.yml`.

If `main` is protected, allow the GitHub Actions bot to push the price snapshot, or change the workflow to open a pull request instead.

## Data sources and licenses

- **Benchmarks:** [Niko1221/Strata](https://github.com/Niko1221/Strata), MIT repository; report text belongs to its authors. The site links every measurement to its source report.
- **Prices:** [HWIndex](https://hwindex.de), independent price index built from completed eBay.de sales. The pipeline stores derived snapshots and links to the HWIndex product pages; it does not redistribute the full raw dataset.
- **Code:** MIT.

Related work: [brenoperucchi/strata-bench](https://github.com/brenoperucchi/strata-bench) is an independent structured benchmark runner/dashboard with fixed prompts and a health view. This project focuses on mining the existing community reports and joining them with market prices.

## Development

```sh
uv run pytest
uv run ruff check src tests
cd web && pnpm check && pnpm build
```

The site is prerendered with `ssr = false` and loads JSON at runtime. Data lives in `web/static/data/`; the pipeline writes it from the committed `data/` sources.

## Limitations

- Benchmarks are self-reported and not controlled lab tests.
- Residency is inferred; a report can be misclassified when its wording is ambiguous.
- Freeform issue/PR reports and custom README tables still need the local LLM extraction pass.
- The combo index is relative, not a physical throughput.
- Prices are eBay.de sold medians; they are not a quote and do not cover Kleinanzeigen or US markets.
- Multi-GPU systems are kept out of single-GPU medians.
- HWIndex coverage and mapping are imperfect; cards without enough sales are shown without a price.
- LLM extraction is only a fallback for unstructured issue/PR text, and low-confidence output should be reviewed.
- Outlier detection is heuristic; a decode-only probe with no complete same-engine peer cannot be checked automatically.
