from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

Tier = Literal["standard", "community", "ad_hoc", "unverified"]
Residency = Literal["resident", "ram_resident", "low_ram", "oversized", "unknown"]


class Measurement(BaseModel):
    value: float
    minimum: float | None = None
    maximum: float | None = None
    n: int | None = None
    case: str
    unit: str = "tokens/s"


class Observation(BaseModel):
    id: str
    source: Literal["docs", "issue", "pull_request"] = "docs"
    source_url: str
    title: str
    reported_at: str | None = None
    tier: Tier = "community"
    protocol_status: str | None = None
    gpu_key: str | None = None
    gpu_base_key: str | None = None
    gpu_name: str
    gpu_count: int = 1
    gpu_names: list[str] = Field(default_factory=list)
    vram_gb: int | None = None
    vendor: str = "Other"
    category: str = "discrete"
    engine_version: str | None = None
    model: str | None = None
    quant: str | None = None
    context_tokens: int | None = None
    cpu: str | None = None
    ram_gb: int | None = None
    ram_type: str | None = None
    ram_speed_mts: int | None = None
    model_size_gb: float | None = None
    quant_bits: float | None = None
    residency: Residency = "unknown"
    residency_evidence: str | None = None
    measurements: dict[str, Measurement] = Field(default_factory=dict)
    confidence: float = 1.0
    outlier: bool = False
    outlier_reason: str | None = None
    notes: str | None = None


class PriceEntry(BaseModel):
    gpu_id: str
    hwindex_id: str
    median: float
    currency: str = "EUR"
    price_type: Literal["sold_bin", "sold_all"] = "sold_bin"
    n: int
    p25: float | None = None
    p75: float | None = None
    trend_7d_pct: float | None = None
    data_quality: str | None = None
    source_date: str
    fetched_at: str
    source_url: str
    source_name: str = "HWIndex"
    marketplace: str = "ebay_de"
    window_days: int = 30
    attribution: str = ""
