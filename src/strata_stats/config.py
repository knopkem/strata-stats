from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = ROOT / "config"
DATA_DIR = ROOT / "data"
CACHE_DIR = ROOT / ".cache"
WEB_DATA_DIR = ROOT / "web" / "static" / "data"


def load_env_file(path: Path) -> None:
    """Load a simple KEY=VALUE file without overriding the real environment."""
    if not path.exists():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].lstrip()
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        if not key:
            continue
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
            value = value[1:-1]
        os.environ.setdefault(key, value)


load_env_file(ROOT / ".env")


@dataclass(frozen=True)
class Settings:
    raw: dict[str, Any]

    @property
    def repo(self) -> str:
        return str(self.raw.get("repo", "Niko1221/Strata"))

    @property
    def branch(self) -> str:
        return str(self.raw.get("branch", "main"))

    @property
    def benchmark_paths(self) -> list[str]:
        return list(self.raw.get("benchmark_paths") or ["docs/bench-results"])

    @property
    def aggregation(self) -> dict[str, Any]:
        return dict(self.raw.get("aggregation") or {})

    @property
    def prices(self) -> dict[str, Any]:
        return dict(self.raw.get("prices") or {})

    @property
    def site(self) -> dict[str, Any]:
        return dict(self.raw.get("site") or {})


def load_settings(path: Path | None = None) -> Settings:
    path = path or (CONFIG_DIR / "settings.yml")
    with path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    return Settings(raw=raw)


def env(name: str, default: str | None = None) -> str | None:
    value = os.environ.get(name)
    return value if value not in (None, "") else default
