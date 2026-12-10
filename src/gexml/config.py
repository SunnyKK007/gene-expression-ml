"""Paths and experiment settings. Settings live in configs/default.toml so a run is fully
described by one file, which is copied into every run's provenance record."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Paths:
    root: Path = ROOT

    @property
    def raw(self) -> Path:
        return self.root / "data" / "raw"

    @property
    def processed(self) -> Path:
        return self.root / "data" / "processed"

    @property
    def labels(self) -> Path:
        return self.root / "data" / "labels"

    @property
    def geo(self) -> Path:
        return self.root / "data" / "geo"

    @property
    def manifest(self) -> Path:
        return self.root / "data" / "manifest.json"

    @property
    def results(self) -> Path:
        return self.root / "results"

    @property
    def models(self) -> Path:
        return self.root / "models"


PATHS = Paths()


@dataclass(frozen=True)
class Config:
    datasets: list[str]
    models: list[str]
    seed: int = 0
    outer_folds: int = 5
    inner_folds: int = 3
    repeats: int = 5
    n_jobs: int = 2
    variance_top_k: int = 2000
    k_grid: list[int] = field(default_factory=lambda: [50, 200, 1000])
    bootstrap: int = 2000
    leakage_k: int = 50
    leakage_permutations: int = 100
    stability_k: int = 100
    stability_resamples: int = 100
    external: dict[str, str] = field(default_factory=dict)


def load_config(path: Path | None = None) -> Config:
    path = path or ROOT / "configs" / "default.toml"
    with open(path, "rb") as f:
        raw = tomllib.load(f)
    flat = {**raw.get("experiment", {}), **raw.get("cv", {}), **raw.get("analysis", {})}
    flat["external"] = raw.get("external_validation", {})
    return Config(**flat)
