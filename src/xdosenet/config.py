"""YAML configuration, project paths, and reproducibility manifests."""
from __future__ import annotations

import hashlib
import json
import platform
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class ConfigError(RuntimeError):
    """Invalid or missing configuration."""


def _read_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise ConfigError(f"Missing configuration file: {path}")
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def _merge(a: dict, b: dict) -> dict:
    out = dict(a)
    for k, v in b.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


@dataclass
class Config:
    """Merged settings plus resolved directories."""

    raw: dict[str, Any]
    datasets: dict[str, Any]
    config_dir: Path

    def __getitem__(self, key: str) -> Any:
        return self.raw[key]

    def get(self, key: str, default: Any = None) -> Any:
        return self.raw.get(key, default)

    def path(self, key: str) -> Path:
        p = Path(self.raw["paths"][key])
        return p if p.is_absolute() else PROJECT_ROOT / p

    @property
    def seed(self) -> int:
        return int(self.raw["seed"])

    @property
    def n_jobs(self) -> int:
        return int(self.raw.get("n_jobs", 1))

    def out(self, *parts: str) -> Path:
        p = self.path("results").joinpath(*parts)
        p.parent.mkdir(parents=True, exist_ok=True)
        return p

    def dataset(self, name: str) -> dict[str, Any]:
        if name not in self.datasets:
            raise ConfigError(
                f"Dataset '{name}' has no stanza in configs/datasets.yaml or configs/datasets.d/. "
                "Run: python run.py inspect --data data/raw   (it writes a template stanza), then set its role.")
        return self.datasets[name]

    def model_hash(self) -> str:
        """Hash of every setting that can change a scientific result."""
        keys = ("seed", "preprocessing", "evaluation", "models", "dosage")
        blob = json.dumps({k: self.raw.get(k) for k in keys}, sort_keys=True, default=str)
        return hashlib.sha256(blob.encode()).hexdigest()[:12]


def load_config(config_dir: Path | None = None, overrides: dict | None = None) -> Config:
    d = Path(config_dir) if config_dir else PROJECT_ROOT / "configs"
    raw = _merge(_read_yaml(d / "default.yaml"), _read_yaml(d / "model.yaml"))
    raw = _merge(raw, overrides or {})
    ds = dict(_read_yaml(d / "datasets.yaml").get("datasets", {}))
    extra = d / "datasets.d"
    if extra.is_dir():
        for f in sorted(extra.glob("*.yaml")):
            ds.update(_read_yaml(f).get("datasets", {}))
    return Config(raw=raw, datasets=ds, config_dir=d)


def sha256_file(path: Path, chunk: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while b := fh.read(chunk):
            h.update(b)
    return h.hexdigest()


def package_versions() -> dict[str, str]:
    out = {}
    for p in ("numpy", "pandas", "scipy", "scikit-learn", "xgboost", "shap",
              "matplotlib", "statsmodels", "networkx", "joblib"):
        try:
            out[p] = metadata.version(p)
        except metadata.PackageNotFoundError:
            out[p] = "not installed"
    return out


def _rel(p: Path) -> str:
    return p.relative_to(PROJECT_ROOT).as_posix() if p.is_relative_to(PROJECT_ROOT) else str(p)


def write_manifest(cfg: Config, stage: str, dataset: str, outputs: list[Path] | None = None,
                   extra: dict | None = None, status: str = "completed") -> Path:
    """Record what ran, with which settings, versions and output hashes."""
    rec = {
        "stage": stage, "dataset": dataset, "status": status,
        "experiment_id": cfg.get("experiment_id") or f"xdn-{cfg.model_hash()}",
        "finished_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "seed": cfg.seed, "config_hash": cfg.model_hash(),
        "python": sys.version.split()[0], "platform": platform.platform(),
        "packages": package_versions(), "config": cfg.raw,
        "outputs": {_rel(p): sha256_file(p) for p in (outputs or []) if p.is_file()},
        **(extra or {}),
    }
    path = cfg.out("logs", "manifests", f"{dataset}__{stage}.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_jsonable(rec), indent=2, default=str), encoding="utf-8")
    return path


def _jsonable(o):
    """Make nested results JSON-safe (tuple keys become 'a / b', numpy scalars become Python numbers)."""
    if isinstance(o, dict):
        return {(" / ".join(map(str, k)) if isinstance(k, tuple) else k if isinstance(k, (str, int, float, bool)) or k is None
                 else str(k)): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if hasattr(o, "item") and getattr(o, "ndim", 1) == 0:
        return o.item()
    return o


def read_manifest(cfg: Config, stage: str, dataset: str) -> dict | None:
    path = cfg.out("logs", "manifests", f"{dataset}__{stage}.json")
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
