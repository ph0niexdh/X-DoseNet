"""Reproducibility manifest across all stages."""
from __future__ import annotations

import json

from ..annotation.annotation_provenance import source_manifest
from ..config import Config, package_versions


def write_reproducibility(cfg: Config) -> dict:
    man = {}
    for f in sorted(cfg.out("logs", "manifests", "x").parent.glob("*.json")):
        m = json.loads(f.read_text(encoding="utf-8"))
        man[f.stem] = {k: m.get(k) for k in ("stage", "dataset", "status", "finished_utc", "config_hash", "seed", "outputs")}
    rep = {"experiment_id": cfg.get("experiment_id") or f"xdn-{cfg.model_hash()}", "config_hash": cfg.model_hash(),
           "seed": cfg.seed, "packages": package_versions(), "annotation_sources": source_manifest(cfg), "stages": man}
    p = cfg.out("reports", "reproducibility_manifest.json")
    p.write_text(json.dumps(rep, indent=2, default=str), encoding="utf-8")
    return rep
