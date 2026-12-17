"""E6 ablations and dosage-weight sensitivity."""
from __future__ import annotations

import pandas as pd

from ..config import Config, write_manifest
from ..models.registry import ablation_specs, core_specs
from ..models.xdosenet import ElasticNetSpec
from .data import build_cv_data
from .experiments import cache_root, run_specs, stability_tables
from .nested_cv import run_nested_cv, weight_map
from ..annotation.annotation_provenance import load_annotation


MATCHED = [("XD_noXIC", "EN_noXIC"), ("XDOSENET", "EN")]


def run_ablation(cfg: Config, name: str, force: bool = False) -> dict:
    """E6: E5 without dosage information (w_j = 1, i.e. E4) and the feature-set ablations on the same splits."""
    d, _ = build_cv_data(cfg, name)
    core = {k: v for k, v in core_specs().items() if k in ("EN", "XDOSENET")}
    base = run_nested_cv(d, list(core.values()), cfg.raw, cache_root(cfg, name), cfg.seed, cfg.n_jobs)
    out = run_specs(cfg, name, ablation_specs(), "ablation", force, "XDOSENET", d, base)
    matched_comparisons(cfg, name)
    return out


def matched_comparisons(cfg: Config, name: str) -> pd.DataFrame:
    """Dosage prior versus w = 1 with everything else identical, including the pair without XIST/TSIX/JPX."""
    from .experiments import compare
    tdir = cfg.out("tables", name, "x").parent
    folds = pd.read_csv(tdir / "ablation_folds.csv")
    pooled = pd.read_csv(tdir / "ablation_pooled_probabilities.csv")
    stab = pd.read_csv(tdir / "ablation_stability.csv").set_index("model")
    rows = []
    for a, b in MATCHED:
        tabs = {"folds": folds[folds["model"].isin([a, b])], "pooled": pooled[pooled["model"].isin([a, b])]}
        c = compare(cfg, tabs, b)
        c = c[c["model"] == a]
        for k in ("stability", "low", "high", "mean_size", "mean_jaccard"):
            c[f"{k}_dosage"], c[f"{k}_w1"] = stab.loc[a, k], stab.loc[b, k]
        rows.append(c)
    out = pd.concat(rows)
    out.to_csv(tdir / "matched_dosage_comparisons.csv", index=False)
    return out


def run_sensitivity(cfg: Config, name: str, force: bool = False) -> pd.DataFrame:
    """Alternative prior strengths. Reported for every kappa; no value is selected from these results."""
    d, _ = build_cv_data(cfg, name)
    ann = load_annotation(cfg)
    specs = {}
    for k in cfg["dosage"]["sensitivity_kappa"]:
        n = f"kappa_{k:g}"
        specs[n] = ElasticNetSpec(n, f"X-DoseNet kappa={k:g}", True, weights=weight_map(ann, cfg["dosage"], k))
    out = run_specs(cfg, name, specs, "sensitivity", force, None, d)
    t = out["summary"].copy()
    t.insert(0, "kappa", [float(i.split("_")[1]) for i in t.index])
    cat = ann["category"]
    _, freq = stability_tables(out["results"])
    dos = freq.index.map(lambda g: cat.get(g, "other") in ("PAR", "escape", "variable"))
    t["mean_dosage_genes_per_fold"] = [float(freq.loc[dos, m].sum()) for m in t.index]
    tdir = cfg.out("tables", name, "x").parent
    t.to_csv(tdir / "sensitivity_summary.csv")
    write_manifest(cfg, "sensitivity", name, [tdir / "sensitivity_summary.csv"], {"kappa": cfg["dosage"]["sensitivity_kappa"]})
    return t
