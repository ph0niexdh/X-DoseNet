"""E7: shuffled dosage-prior control."""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..config import Config, write_manifest
from ..logging_config import get_logger
from ..models.registry import core_specs
from ..models.xdosenet import ElasticNetSpec
from .data import build_cv_data
from .experiments import cache_root, stability_tables
from .metrics import METRICS, compute
from .nested_cv import collect, run_nested_cv

log = get_logger("permutation")


def permuted_weights(weight_of: dict[str, float], genes: list[str], rng: np.random.Generator) -> dict[str, float]:
    """Keep the multiset of weights and give them to randomly chosen genes."""
    genes = sorted(set(genes))
    w = np.array([weight_of.get(g, 1.0) for g in genes])
    return {g: float(v) for g, v in zip(genes, rng.permutation(w)) if v < 1}


def run_permutation(cfg: Config, name: str, force: bool = False) -> pd.DataFrame:
    """Shuffle w over all measured genes ('genome') and over X-linked genes only ('chrX')."""
    d, _ = build_cv_data(cfg, name)
    R = cfg["evaluation"]["permutation_control_runs"]
    measured = [g for g in set(d.genes) if g]
    chrx = [g for g in measured if d.chromosome_of.get(g) == "X"]
    specs = []
    for scheme, pool, off in (("genome", measured, 0), ("chrX", chrx, 10_000)):
        for r in range(R):
            rng = np.random.default_rng(cfg.seed * 1000 + off + r)
            n = f"perm_{scheme}_{r:02d}"
            specs.append(ElasticNetSpec(n, n, True, weights=permuted_weights({g: d.weight_of.get(g, 1.0) for g in pool}, pool, rng)))
    core = core_specs()
    res = run_nested_cv(d, [core["EN"], core["XDOSENET"]], cfg.raw, cache_root(cfg, name), cfg.seed, cfg.n_jobs)
    res.update(run_nested_cv(d, specs, cfg.raw, cache_root(cfg, name), cfg.seed, cfg.n_jobs, force))
    tabs = collect(res, d)
    stab, _ = stability_tables(res)
    rows = []
    for m, g in tabs["folds"].groupby("model", sort=False):
        pg = tabs["pooled"][tabs["pooled"]["model"] == m]
        pm = compute(pg["y"].to_numpy(), pg["p"].to_numpy())
        s = stab.set_index("model").loc[m]
        rows.append({"model": m, "scheme": m.split("_")[1] if m.startswith("perm_") else "observed",
                     **{f"{q}_mean": g[q].mean() for q in METRICS}, "pooled_roc_auc": pm["roc_auc"], "pooled_log_loss": pm["log_loss"],
                     "pooled_balanced_accuracy": pm["balanced_accuracy"],
                     "mean_jaccard": s["mean_jaccard"], "stability": s["stability"], "mean_size": s["mean_size"]})
    t = pd.DataFrame(rows)
    tdir = cfg.out("tables", name, "x").parent
    t.to_csv(tdir / "permutation_control.csv", index=False)
    obs = t[t["model"] == "XDOSENET"].iloc[0]
    tests = []
    for scheme in ("genome", "chrX"):
        null = t[t["scheme"] == scheme]
        for q, higher in (("balanced_accuracy_mean", True), ("roc_auc_mean", True), ("log_loss_mean", False), ("pooled_log_loss", False),
                          ("stability", True), ("mean_jaccard", True)):
            v = null[q].to_numpy()
            better = (v >= obs[q]).sum() if higher else (v <= obs[q]).sum()
            tests.append({"scheme": scheme, "metric": q, "xdosenet": obs[q], "null_mean": v.mean(), "null_sd": v.std(ddof=1),
                          "null_best": v.max() if higher else v.min(), "empirical_p": (1 + better) / (1 + len(v)), "n_shuffles": len(v)})
    tt = pd.DataFrame(tests)
    tt.to_csv(tdir / "permutation_tests.csv", index=False)
    log.info("Prior permutation control\n%s", tt.round(4).to_string(index=False))
    write_manifest(cfg, "permutation", name, [tdir / "permutation_control.csv", tdir / "permutation_tests.csv"],
                   {"tests": tests, "n_shuffles_per_scheme": R})
    return tt
