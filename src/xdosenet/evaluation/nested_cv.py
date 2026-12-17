"""Leakage-free repeated stratified nested cross-validation with fold-level resume."""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold

from ..annotation.evidence_scoring import penalty_weights
from ..logging_config import get_logger
from ..models.base import FittedModel, FoldContext, FoldPreprocessor, ModelSpec
from .metrics import balanced_log_loss, compute

log = get_logger("nested_cv")


@dataclass
class CVData:
    """Everything a fold needs. X is on the analysis scale, unscaled and unselected."""

    X: np.ndarray
    y: np.ndarray
    samples: list[str]
    features: list[str]
    genes: list[str]
    weight_of: dict[str, float]
    category_of: dict[str, str]
    chromosome_of: dict[str, str]
    unit: str = "gene"
    rank: bool = False
    restrict: set[str] | None = None

    def preprocessor(self) -> FoldPreprocessor:
        return FoldPreprocessor(self.features, self.genes, self.unit, self.rank, self.restrict)


def weight_map(annot: pd.DataFrame, dosage_cfg: dict, kappa: float | None = None) -> dict[str, float]:
    """Gene to Eq. (4) penalty; genes without dosage evidence are left out (weight 1)."""
    k = dosage_cfg["kappa"] if kappa is None else kappa
    w = penalty_weights(annot["S"].to_numpy(), annot["B"].to_numpy(), k, dosage_cfg["w_min"])
    return {g: float(v) for g, v in zip(annot.index, w) if v < 1}


def outer_splits(y: np.ndarray, ev: dict, seed: int) -> list[tuple[np.ndarray, np.ndarray]]:
    cv = RepeatedStratifiedKFold(n_splits=ev["outer_splits"], n_repeats=ev["outer_repeats"], random_state=seed)
    return list(cv.split(np.zeros(len(y)), y))


def fold_table(splits, samples: list[str], y: np.ndarray, n_splits: int) -> pd.DataFrame:
    rows = [{"outer_fold": i, "repeat": i // n_splits, "fold": i % n_splits, "sample": samples[j], "y": int(y[j]),
             "set": s} for i, (tr, te) in enumerate(splits) for s, ix in (("train", tr), ("test", te)) for j in ix]
    return pd.DataFrame(rows)


def _context(d: CVData, names: np.ndarray, mask: np.ndarray, spec: ModelSpec, seed: int, mcfg: dict) -> FoldContext:
    wm = spec.weights if spec.weights is not None else d.weight_of
    nm = names[mask]
    key = nm if d.unit == "gene" else np.array([d.genes_by_feature[n] for n in nm], dtype=object)
    return FoldContext(nm, np.array([wm.get(g, 1.0) for g in key]),
                       np.array([d.category_of.get(g, "other") for g in key], dtype=object), seed, mcfg)


def _mask(d: CVData, spec: ModelSpec, names: np.ndarray) -> np.ndarray:
    key = names if d.unit == "gene" else np.array([d.genes_by_feature[n] for n in names], dtype=object)
    cat = np.array([d.category_of.get(g, "other") for g in key], dtype=object)
    chrom = np.array([d.chromosome_of.get(g, "unknown") for g in key], dtype=object)
    return spec.column_mask(key, cat, chrom)


def _prepare(d: CVData) -> CVData:
    d.genes_by_feature = dict(zip(d.features, d.genes))  # type: ignore[attr-defined]
    return d


def tune_and_fit(d: CVData, train: np.ndarray, spec: ModelSpec, cfg: dict, seed: int, caches: dict | None = None
                 ) -> tuple[FoldPreprocessor, np.ndarray, FittedModel, dict]:
    """Tune on inner folds of `train`, refit on all of `train`. Rows outside `train` are never read."""
    d = _prepare(d)
    ev, mcfg = cfg["evaluation"], cfg["models"]
    grid = spec.grid(mcfg)
    ytr = d.y[train]
    caches = {} if caches is None else caches
    if "inner" not in caches:
        inner = StratifiedKFold(ev["inner_splits"], shuffle=True, random_state=seed)
        caches["inner"] = []
        for a, b in inner.split(np.zeros(len(train)), ytr):
            pre = d.preprocessor().fit(d.X[train[a]])
            caches["inner"].append((a, b, pre.names_, pre.transform(d.X[train[a]]), pre.transform(d.X[train[b]])))
        pre = d.preprocessor().fit(d.X[train])
        caches["outer"] = (pre, pre.transform(d.X[train]))
    oof = np.full((len(grid), len(train)), np.nan)
    for a, b, names, Za, Zb in caches["inner"]:
        m = _mask(d, spec, names)
        ctx = _context(d, names, m, spec, seed, mcfg)
        for gi, fm in enumerate(spec.fit_grid(Za[:, m], ytr[a], ctx, grid)):
            oof[gi, b] = fm.predict_proba(Zb[:, m])
    scores = np.array([balanced_log_loss(ytr, o) for o in oof])
    best = int(np.argmin(scores))
    thr = ev["threshold"]
    if ev.get("tune_threshold"):
        cand = np.unique(np.concatenate([[0.5], oof[best]]))
        ba = [compute(ytr, oof[best], t)["balanced_accuracy"] for t in cand]
        thr = float(cand[int(np.argmax(ba))])
    pre, Z = caches["outer"]
    m = _mask(d, spec, pre.names_)
    ctx = _context(d, pre.names_, m, spec, seed, mcfg)
    fm = spec.fit_grid(Z[:, m], ytr, ctx, [grid[best]])[0]
    return pre, m, fm, {"params": grid[best], "inner_score": float(scores[best]), "threshold": thr}


def data_fingerprint(d: CVData, cfg: dict, spec: ModelSpec) -> str:
    h = hashlib.sha256()
    h.update(np.ascontiguousarray(d.X).tobytes())
    h.update(d.y.tobytes())
    blob = [d.samples, d.unit, d.rank, sorted(d.restrict) if d.restrict else None, sorted(d.weight_of.items()),
            sorted(spec.weights.items()) if spec.weights is not None else None, sorted(d.category_of.items()),
            {k: cfg[k] for k in ("preprocessing", "evaluation", "models", "seed")}, vars(spec).get("use_weights"),
            spec.gene_filter.__name__ if spec.gene_filter else None, type(spec).__name__]
    h.update(json.dumps(blob, sort_keys=True, default=str).encode())
    return h.hexdigest()[:16]


def run_nested_cv(d: CVData, specs: list[ModelSpec], cfg: dict, cache_root: Path, seed: int, n_jobs: int = 1,
                  force: bool = False) -> dict[str, list[dict]]:
    """Evaluate every spec on identical outer splits. Finished folds are reused when data and settings match."""
    d = _prepare(d)
    splits = outer_splits(d.y, cfg["evaluation"], seed)
    dirs = {s.name: cache_root / f"{s.name}_{data_fingerprint(d, cfg, s)}" for s in specs}
    out: dict[str, list[dict]] = {}
    if force:
        for p in dirs.values():
            for f in p.glob("*.joblib"):
                f.unlink()
    for p in dirs.values():
        p.mkdir(parents=True, exist_ok=True)

    def todo(s, i):
        return not (dirs[s.name] / f"{s.name}__fold{i:03d}.joblib").exists()

    jobs = [(i, [s for s in specs if todo(s, i)]) for i in range(len(splits))]
    jobs = [(i, ss) for i, ss in jobs if ss]
    n_left = sum(len(ss) for _, ss in jobs)
    log.info("Nested CV: %d models x %d outer folds, %d fold fits to run (%d cached)", len(specs), len(splits), n_left,
             len(specs) * len(splits) - n_left)
    if jobs:
        t0 = time.time()
        par = joblib.Parallel(n_jobs=n_jobs, return_as="generator_unordered", max_nbytes="1M")
        gen = par(joblib.delayed(_fold_job_multi)(d, ss, i, *splits[i], cfg, seed, dirs) for i, ss in jobs)
        for k, _ in enumerate(gen, 1):
            if k % 5 == 0 or k == len(jobs):
                log.info("  outer folds finished: %d/%d (%.0f s)", k, len(jobs), time.time() - t0)
    for s in specs:
        out[s.name] = [joblib.load(dirs[s.name] / f"{s.name}__fold{i:03d}.joblib") for i in range(len(splits))]
    return out


def _fold_job_multi(d, specs, i, train, test, cfg, seed, dirs):
    import os

    from ..performance import disable_power_throttling
    disable_power_throttling()
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    caches: dict = {}
    from threadpoolctl import threadpool_limits
    with threadpool_limits(1):
        for s in specs:
            _run_one(d, s, i, train, test, cfg, seed, dirs[s.name], caches)
    return i


def _run_one(d, spec, i, train, test, cfg, seed, cache_dir, caches):
    f = cache_dir / f"{spec.name}__fold{i:03d}.joblib"
    if f.exists():
        return
    t0 = time.time()
    pre, m, fm, info = tune_and_fit(d, np.asarray(train), spec, cfg, seed + i, caches)
    Zte, Ztr = pre.transform(d.X[test])[:, m], caches["outer"][1][:, m]
    names = pre.names_[m]
    is_lr = fm.clf is not None and type(fm.clf).__name__ == "LogisticRegression"
    rec = {"model": spec.name, "outer_fold": i, "train": list(map(int, train)), "test": list(map(int, test)),
           "p": fm.predict_proba(Zte), "p_train": fm.predict_proba(Ztr), "info": info,
           "selected": list(names[fm.columns]), "representative": list(pre.representatives_[m][fm.columns]),
           "solver": {k: v for k, v in fm.info.items() if k != "en_coef"},
           "coef": fm.clf.coef_[0] if is_lr else None, "clf": fm.clf,
           "design_test": fm.design(Zte), "design_train": fm.design(Ztr),
           "n_candidates": int(m.sum()), "n_extra": 0 if fm.extra is None else fm.extra(Zte).shape[1],
           "seconds": time.time() - t0}
    tmp = f.with_suffix(".part")
    joblib.dump(rec, tmp, compress=3)
    tmp.replace(f)


def collect(results: dict[str, list[dict]], d: CVData) -> dict[str, pd.DataFrame]:
    """Fold metrics, out-of-fold predictions, pooled probabilities and chosen parameters."""
    folds, preds, params = [], [], []
    for name, recs in results.items():
        for r in recs:
            y = d.y[r["test"]]
            thr = r["info"]["threshold"]
            folds.append({"model": name, "outer_fold": r["outer_fold"], **compute(y, r["p"], thr),
                          "train_accuracy": compute(d.y[r["train"]], r["p_train"], thr)["accuracy"],
                          "n_selected": len(r["selected"]), "seconds": r["seconds"]})
            params.append({"model": name, "outer_fold": r["outer_fold"], **r["info"]["params"], "threshold": thr,
                           "inner_score": r["info"]["inner_score"], "n_selected": len(r["selected"]),
                           "converged": r["solver"].get("converged"), "kkt": r["solver"].get("kkt")})
            preds += [{"model": name, "outer_fold": r["outer_fold"], "sample": d.samples[j], "y": int(d.y[j]), "p": float(p)}
                      for j, p in zip(r["test"], r["p"])]
    preds_df = pd.DataFrame(preds)
    pooled = preds_df.groupby(["model", "sample"], sort=False).agg(y=("y", "first"), p=("p", "mean"), n=("p", "size")).reset_index()
    return {"folds": pd.DataFrame(folds), "predictions": preds_df, "pooled": pooled, "params": pd.DataFrame(params)}
