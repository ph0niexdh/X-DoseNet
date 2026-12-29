"""Robustness analyses for the pre-submission review.

1. Prior sensitivity (nested CV, identical outer folds):
   - B_g = 1 (S_g only), so no literature count can carry information from the study cohorts;
   - S_g rebuilt from blood calls only (scLinaX, Tomofuji 2024) and from catalogue calls only (no blood data).
2. Learned weights: a feature-weighted Elastic Net in the style of fwelnet (Tay et al. 2023). The penalty factors
   w_j(theta) = sum_l exp(z_l theta) / (p exp(z_j theta)) are learned from the same annotation features
   (XCI class indicators and the literature count) by alternating gradient steps on theta, instead of being fixed.
3. Matched-k stability: every model's path is followed until exactly k genes are kept, so Nogueira's index is
   compared at equal selection size.
4. Grouped (class-level) SHAP: per-sample SHAP values summed within an XCI class before averaging, which does not
   depend on how correlated genes inside a class share credit.
5. A within-sample rank score (singscore-style) built from the frozen X-DoseNet signature, with its threshold fixed
   on the training cohort. Applied to GSE126712 as a labelled post-hoc analysis (third recorded use); no model,
   gene or threshold is changed using external data.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

from ..annotation.annotation_provenance import load_annotation
from ..annotation.evidence_scoring import classify, penalty_weights, with_report_class
from ..config import Config, write_manifest
from ..feature_selection.dosage_weighted_elastic_net import fit, lambda_max
from ..feature_selection.stability import nogueira
from ..ingestion.dataset_adapter import DataValidationError, ExpressionDataset
from ..logging_config import get_logger
from ..models.registry import ablation_specs, core_specs, without_xist
from ..models.xdosenet import ElasticNetSpec, _finish
from .data import build_cv_data, load_training
from .experiments import cache_root, compare, run_specs
from .metrics import bootstrap_ci, compute
from .nested_cv import _mask, _prepare, run_nested_cv

log = get_logger("robustness")
NOTE = "pre-submission robustness analysis"
FOF_CLASSES = ("PAR", "escape", "variable", "subject", "unresolved_X")


# ----------------------------------------------------------------------------------------------- prior variants
def _wmap(genes, S, B, dcfg) -> dict[str, float]:
    w = penalty_weights(np.asarray(S, float), np.asarray(B, float), dcfg["kappa"], dcfg["w_min"])
    return {g: float(v) for g, v in zip(genes, w) if v < 1}


def prior_variants(cfg: Config) -> dict[str, tuple[str, dict[str, float]]]:
    """name -> (label, gene -> weight). Every variant is a function of annotation only, fixed before fitting."""
    a = load_annotation(cfg)
    dc = cfg["dosage"]
    thr, mn = dc["blood_xi_ratio_threshold"], dc["blood_min_samples"]
    out = {"B1": ("B_g = 1 (S_g only, no literature count)", _wmap(a.index, a["S"], np.ones(len(a)), dc))}
    # Blood-only S_g: PAR1 and XIST fixed at 1; any other X gene 1 if its blood Xi ratio is measured and >= threshold.
    measured = a["blood_xi_ratio"].notna() & (a["blood_n"].fillna(0) >= mn)
    sb = np.where(a["evidence_key"].isin(["par1", "xi_specific"]), 1.0,
                  np.where((a["chromosome"] == "X") & measured & (a["blood_xi_ratio"] >= thr), 1.0, 0.0))
    out["Sblood"] = ("S_g from blood scLinaX calls only", _wmap(a.index, sb, a["B"], dc))
    # Catalogue-only S_g: the same rules with every blood measurement removed.
    t = a.copy()
    t["blood_xi_ratio"], t["blood_n"] = np.nan, 0
    keys = [classify(r, thr, mn)[0] for _, r in t[t["chromosome"] == "X"].iterrows()]
    sc = pd.Series(0.0, index=a.index)
    sc.loc[t.index[t["chromosome"] == "X"]] = pd.Series(keys).map(dc["S"]).astype(float).to_numpy()
    out["Scatalogue"] = ("S_g from catalogue calls only (no blood data)", _wmap(a.index, sc, a["B"], dc))
    return out


# ------------------------------------------------------------------------------------------- learned weights
class FwelnetSpec(ElasticNetSpec):
    """Feature-weighted Elastic Net with penalty factors learned from features of features (Tay et al. 2023).

    z_j = indicators of the XCI classes PAR, escape, variable, subject and unresolved X, plus n_sources / 4.
    For each lambda on the path: up to `n_alt` alternations of (fit beta at the current weights; one backtracking
    gradient step on log sum_j w_j(theta) |beta_j|). theta is warm-started along the path. As in Eq. (4), the
    weights multiply the L1 term only.
    """

    def __init__(self, name, label, n_sources: dict[str, int], n_alt: int = 5, **kw):
        super().__init__(name, label, use_weights=False, **kw)
        self.n_sources, self.n_alt = dict(n_sources), n_alt

    def _fof(self, ctx) -> np.ndarray:
        cat = np.asarray(ctx.categories, dtype=object)
        F = [(cat == c).astype(float) for c in FOF_CLASSES]
        F.append(np.array([min(self.n_sources.get(g, 0), 4) / 4 for g in ctx.names], float))
        return np.column_stack(F)

    @staticmethod
    def _weights(Zf, theta):
        e = np.exp(np.clip(Zf @ theta, -30, 30))
        return e.sum() / (len(e) * e)

    def _theta_step(self, Zf, theta, P):
        """One backtracking gradient step on log g(theta), g = sum_j w_j P_j (scale-free)."""
        if not (P > 0).any():
            return theta

        def logg(t):
            return float(np.log(np.sum(self._weights(Zf, t) * P)))

        e = np.exp(np.clip(Zf @ theta, -30, 30))
        w = e.sum() / (len(e) * e)
        zbar = (e[:, None] * Zf).sum(0) / e.sum()
        grad = ((w * P)[:, None] * (zbar - Zf)).sum(0) / np.sum(w * P)
        f0, t = logg(theta), 1.0
        while t > 1e-4:
            new = theta - t * grad
            if logg(new) <= f0 - 0.5 * t * grad @ grad:
                return new
            t /= 2
        return theta

    def fit_grid(self, Z, y, ctx, grid):
        en = ctx.cfg["elastic_net"]
        Zf = self._fof(ctx)
        paths = {}
        full = ctx.cfg["elastic_net"]["lambda_ratio"]
        for a in sorted({g["alpha"] for g in grid}):
            need = {g["lambda_ratio"] for g in grid if g["alpha"] == a}
            rs = sorted({r for r in full if r >= min(need)} | need, reverse=True)
            lm = lambda_max(Z, y, a, np.ones(Z.shape[1]))
            theta, beta, b0 = np.zeros(Zf.shape[1]), None, None
            for r in rs:
                for _ in range(self.n_alt):
                    w = self._weights(Zf, theta)
                    res = fit(Z, y, r * lm, a, w, beta, b0, en["tol"], en["max_iter"])
                    beta, b0 = res.beta, res.intercept
                    new = self._theta_step(Zf, theta, a * np.abs(beta))
                    if np.max(np.abs(new - theta)) < 1e-3:
                        theta = new
                        break
                    theta = new
                w = self._weights(Zf, theta)
                res = fit(Z, y, r * lm, a, w, beta, b0, en["tol"], en["max_iter"])
                beta, b0 = res.beta, res.intercept
                paths[a, r] = (res, theta.copy())
        out = []
        for g in grid:
            res, th = paths[g["alpha"], g["lambda_ratio"]]
            info = {"kkt": res.kkt, "converged": res.converged, "n_iter": res.n_iter, "lambda": res.lam,
                    "theta": dict(zip([*FOF_CLASSES, "n_sources"], np.round(th, 4))), "en_coef": res.beta[res.selected]}
            out.append(_finish(Z, y, res.selected, g["C"], ctx, info))
        return out


def robustness_specs(cfg: Config) -> dict:
    a = load_annotation(cfg)
    nsrc = a["n_sources"][a["n_sources"] > 0].astype(int).to_dict()
    s = []
    for key, (label, wm) in prior_variants(cfg).items():
        s.append(ElasticNetSpec(f"XD_{key}", f"X-DoseNet, {label}", True, weights=wm))
        s.append(ElasticNetSpec(f"XD_{key}_noXIC", f"X-DoseNet, {label}, without XIST/TSIX/JPX", True, weights=wm,
                                gene_filter=without_xist))
    s.append(FwelnetSpec("FWEL", "Feature-weighted EN, weights learned from the annotation (fwelnet-style)", nsrc))
    s.append(FwelnetSpec("FWEL_noXIC", "Feature-weighted EN (fwelnet-style), without XIST/TSIX/JPX", nsrc,
                         gene_filter=without_xist))
    return {m.name: m for m in s}


PAIRS = [(f"XD_{k}{x}", f"EN{x}") for k in ("B1", "Sblood", "Scatalogue") for x in ("", "_noXIC")] + \
        [("FWEL", "EN"), ("FWEL_noXIC", "EN_noXIC"), ("XDOSENET", "FWEL"), ("XD_noXIC", "FWEL_noXIC")]


def run_prior_robustness(cfg: Config, name: str, force: bool = False) -> dict:
    d, _ = build_cv_data(cfg, name)
    core = {**core_specs(), **ablation_specs()}
    keep = {k: core[k] for k in ("XDOSENET", "EN", "XD_noXIC", "EN_noXIC")}
    base = run_nested_cv(d, list(keep.values()), cfg.raw, cache_root(cfg, name), cfg.seed, cfg.n_jobs)
    out = run_specs(cfg, name, robustness_specs(cfg), "robustness", force, "XDOSENET", d, base)
    tdir = cfg.out("tables", name, "x").parent
    folds = pd.read_csv(tdir / "robustness_folds.csv")
    pooled = pd.read_csv(tdir / "robustness_pooled_probabilities.csv")
    stab = pd.read_csv(tdir / "robustness_stability.csv").set_index("model")
    rows = []
    for a, b in PAIRS:
        c = compare(cfg, {"folds": folds[folds["model"].isin([a, b])], "pooled": pooled[pooled["model"].isin([a, b])]}, b)
        c = c[c["model"] == a].copy()
        for k in ("stability", "low", "high", "mean_size"):
            c[f"{k}_model"], c[f"{k}_reference"] = stab.loc[a, k], stab.loc[b, k]
        rows.append(c)
    pd.concat(rows).assign(note=NOTE).to_csv(tdir / "robustness_matched_comparisons.csv", index=False)
    # Learned theta per outer fold (FWEL models).
    th = [{"model": m, "outer_fold": r["outer_fold"], **r["solver"].get("theta", {})}
          for m in ("FWEL", "FWEL_noXIC") for r in out["results"][m]]
    pd.DataFrame(th).to_csv(tdir / "robustness_fwelnet_theta.csv", index=False)
    return out


# ----------------------------------------------------------------------------------------- matched-k stability
def _topk_fold(d, spec, rec, cfg, ks, ratios):
    from ..models.base import FoldContext  # noqa: F401  (import keeps worker pickling simple)
    from .nested_cv import _context
    tr = np.asarray(rec["train"])
    pre = d.preprocessor().fit(d.X[tr])
    Z = pre.transform(d.X[tr])
    m = _mask(d, spec, pre.names_)
    ctx = _context(d, pre.names_, m, spec, cfg["seed"], cfg["models"])
    w = ctx.weights if getattr(spec, "use_weights", False) else np.ones(int(m.sum()))
    a = rec["info"]["params"]["alpha"]
    Zm, y = Z[:, m], d.y[tr]
    lm = lambda_max(Zm, y, a, w)
    beta = b0 = None
    out, left = {}, sorted(ks)
    for r in ratios:
        res = fit(Zm, y, r * lm, a, w, beta, b0, cfg["models"]["elastic_net"]["tol"], cfg["models"]["elastic_net"]["max_iter"])
        beta, b0 = res.beta, res.intercept
        nz = np.flatnonzero(beta)
        while left and len(nz) >= left[0]:
            k = left.pop(0)
            top = nz[np.argsort(-np.abs(beta[nz]), kind="stable")[:k]]
            out[k] = list(ctx.names[top])
        if not left:
            break
    return out, int(m.sum())


def matched_k_stability(cfg: Config, name: str, ks=(5, 10, 15, 20)) -> pd.DataFrame:
    d, _ = build_cv_data(cfg, name)
    d = _prepare(d)
    core = {**core_specs(), **ablation_specs()}
    specs = [core[k] for k in ("XDOSENET", "EN", "XD_noXIC", "EN_noXIC")]
    res = run_nested_cv(d, specs, cfg.raw, cache_root(cfg, name), cfg.seed, cfg.n_jobs)
    ratios = np.geomspace(1.0, 0.002, 90)
    rows = []
    for s in specs:
        par = joblib.Parallel(n_jobs=cfg.n_jobs)
        got = par(joblib.delayed(_topk_fold)(d, s, r, cfg.raw, ks, ratios) for r in res[s.name])
        n = got[0][1]
        for k in ks:
            sets = [g[0].get(k) for g in got]
            ok = [x for x in sets if x is not None]
            st = nogueira(ok, n) if len(ok) == len(sets) else {"stability": np.nan, "low": np.nan, "high": np.nan}
            rows.append({"model": s.name, "k": k, "folds_reaching_k": len(ok), **st, "n_candidates": n})
    t = pd.DataFrame(rows).assign(note=f"{NOTE}; each fold's path followed at its tuned alpha until k genes are kept")
    t.to_csv(cfg.out("tables", name, "robustness_matched_k_stability.csv"), index=False)
    log.info("Stability at matched selection size\n%s", t.drop(columns="note").round(3).to_string(index=False))
    return t


# --------------------------------------------------------------------------------------------- grouped SHAP
def grouped_shap(cfg: Config, name: str, models=("XDOSENET", "XD_noXIC", "EN", "EN_noXIC")) -> pd.DataFrame:
    a = with_report_class(load_annotation(cfg))
    sdir = cfg.path("results") / "tables" / name / "shap"
    rows = []
    for m in models:
        f = sdir / f"{m}_per_sample_held_out.csv"
        if not f.exists():
            continue
        s = pd.read_csv(f)
        s["category"] = s["gene"].map(a["category"]).fillna("other")
        # Average over every held-out (fold, sample) pair; a class with no selected gene contributes 0 there.
        g = s.groupby(["outer_fold", "sample", "category"])["shap"].sum().abs().unstack(fill_value=0).mean()
        gene = s.assign(a=s["shap"].abs()).groupby(["outer_fold", "sample", "category"])["a"].sum().unstack(fill_value=0).mean()
        for c in g.index:
            rows.append({"model": m, "category": c, "grouped_mean_abs_shap": g[c], "grouped_share": g[c] / g.sum(),
                         "sum_of_gene_mean_abs_shap": gene[c], "gene_share": gene[c] / gene.sum()})
    t = pd.DataFrame(rows).assign(note=f"{NOTE}; grouped SHAP = |sum of member SHAP values| per held-out sample")
    t.to_csv(cfg.out("tables", name, "robustness_grouped_shap.csv"), index=False)
    log.info("Grouped SHAP\n%s", t.drop(columns="note").round(3).to_string(index=False))
    return t


# ------------------------------------------------------------------------------------- platform-robust score
def _rank_fraction(M: np.ndarray) -> np.ndarray:
    """Within-sample ranks scaled to (0, 1]; ties (for example RNA-seq zeros) get their average rank."""
    return np.vstack([rankdata(r, method="average") / len(r) for r in M])


def _score(R: pd.DataFrame, up: list[str], down: list[str]) -> np.ndarray:
    u = R[up].mean(axis=1) if up else 0.0
    dn = R[down].mean(axis=1) if down else 0.0
    return np.asarray(u - dn, float)


def rank_score_external(cfg: Config, train: str, external: str, reason: str) -> pd.DataFrame:
    if cfg.dataset(external).get("role") != "external_validation":
        raise DataValidationError(f"{external} is not an external validation cohort.")
    lock = cfg.out("models", train, f"E8_LOCK_{external}.json")
    rec = json.loads(lock.read_text(encoding="utf-8"))
    prior = [r for r in rec["runs"] if r.get("reason") == reason]
    retry = bool(prior) and str(prior[-1].get("status", "")).startswith("attempt 1 stopped")
    if prior and not retry:
        raise DataValidationError(f"Already run with this reason ({lock}).")
    bundle = joblib.load(cfg.path("results") / "models" / train / f"frozen_for_{external}.joblib")
    ext = ExpressionDataset.load(cfg.path("processed"), external).included
    lg = load_training(cfg, train, "log2")
    v = lg.var[lg.var["gene"] != ""].assign(m=lg.X.mean())
    rep = v.sort_values("m", ascending=False).drop_duplicates("gene")
    G = lg.X[rep.index]
    G.columns = rep["gene"].to_numpy()
    genes = sorted(set(G.columns) & set(ext.var["gene"]) - {""})
    Rt = pd.DataFrame(_rank_fraction(G[genes].to_numpy(float)), index=G.index, columns=genes)
    Re = pd.DataFrame(_rank_fraction(ext.X[genes].to_numpy(float)), index=ext.X.index, columns=genes)
    sigs = {}
    for n in ("XDOSENET", "XD_noXIC"):
        mb = bundle["models"][n]
        sel = list(mb["selected"])
        coef = mb["fitted"].clf.coef_[0][: len(sel)]
        sigs[n] = ([g for g, c in zip(sel, coef) if c > 0], [g for g, c in zip(sel, coef) if c < 0])
    # Record the use before scoring.
    if retry:  # the recorded attempt failed before writing output; this completes that same recorded use
        prior[-1]["retry_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    else:
        rec["runs"].append({"utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "reason": reason,
                        "models": [f"rank_score_{n}" for n in sigs], "signatures": {n: {"up": u, "down": dn} for n, (u, dn) in sigs.items()}})
    lock.write_text(json.dumps(rec, indent=2), encoding="utf-8")
    rows = []
    for n, (up, down) in sigs.items():
        st, se = _score(Rt, up, down), _score(Re, up, down)
        thr = float((st[lg.y == 1].mean() + st[lg.y == 0].mean()) / 2)  # training cohort only
        # Training score is higher for TS when up-genes rise; orient so that a higher score means TS.
        sign = 1.0 if st[lg.y == 1].mean() > st[lg.y == 0].mean() else -1.0
        p_e = (sign * (se - thr) > 0).astype(float)
        p_t = (sign * (st - thr) > 0).astype(float)
        r = {"signature": n, "n_up": len(up), "n_down": len(down), "threshold_from_training": thr,
             "training_balanced_accuracy": compute(lg.y, p_t, 0.5)["balanced_accuracy"],
             "training_roc_auc": roc_auc_score(lg.y, sign * st), "external_roc_auc": roc_auc_score(ext.y, sign * se)}
        mt = compute(ext.y, p_e, 0.5)
        r.update({f"external_{k}": mt[k] for k in ("balanced_accuracy", "recall", "specificity")})
        r["external_ba_ci_low"], r["external_ba_ci_high"] = bootstrap_ci(ext.y, p_e, "balanced_accuracy",
                                                                         cfg["evaluation"]["bootstrap"], cfg.seed)
        r["external_control_score_mean"], r["external_ts_score_mean"] = se[ext.y == 0].mean(), se[ext.y == 1].mean()
        r["training_control_score_mean"], r["training_ts_score_mean"] = st[lg.y == 0].mean(), st[lg.y == 1].mean()
        rows.append(r)
    out = pd.DataFrame(rows).assign(note=f"{NOTE}; post hoc; third recorded use of {external}; threshold from training only")
    tdir = cfg.out("tables", external, "x").parent
    out.to_csv(tdir / "external_rank_score.csv", index=False)
    write_manifest(cfg, "robustness-rank-score", external, [tdir / "external_rank_score.csv"], {"reason": reason})
    log.info("Within-sample rank score on %s\n%s", external, out.drop(columns="note").round(3).T.to_string())
    return out
