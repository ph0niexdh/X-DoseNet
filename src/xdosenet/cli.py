"""Command-line interface:  python run.py --help"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Optional

import typer

from .config import ConfigError, load_config
from .ingestion.dataset_adapter import DataValidationError
from .ingestion.format_detection import AmbiguousOrientationError, UnsupportedFormatError
from .logging_config import configure_logging, get_logger

app = typer.Typer(add_completion=False, no_args_is_help=True, help="X-DoseNet: dosage-aware explainable ML for Turner syndrome transcriptomes.")
log = get_logger("cli")
STATE: dict = {}


@app.callback()
def common(verbose: bool = typer.Option(False, "--verbose", "-v", help="Debug output in the terminal."),
           config_dir: Optional[Path] = typer.Option(None, help="Folder with default.yaml, model.yaml, datasets.yaml."),
           results: Optional[Path] = typer.Option(None, help="Output folder (default: results/)."),
           seed: Optional[int] = typer.Option(None, help="Override the random seed (changes the experiment id)."),
           jobs: Optional[int] = typer.Option(None, "--jobs", "-j", help="Parallel worker processes (1 = serial; CPU only)."),
           experiment_id: Optional[str] = typer.Option(None, help="Label recorded in every manifest.")):
    ov: dict = {}
    if results:
        ov.setdefault("paths", {})["results"] = str(results)
    if seed is not None:
        ov["seed"] = seed
    if jobs is not None:
        ov["n_jobs"] = jobs
    if experiment_id:
        ov["experiment_id"] = experiment_id
    STATE.update(verbose=verbose, config_dir=config_dir, overrides=ov)


def _cfg(command: str):
    try:
        cfg = load_config(STATE.get("config_dir"), STATE.get("overrides"))
    except ConfigError as e:
        typer.secho(str(e), fg="red")
        raise typer.Exit(2)
    path = configure_logging(cfg.out("logs", "x").parent, command, STATE.get("verbose", False))
    from .performance import disable_power_throttling
    disable_power_throttling()
    log.info("X-DoseNet %s | seed %d | jobs %d | config %s | log %s", command, cfg.seed, cfg.n_jobs, cfg.model_hash(), path.name)
    return cfg


def _run(command: str, fn):
    cfg = _cfg(command)
    t0 = time.time()
    try:
        out = fn(cfg)
    except (DataValidationError, FileNotFoundError, ConfigError, UnsupportedFormatError, AmbiguousOrientationError) as e:
        log.error("%s", e)
        raise typer.Exit(1)
    except Exception:
        log.exception("%s failed; finished stages are kept and a rerun resumes from them", command)
        raise typer.Exit(1)
    log.info("%s finished in %.0f s", command, time.time() - t0)
    return out


@app.command()
def inspect(data: Path = typer.Option(Path("data/raw"), help="Folder to scan recursively."),
            no_hash: bool = typer.Option(False, help="Skip SHA-256 hashing (faster for huge folders).")):
    """Discover files, detect formats and write templates for new datasets."""
    def f(cfg):
        from .ingestion.discovery import discover, write_stanza_templates
        df = discover(data, not no_hash)
        out = cfg.out("reports", "data_inventory.csv")
        df.to_csv(out, index=False)
        for ds, g in df.groupby("dataset"):
            st = cfg.datasets.get(ds, {})
            log.info("%-12s role=%-20s files=%d formats=%s", ds, st.get("role", "NEW (no stanza)"), len(g), {k: int(v) for k, v in g["format"].value_counts().items()})
        for p in write_stanza_templates(cfg, df):
            log.warning("Edit %s, set its role and label rule, then run: python run.py prepare --dataset %s", p, p.stem)
        bad = df[df["format"] == "unsupported"]
        for _, r in bad.iterrows():
            log.warning("Unsupported: %s (%s)", r["file"], r["note"])
        log.info("Inventory: %s", out)
    _run("inspect", f)


@app.command()
def extract(data: Path = typer.Option(Path("data/raw")), dest: Path = typer.Option(Path("data/extracted")),
            max_member_mb: float = typer.Option(64.0, help="Members larger than this are logged and skipped."),
            decompress_gz: bool = typer.Option(False, help="Also decompress .gz members.")):
    """Safely extract TAR/ZIP archives (nested, no overwriting, logged)."""
    def f(cfg):
        from .ingestion.archive_handler import extract_all
        recs = extract_all(data, dest, cfg.out("logs", "x").parent, max_member_mb=max_member_mb, decompress_gz=decompress_gz)
        from collections import Counter
        log.info("Extraction actions: %s", dict(Counter(r.action for r in recs)))
    _run("extract", f)


@app.command()
def prepare(dataset: str = typer.Option(..., help="Dataset name from configs/datasets.yaml")):
    """Stage 1: ingest, label from GEO metadata, validate, QC, save."""
    def f(cfg):
        from .preprocessing.prepare import prepare as p
        p(cfg, dataset)
    _run("prepare", f)


@app.command()
def annotate(dataset: str = typer.Option("GSE46687"), rebuild: bool = typer.Option(False)):
    """Stage 3: gene coordinates, PAR, XCI status, blood evidence, S_g, B_g, w_g."""
    def f(cfg):
        from .annotation.annotation_provenance import build_annotation, load_annotation
        p = cfg.path("annotations") / "gene_annotation.csv"
        a = build_annotation(cfg) if rebuild or not p.exists() else load_annotation(cfg)
        from .ingestion.dataset_adapter import ExpressionDataset
        ds = ExpressionDataset.load(cfg.path("processed"), dataset)
        g = set(ds.var["gene"]) - {""}
        t = a[a.index.isin(g)]
        out = cfg.out("tables", dataset, "measured_gene_annotation.csv")
        t.to_csv(out)
        log.info("%s: %d measured genes annotated; categories %s", dataset, len(t), t["category"].value_counts().to_dict())
    _run("annotate", f)


@app.command("differential-expression")
def differential_expression(dataset: str = typer.Option("GSE46687")):
    """Stage 2: Welch (paper) and limma; descriptive only."""
    def f(cfg):
        from .differential_expression.stage import run_de
        from .evaluation.batch_diagnostics import run_batch_diagnostics
        run_de(cfg, dataset)
        run_batch_diagnostics(cfg, dataset)
    _run("differential-expression", f)


@app.command()
def train(dataset: str = typer.Option("GSE46687"), models: str = typer.Option("all", help="all, xdosenet, baseline or a comma list"),
          force: bool = typer.Option(False, help="Discard cached folds and refit.")):
    """E1-E5 (+FS-1, FS-2, XGBoost) in repeated nested CV, and the paper baseline."""
    def f(cfg):
        from .evaluation.baseline import run_baseline
        from .evaluation.experiments import run_specs
        from .models.registry import core_specs
        specs = core_specs()
        if models in ("all", "baseline"):
            run_baseline(cfg, dataset)
            if models == "baseline":
                return
        if models == "xdosenet":
            sel = {k: specs[k] for k in ("EN", "XDOSENET")}
        elif models == "all":
            sel = specs
        else:
            want = [m.strip().upper() for m in models.split(",")]
            bad = [m for m in want if m not in specs]
            if bad:
                raise DataValidationError(f"Unknown models {bad}; choose from {sorted(specs)}")
            sel = {k: specs[k] for k in want}
        run_specs(cfg, dataset, sel, "nested_cv" if models == "all" else f"nested_cv_{models.replace(',', '_')}", force,
                  "EN" if "EN" in sel else None)
    _run("train", f)


@app.command()
def ablation(dataset: str = typer.Option("GSE46687"), force: bool = typer.Option(False)):
    """E6 ablations and dosage-weight sensitivity."""
    def f(cfg):
        from .evaluation.ablation import run_ablation, run_sensitivity
        run_ablation(cfg, dataset, force)
        run_sensitivity(cfg, dataset, force)
    _run("ablation", f)


@app.command()
def permutation(dataset: str = typer.Option("GSE46687"), force: bool = typer.Option(False)):
    """E7 shuffled dosage-prior control."""
    def f(cfg):
        from .evaluation.permutation import run_permutation
        run_permutation(cfg, dataset, force)
    _run("permutation", f)


@app.command()
def explain(dataset: str = typer.Option("GSE46687")):
    """Stage 6: fold-wise SHAP on held-out and training rows."""
    def f(cfg):
        from .explainability.shap_analysis import run_explain
        run_explain(cfg, dataset)
    _run("explain", f)


@app.command()
def biology(dataset: str = typer.Option("GSE46687")):
    """Stage 7: GO/KEGG/Reactome ORA, GSEA, XCI-category tests, STRING network."""
    def f(cfg):
        from .biology.pathway_analysis import run_biology
        run_biology(cfg, dataset)
    _run("biology", f)


@app.command()
def validate(dataset: str = typer.Option("GSE126712"), train_dataset: Optional[str] = typer.Option(None, "--train"),
             override_lock: Optional[str] = typer.Option(None, help="Reason for repeating the one-time external test (recorded).")):
    """E8: freeze on the training cohort, then score the external cohort once."""
    def f(cfg):
        from .evaluation.external_validation import run_bridge, validate as v
        tr = train_dataset or next(n for n, s in cfg.datasets.items() if s.get("role") == "training")
        run_bridge(cfg, tr, dataset)
        v(cfg, dataset, tr, override_lock)
    _run("validate", f)


@app.command()
def reviewer(dataset: str = typer.Option("GSE46687"), external: str = typer.Option("GSE126712"),
             shuffles: int = typer.Option(1000, help="Shuffled priors per scheme for the fixed-hyperparameter E7."),
             skip_external: bool = typer.Option(False, help="Do not score the reviewer baselines on the external cohort.")):
    """Analyses added in response to peer review: simple baselines, 1,000-shuffle E7, transfer diagnostics."""
    def f(cfg):
        from .evaluation import reviewer as rv
        from .evaluation.permutation_fixed import run_permutation_fixed
        rv.run_internal(cfg, dataset)
        run_permutation_fixed(cfg, dataset, shuffles)
        rv.transfer_diagnostics(cfg, dataset, external)
        if not skip_external:
            lock = cfg.path("results") / "models" / dataset / f"E8_LOCK_{external}.json"
            reason = "reviewer-requested baselines (XIST alone, mean PAR1, Elastic Net on PAR + escape with w = 1)"
            if lock.exists() and reason in lock.read_text(encoding="utf-8"):
                log.info("[resume] reviewer baselines already scored on %s; not repeated", external)
            else:
                rv.run_external(cfg, dataset, external, reason)
    _run("reviewer", f)


@app.command()
def robustness(dataset: str = typer.Option("GSE46687"), external: str = typer.Option("GSE126712"),
               skip_external: bool = typer.Option(False, help="Do not compute the post-hoc rank score on the external cohort.")):
    """Pre-submission robustness: B_g = 1 and prior-source variants, learned weights, matched-k stability,
    grouped SHAP and a training-thresholded within-sample rank score (post hoc on the external cohort)."""
    def f(cfg):
        from .evaluation import robustness as rb
        rb.run_prior_robustness(cfg, dataset)
        rb.matched_k_stability(cfg, dataset)
        rb.grouped_shap(cfg, dataset)
        if not skip_external:
            lock = cfg.path("results") / "models" / dataset / f"E8_LOCK_{external}.json"
            reason = "post-hoc within-sample rank score of the frozen X-DoseNet signature (threshold from training)"
            if lock.exists() and reason in lock.read_text(encoding="utf-8"):
                log.info("[resume] rank score already computed on %s; not repeated", external)
            else:
                rb.rank_score_external(cfg, dataset, external, reason)
    _run("robustness", f)


@app.command("calibration-shift")
def calibration_shift(dataset: str = typer.Option("GSE46687"), external: str = typer.Option("GSE126712")):
    """Post hoc diagnostics of the external threshold failure (no model or threshold is changed)."""
    def f(cfg):
        from .evaluation.calibration_shift import run_shift
        run_shift(cfg, dataset, external)
    _run("calibration-shift", f)


@app.command("verify-external")
def verify(dataset: str = typer.Option("GSE46687"), external: str = typer.Option("GSE126712"),
           refit: bool = typer.Option(False, help="Also refit X-DoseNet and the Elastic Net and compare coefficients.")):
    """Reproduce the committed external results from the committed frozen models (for a fresh clone)."""
    def f(cfg):
        from .evaluation.calibration_shift import verify_external
        verify_external(cfg, dataset, external, refit)
    _run("verify-external", f)


@app.command()
def report(dataset: str = typer.Option("GSE46687"), external: Optional[str] = typer.Option("GSE126712")):
    """Figures, tables and the final summary report."""
    def f(cfg):
        from .reporting.experiment_report import build_report
        from .visualization.figures import make_all
        st = make_all(cfg)
        (cfg.out("reports", "figure_status.json")).write_text(json.dumps(st, indent=2), encoding="utf-8")
        md = build_report(cfg, dataset, external, st)
        from .reporting.html_report import build_html
        log.info("Report: %s and %s", md, build_html(cfg, Path(md)))
    _run("report", f)


@app.command("all")
def run_all(dataset: str = typer.Option("GSE46687"), external: Optional[str] = typer.Option("GSE126712"),
            skip_external: bool = typer.Option(False, help="Stop before the one-time external test.")):
    """Complete workflow. Finished stages are reused, so a failed run resumes where it stopped."""
    cfg = _cfg("all")
    from .annotation.annotation_provenance import build_annotation
    from .biology.pathway_analysis import run_biology
    from .config import read_manifest
    from .differential_expression.stage import run_de
    from .evaluation.ablation import run_ablation, run_sensitivity
    from .evaluation.baseline import run_baseline
    from .evaluation.batch_diagnostics import run_batch_diagnostics
    from .evaluation.experiments import run_specs
    from .evaluation.external_validation import run_bridge, validate as v
    from .evaluation.permutation import run_permutation
    from .explainability.shap_analysis import run_explain
    from .models.registry import core_specs
    from .preprocessing.prepare import prepare as prep
    from .reporting.experiment_report import build_report
    from .visualization.figures import make_all

    def once(stage, ds, fn):
        m = read_manifest(cfg, stage, ds)
        if m and m.get("config_hash") == cfg.model_hash() and m.get("status") == "completed":
            log.info("[resume] %s for %s already completed with this configuration", stage, ds)
            return
        fn()

    steps = [("annotation", lambda: (cfg.path("annotations") / "gene_annotation.csv").exists() or build_annotation(cfg))]
    for d in cfg.datasets:
        if cfg.datasets[d].get("role") != "unassigned":
            steps.append((f"prepare {d}", lambda d=d: once("prepare", d, lambda: prep(cfg, d))))
    steps += [("differential expression", lambda: once("differential-expression", dataset, lambda: run_de(cfg, dataset))),
              ("batch diagnostics", lambda: once("batch-diagnostics", dataset, lambda: run_batch_diagnostics(cfg, dataset))),
              ("paper baseline", lambda: once("baseline", dataset, lambda: run_baseline(cfg, dataset))),
              ("nested CV E1-E5", lambda: run_specs(cfg, dataset, core_specs(), "nested_cv", reference="EN")),
              ("ablation E6", lambda: run_ablation(cfg, dataset)), ("sensitivity", lambda: run_sensitivity(cfg, dataset)),
              ("permutation E7", lambda: run_permutation(cfg, dataset)), ("SHAP", lambda: run_explain(cfg, dataset)),
              ("biology", lambda: run_biology(cfg, dataset))]
    if external and not skip_external:
        steps += [("rank bridge", lambda: run_bridge(cfg, dataset, external)),
                  ("external validation E8", lambda: _validate_once(cfg, external, dataset, v))]
    from .evaluation import reviewer as rv, robustness as rb
    from .evaluation.permutation_fixed import run_permutation_fixed
    steps += [("reference baselines", lambda: rv.run_internal(cfg, dataset)),
              ("E7, 1,000 fixed-parameter shuffles", lambda: run_permutation_fixed(cfg, dataset, 1000)),
              ("robustness", lambda: (rb.run_prior_robustness(cfg, dataset), rb.matched_k_stability(cfg, dataset),
                                      rb.grouped_shap(cfg, dataset)))]
    if external and not skip_external:
        from .evaluation.calibration_shift import run_shift, verify_external
        steps += [("external results check", lambda: verify_external(cfg, dataset, external)),
                  ("calibration shift", lambda: run_shift(cfg, dataset, external))]
    steps.append(("figures and report", lambda: build_report(cfg, dataset, external, make_all(cfg))))
    failed = []
    for i, (label, fn) in enumerate(steps, 1):
        log.info("=== [%d/%d] %s ===", i, len(steps), label)
        t0 = time.time()
        try:
            fn()
            log.info("    done in %.0f s", time.time() - t0)
        except Exception as e:
            failed.append(label)
            log.exception("Step '%s' FAILED: %s", label, e)
            if label.startswith(("prepare", "annotation", "nested")):
                log.error("Later steps depend on this one; stopping. Fix the error and rerun 'all' to resume.")
                break
    if failed:
        log.error("Failed steps: %s", failed)
        raise typer.Exit(1)


def _validate_once(cfg, external, dataset, v):
    lock = cfg.path("results") / "models" / dataset / f"E8_LOCK_{external}.json"
    if lock.exists():
        log.info("[resume] external test already done once (%s); not repeated", lock.name)
        return
    v(cfg, external, dataset)


def main() -> None:
    try:
        app()
    except KeyboardInterrupt:
        sys.stderr.write("Interrupted; rerun the same command to resume.\n")
        sys.exit(130)
