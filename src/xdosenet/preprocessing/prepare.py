"""Stage 1 driver: ingest, label, validate, QC and save one dataset."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..annotation.annotation_provenance import get_mapper
from ..config import Config, sha256_file, write_manifest
from ..ingestion.compatibility import compatibility_report
from ..ingestion.dataset_adapter import DataValidationError, ExpressionDataset
from ..ingestion.format_detection import detect_format, detect_id_type, detect_scale
from ..ingestion.geo_loader import cel_scan_dates, read_rsem_tar, read_series_matrix, read_soft
from ..ingestion.matrix_loader import load_de_table, load_matrix
from ..ingestion.sequencing_loader import FASTQ_HELP
from ..logging_config import get_logger
from .gene_mapping import map_generic, map_gpl570, mapping_report
from .metadata_parser import assign_groups
from .normalization import normalization_state, sample_distribution_table
from .quality_control import batch_audit, flag_outliers, run_pca
from .sample_validation import cross_check_labels, find_duplicates, require_resolved
from .transformation import log2p1

log = get_logger("prepare")


def _raw(cfg: Config, name: str | None) -> Path | None:
    if not name:
        return None
    p = cfg.path("raw") / name
    if not p.exists() and name.endswith(".gz") and (cfg.path("raw") / name[:-3]).exists():
        p = cfg.path("raw") / name[:-3]
    if not p.exists():
        raise FileNotFoundError(f"Expected file is missing: {p}")
    return p


def prepare(cfg: Config, name: str) -> ExpressionDataset | None:
    """Prepare one dataset according to its stanza."""
    st = cfg.dataset(name)
    if st.get("role", "unassigned") == "unassigned":
        raise DataValidationError(f"{name}: choose its role in the dataset stanza first (training, internal_validation, "
                                  "external_validation or context). Nothing is assigned automatically.")
    adapter = st.get("adapter", "auto")
    if adapter == "context":
        _prepare_context(cfg, name, st)
        return None
    log.info("Preparing %s (role: %s)", name, st["role"])
    fn = {"geo_array": _geo_array, "geo_rsem": _geo_rsem, "auto": _auto}.get(adapter)
    if fn is None:
        raise DataValidationError(f"{name}: unknown adapter '{adapter}'.")
    X, meta, var, platform, files, soft_meta = fn(cfg, name, st)
    report = assign_groups(meta, st["label"], name, cfg.config_dir / "label_overrides.csv")
    tdir = cfg.out("tables", name, "x").parent
    report.to_csv(tdir / "sample_report.csv", index=False)
    checks = cross_check_labels(report, meta, st["label"], soft_meta)
    checks.to_csv(tdir / "label_cross_checks.csv", index=False)
    require_resolved(report, checks, name)
    for c in ("scan_date", "char_individual"):
        if c in meta:
            report[c] = meta[c].astype(str)
    extra = [c for c in meta if c.startswith("char_") and c not in report]
    report = report.join(meta[extra])
    X = X.loc[report.index.intersection(X.index, sort=False)]
    absent = report.index.difference(X.index)
    if len(absent):
        n_inc = int((report.loc[absent, "status"] == "included").sum())
        if n_inc:
            raise DataValidationError(f"{name}: {n_inc} included samples have no expression data.")
        log.info("%d metadata records have no expression (other assays); excluded", len(absent))
    obs = report.loc[X.index]
    info = detect_scale(X.to_numpy())
    norm = normalization_state(X)
    log.info("Value scale: %s (%s); declared: %s", info["scale"], info["reason"], st.get("declared_scale"))
    if st.get("declared_scale") in ("linear", "tpm") and info["scale"] not in ("linear", "raw_counts"):
        raise DataValidationError(f"{name}: declared {st['declared_scale']} but the data look {info['scale']}.")
    dup = find_duplicates(X, obs, cfg["qc"]["duplicate_correlation"])
    dup.to_csv(tdir / "duplicates.csv", index=False)
    if len(dup):
        log.warning("%d possible duplicates; see duplicates.csv", len(dup))
    X.columns.name = var.index.name = "feature"
    ds = ExpressionDataset(name, X, obs, var, platform,
                           {"files": {f.name: sha256_file(f) for f in files}, "scale_check": info, "normalization": norm},
                           scale=info["scale"], role=st["role"])
    ds.log("ingested", samples=len(X), features=X.shape[1], stored_scale=info["scale"])
    ds.log("labelled", rule=st["label"], groups=obs["group"].value_counts().to_dict())
    inc = ds.included
    counts = inc.obs["group"].value_counts().to_dict()
    exp = st.get("expected", {})
    diffs = {k: (exp[k], counts.get(k)) for k in ("TS", "control") if k in exp and exp[k] != counts.get(k)}
    if "features" in exp and exp["features"] != X.shape[1]:
        diffs["features"] = (exp["features"], X.shape[1])
    for k, (e, g) in diffs.items():
        log.warning("%s: paper reports %s=%s, the deposited data give %s", name, k, e, g)
    mapping_report(var).to_csv(tdir / "gene_mapping_report.csv", index=False)
    audit = _qc(cfg, inc, tdir, st)
    ds.save(cfg.path("processed"))
    ref = None
    trains = [n for n, s in cfg.datasets.items() if s.get("role") == "training"]
    if st["role"] != "training" and trains and (cfg.path("processed") / trains[0] / "meta.json").exists():
        ref = ExpressionDataset.load(cfg.path("processed"), trains[0])
    comp = compatibility_report(ds, ref, st)
    (tdir / "compatibility.json").write_text(json.dumps(comp, indent=2, default=str), encoding="utf-8")
    log.info("Groups: %s; mapped genes: %d; permitted roles: %s", counts, comp["distinct_genes"], comp["permitted_roles"])
    for msg in comp["issues"]:
        log.warning("Compatibility: %s", msg)
    if not comp["role_is_permitted"]:
        log.warning("%s: the chosen role '%s' is not supported by the compatibility check (see compatibility.json). "
                    "Downstream commands that need that role will refuse to run until it is resolved.", name, ds.role)
    write_manifest(cfg, "prepare", name, sorted(tdir.glob("*.csv")),
                   {"groups": counts, "paper_vs_data": diffs, "scale": info, "normalization": norm,
                    "batch_completely_confounded": audit.get("completely_confounded"), "n_duplicates": len(dup),
                    "input_files": ds.provenance["files"]})
    return ds


def _geo_array(cfg, name, st):
    sm, sf, tar = (_raw(cfg, st.get(k)) for k in ("series_matrix", "soft", "raw_tar"))
    X, meta, series = read_series_matrix(sm)
    if X is None:
        raise DataValidationError(f"{name}: series matrix has no expression table.")
    soft = read_soft(sf)
    pid = st["platform"]
    if pid not in soft["platform_tables"]:
        raise DataValidationError(f"{name}: no {pid} annotation table in {sf.name}.")
    var = map_gpl570(soft["platform_tables"][pid], get_mapper(cfg)).reindex(X.columns)
    if var["map_status"].isna().any():
        raise DataValidationError(f"{name}: {int(var['map_status'].isna().sum())} features are not in {pid}.")
    if tar:
        meta = meta.join(cel_scan_dates(tar))
    return X, meta, var, {"id": pid, "title": soft["platforms"][pid].get("title", [""])[0]}, \
        [f for f in (sm, sf, tar) if f], soft["samples"]


def _geo_rsem(cfg, name, st):
    sf, tar = _raw(cfg, st["soft"]), _raw(cfg, st["raw_tar"])
    soft = read_soft(sf)
    X = read_rsem_tar(tar, st.get("rsem_value", "TPM"))
    var = map_generic(X.columns, st["id_type"], get_mapper(cfg))
    # TPM is additive, so transcripts of one gene (including the PAR copies on X and Y) are summed per symbol.
    ok = var["gene"] != ""
    G = X.loc[:, ok.to_numpy()].T.groupby(var.loc[ok, "gene"].to_numpy()).sum().T
    n_par_y = int(X.columns.str.startswith("ENSGR").sum())
    log.info("%d of %d RSEM features map to %d genes (%d PAR Y copies added to X)", ok.sum(), len(ok), G.shape[1], n_par_y)
    var_g = pd.DataFrame({"gene": G.columns, "map_status": "unique", "map_source": "ensembl"}, index=G.columns)
    return G, soft["samples"], var_g, {"id": st["platform"], "value": st.get("rsem_value", "TPM")}, [sf, tar], soft["samples"]


def _auto(cfg, name, st):
    p = _raw(cfg, st.get("expression_file"))
    if p is None:
        raise DataValidationError(f"{name}: set expression_file in its stanza.\n{FASTQ_HELP}")
    kind = detect_format(p)
    if kind == "geo_series_matrix":
        X, meta, _ = read_series_matrix(p)
        if X is None:
            raise DataValidationError(f"{name}: {p.name} holds metadata only; supply an expression_file.")
    else:
        X = load_matrix(p, st.get("orientation"), st.get("drop_columns"), st.get("sheet", 0), get_mapper(cfg).approved)
        mp = _raw(cfg, st.get("metadata_file"))
        if mp is None:
            raise DataValidationError(f"{name}: set metadata_file (first column = sample IDs, plus the label field).")
        if detect_format(mp) == "geo_soft":
            meta = read_soft(mp)["samples"]
        else:
            meta = (pd.read_excel(mp, index_col=0, dtype=str) if mp.suffix in (".xlsx", ".xls")
                    else pd.read_csv(mp, sep=None, engine="python", index_col=0, dtype=str)).fillna("")
        meta.index = meta.index.astype(str)
        miss = X.index.difference(meta.index)
        if len(miss):
            raise DataValidationError(f"{name}: {len(miss)} expression samples have no metadata, e.g. {list(miss[:3])}.")
    idt = st.get("id_type") or detect_id_type(X.columns)[0]
    if idt in ("unknown", "affy_probe"):
        raise DataValidationError(f"{name}: identifier type '{idt}' needs an explicit id_type and platform annotation "
                                  "(use adapter geo_array with a SOFT file for Affymetrix probes).")
    if X.columns.duplicated().any():
        raise DataValidationError(f"{name}: {int(X.columns.duplicated().sum())} duplicated feature identifiers.")
    return X, meta, map_generic(X.columns, idt, get_mapper(cfg)), {"id": st.get("platform")}, [p], None


def _qc(cfg: Config, inc: ExpressionDataset, tdir: Path, st: dict) -> dict:
    external = inc.role == "external_validation"
    X = inc.X.fillna(inc.X.median())
    if inc.scale in ("linear", "raw_counts"):
        Xl, _ = log2p1(X, st.get("declared_scale"))
    else:
        Xl = X
    sample_distribution_table(Xl).to_csv(tdir / "sample_distributions.csv")
    audit = batch_audit(inc.obs)
    if audit["available"]:
        audit["by_date"].to_csv(tdir / "batch_by_scan_date.csv")
        if audit["completely_confounded"]:
            log.warning("BATCH: every scan date contains a single group, so group and scan batch cannot be separated.")
    if external:
        log.info("External cohort: only label-free distributions are written before the frozen test.")
        return audit
    for tag, M in (("linear", X), ("log2", Xl)):
        if tag == "linear" and inc.scale not in ("linear", "raw_counts"):
            continue
        sc, ev = run_pca(M)
        sc.join(inc.obs[["group", "karyotype"]]).to_csv(tdir / f"pca_{tag}.csv")
        pd.Series(ev, index=[f"PC{i+1}" for i in range(len(ev))], name="explained").to_csv(tdir / f"pca_{tag}_variance.csv")
        C = pd.DataFrame(np.corrcoef(M.to_numpy()), index=M.index, columns=M.index)
        C.to_csv(tdir / f"correlation_{tag}.csv")
        o = flag_outliers(sc, C, cfg["qc"]["outlier_robust_z"])
        o.join(inc.obs["group"]).to_csv(tdir / f"outliers_{tag}.csv")
        log.info("%s: PC1 %.1f%%, PC2 %.1f%%; r in [%.3f, 1]; flagged: %s", tag, 100 * ev[0], 100 * ev[1],
                 C.to_numpy().min(), list(o.index[o["flagged"]]) or "none")
    return audit


def _prepare_context(cfg: Config, name: str, st: dict) -> None:
    """Context datasets contribute published contrasts only; their samples never reach training."""
    tdir = cfg.out("tables", name, "x").parent
    mapper = get_mapper(cfg)
    if st.get("soft"):
        read_soft(_raw(cfg, st["soft"]))["samples"].to_csv(tdir / "sample_metadata.csv")
    if st.get("series_matrix"):
        read_series_matrix(_raw(cfg, st["series_matrix"]))[1].to_csv(tdir / "sample_metadata.csv")
    parts = []
    for fn, t in st["de_tables"].items():
        df = load_de_table(_raw(cfg, fn))
        syms = [mapper.resolve(v, t["id_type"])[0] or "" for v in df[t["feature"]].astype(str)]
        for cname, c in t["contrasts"].items():
            parts.append(pd.DataFrame({"gene": syms, "contrast": cname, "log2_fold_change": df[c["lfc"]], "padj": df[c["padj"]]}))
    out = pd.concat(parts)
    out = out[out["gene"] != ""].dropna(subset=["log2_fold_change"])
    n_dup = int(out.duplicated(["contrast", "gene"]).sum())
    out = out.sort_values("padj").drop_duplicates(["contrast", "gene"])
    out.to_csv(tdir / "context_de.csv", index=False)
    n_meta = len(pd.read_csv(tdir / "sample_metadata.csv"))
    comp = {"dataset": name, "role": "context", "n_samples_total": n_meta, "tissue": st["tissue"],
            "organism": st["organism"], "platform": st["platform"], "contrasts": sorted(out["contrast"].unique()),
            "genes": int(out["gene"].nunique()), "duplicate_gene_rows_collapsed": n_dup, "permitted_roles": ["context"],
            "why": "non-blood cultured cells with replicate cultures from few donors; precomputed statistics are not samples"}
    (tdir / "compatibility.json").write_text(json.dumps(comp, indent=2), encoding="utf-8")
    write_manifest(cfg, "prepare", name, [tdir / "context_de.csv"], {"compatibility": comp})
    log.info("%s: context only; %d genes in %s", name, comp["genes"], comp["contrasts"])
