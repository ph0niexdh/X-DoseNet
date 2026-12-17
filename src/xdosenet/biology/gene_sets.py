"""Gene-set libraries (GMT) with provenance."""
from __future__ import annotations

import io
import zipfile
from pathlib import Path

from ..annotation.annotation_provenance import source_path
from ..config import Config

LIBRARIES = {"GO_BP": "go_bp", "GO_CC": "go_cc", "GO_MF": "go_mf", "KEGG": "kegg", "Reactome": "reactome"}


def read_gmt(path: Path) -> dict[str, set[str]]:
    if path.suffix == ".zip":
        with zipfile.ZipFile(path) as z:
            text = z.read(next(n for n in z.namelist() if n.endswith(".gmt"))).decode("utf-8")
    else:
        text = path.read_text(encoding="utf-8")
    out = {}
    for line in io.StringIO(text):
        f = line.rstrip("\n").split("\t")
        if len(f) > 2:
            out[f[0]] = {g.split(",")[0].strip() for g in f[2:] if g.strip()}
    return out


def load_libraries(cfg: Config) -> tuple[dict[str, dict[str, set[str]]], list[str]]:
    libs, missing = {}, []
    for lib, key in LIBRARIES.items():
        p = source_path(cfg, key)
        if p.exists():
            libs[lib] = read_gmt(p)
        else:
            missing.append(lib)
    return libs, missing
