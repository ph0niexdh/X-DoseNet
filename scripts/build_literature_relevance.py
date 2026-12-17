"""Build data/annotations/literature_relevance.csv for B_g.

Usage:  python scripts/build_literature_relevance.py --papers "<folder with the reference PDFs>"

Rule: an X-linked gene gets one count per independent Turner syndrome source whose main text (references removed)
names its approved symbol. Sources that analysed GSE46687 or GSE126712 are excluded, because their gene lists
would carry information from the evaluation cohorts into the prior. A text mention is weak evidence of relevance;
B_g is therefore bounded (configs/model.yaml) and a snippet is stored for every count.
"""
import argparse
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd
from pypdf import PdfReader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from xdosenet.annotation.annotation_provenance import get_mapper, source_path  # noqa: E402
from xdosenet.annotation.genome_annotation import build_gene_table  # noqa: E402
from xdosenet.config import load_config  # noqa: E402

SOURCES = {
    "lvae050.pdf": ("Gravholt 2024 [1]", "10.1093/ejendo/lvae050"),
    "pone.0100076.pdf": ("Rajpathak 2014 [14]", "10.1371/journal.pone.0100076"),
    "ijms-26-00975.pdf": ("Byun 2025 [16]", "10.3390/ijms26030975"),
    "42003_2025_Article_7699.pdf": ("Suntharalingham 2025 [17]", "10.1038/s42003-025-07699-4"),
    "41525_2025_Article_467.pdf": ("Just 2025 [18]", "10.1038/s41525-025-00467-5"),
}
WORDLIKE = {"REST", "GK", "XK", "AR", "F8", "F9", "MID1", "NOX1", "SMS", "PIM2", "MAX", "TAZ", "CLIC2", "NHS", "XIC"}


def page_text(pdf: Path) -> str:
    """Text of every page; unreadable pages are retried with pdftotext and otherwise reported."""
    out = []
    for i, pg in enumerate(PdfReader(str(pdf)).pages, 1):
        try:
            out.append(pg.extract_text() or "")
        except Exception as e:  # pypdf raises several unrelated types on complex pages
            r = None
            if shutil.which("pdftotext"):
                r = subprocess.run(["pdftotext", "-f", str(i), "-l", str(i), str(pdf), "-"], capture_output=True)
            if r and r.returncode == 0:
                out.append(r.stdout.decode("utf-8", "replace"))
                print(f"  page {i} of {pdf.name}: read with pdftotext ({type(e).__name__} in pypdf)")
            else:
                print(f"  page {i} of {pdf.name}: NOT READ ({e})")
    return " ".join(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--papers", required=True)
    a = ap.parse_args()
    cfg = load_config()
    genes = build_gene_table(source_path(cfg, "gencode"), get_mapper(cfg))
    xs = [s for s in genes.index[genes["chromosome"] == "X"] if len(s) >= 3 and s not in WORDLIKE]
    rows = []
    for fn, (src, doi) in SOURCES.items():
        p = Path(a.papers) / fn
        if not p.exists():
            print(f"MISSING {fn}: not counted"); continue
        text = page_text(p)
        text = re.sub(r"\s+", " ", text)
        if re.search(r"GSE ?(46687|126712)", text):
            print(f"EXCLUDED {src}: uses an evaluation cohort"); continue
        cut = text.rfind(" References ")
        body = text[:cut] if cut > 0.4 * len(text) else text
        n = 0
        for s in xs:
            m = re.search(rf"(?<![A-Za-z0-9\-]){re.escape(s)}(?![A-Za-z0-9])", body)
            if m:
                rows.append({"symbol": s, "source": src, "doi": doi,
                             "snippet": body[max(0, m.start() - 60): m.end() + 60].strip()})
                n += 1
        print(f"{src}: {n} X-linked genes named")
    out = cfg.path("annotations") / "literature_relevance.csv"
    pd.DataFrame(rows).sort_values(["symbol", "source"]).to_csv(out, index=False, encoding="utf-8")
    print("wrote", out)


if __name__ == "__main__":
    main()
