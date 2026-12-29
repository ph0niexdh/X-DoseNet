"""Shared figure style: fixed entity colours, fonts, PNG+PDF export with source data."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

# Reference categorical palette (validated order); colour follows the entity, never its rank.
SLOTS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
MODEL_COLOR = {"LR": SLOTS[0], "RF": SLOTS[1], "SVM": SLOTS[2], "XGB": SLOTS[3], "LASSO": SLOTS[4], "RFE": SLOTS[5],
               "EN": SLOTS[6], "XDOSENET": SLOTS[7]}
MODEL_LABEL = {"LR": "Logistic regression", "RF": "Random forest", "SVM": "SVM (RBF)", "XGB": "XGBoost", "LASSO": "LASSO + LR",
               "RFE": "RFE + LR", "EN": "Elastic Net + LR", "XDOSENET": "X-DoseNet", "EN_noXIC": "Elastic Net, no XIC",
               "XD_noXIC": "X-DoseNet, no XIC"}
GROUP_COLOR = {"control": SLOTS[0], "TS": SLOTS[1]}
CATEGORY_COLOR = {"XIST": SLOTS[2], "PAR": SLOTS[7], "escape": SLOTS[1], "variable": SLOTS[3], "subject": SLOTS[0], "unresolved_X": "#8a8984",
                  "autosomal": "#b8b7b0", "other": "#d6d5cf"}
SEQ = "Blues"
DIV = matplotlib.colors.LinearSegmentedColormap.from_list("div", ["#2a78d6", "#f2f1ed", "#e34948"])
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"


class SkipFigure(RuntimeError):
    """A figure's inputs do not exist yet."""


def setup() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 10.5, "axes.titleweight": "bold",
        "axes.labelsize": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "legend.frameon": False, "legend.fontsize": 8, "figure.dpi": 110, "savefig.bbox": "tight", "lines.linewidth": 2,
        "pdf.fonttype": 42, "axes.axisbelow": True})


def save(fig, out: Path, stem: str, data: pd.DataFrame | dict | None, dpi: int) -> Path:
    (out / "png").mkdir(parents=True, exist_ok=True)
    (out / "pdf").mkdir(parents=True, exist_ok=True)
    src = out.parent / "figure_data"
    src.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "png" / f"{stem}.png", dpi=dpi)
    fig.savefig(out / "pdf" / f"{stem}.pdf")
    plt.close(fig)
    if isinstance(data, dict):
        data = pd.concat({k: v for k, v in data.items()}, names=["panel"]).reset_index(level=0)
    if data is not None:
        data.to_csv(src / f"{stem}.csv", index=data.index.name is not None)
    return out / "png" / f"{stem}.png"


def need(path: Path) -> Path:
    if not path.exists():
        raise SkipFigure(f"missing input {path.name}")
    return path
