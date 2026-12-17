"""Self-contained HTML version of the final summary report (converted from the Markdown; figures embedded)."""
from __future__ import annotations

import base64
import html
import io
import re
from pathlib import Path

from ..config import Config

# Figures shown after each numbered section of the Markdown report.
FIGURES = {
    "1": [("fig01_architecture", "The seven stages; dashed boxes stayed untouched until the pipeline was frozen.")],
    "3": [("fig02_sample_distribution", "Group sizes and the CEL scan dates behind the batch problem."),
          ("fig28_batch_diagnostics", "Negative controls: probes with no human biology still predict karyotype.")],
    "4": [("fig12_model_comparison", "Left: the paper's fixed baseline reproduced. Right: the leakage-free nested CV.")],
    "5": [("fig13_roc_curves", "Pooled out-of-fold ROC curves, averaged over five repeats."),
          ("fig15_confusion_matrices", "Confusion matrices at the 0.5 threshold.")],
    "6": [("fig18_xdosenet_vs_elastic_net", "Matched comparison on identical outer folds, with and without XIST/TSIX/JPX."),
          ("fig19_dosage_ablation", "E6 ablations: removing PAR/escape/variable genes removes the gain."),
          ("fig20_prior_permutation", "E7: the real prior against 60 randomly reassigned priors."),
          ("fig21_dosage_weight_sensitivity", "Prior strength kappa; kappa = 1 was fixed in advance.")],
    "7": [("fig22b_shap_summary_XD_noXIC", "Held-out SHAP values across 25 outer folds (model without XIST/TSIX/JPX)."),
          ("fig24_selection_stability", "How often each gene was selected across the 25 outer training folds.")],
    "8": [("fig25_pathway_enrichment", "Over-representation and pre-ranked GSEA."),
          ("fig26_protein_network", "STRING v12 interactions among signature and top DE genes.")],
    "9": [("fig27_external_validation", "GSE126712, scored once by the frozen models.")],
}


def _img(path: Path, width: int = 1400) -> str:
    from PIL import Image
    im = Image.open(path).convert("RGB")
    if im.width > width:
        im = im.resize((width, round(im.height * width / im.width)), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, "PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def _inline(t: str) -> str:
    t = html.escape(t, quote=False)
    t = re.sub(r"`([^`]+)`", r"<code>\1</code>", t)
    t = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", t)
    return t


STATUS = {"PASS": "pass", "NOTE": "note", "FAIL": "fail", "SKIPPED": "note", "not run": "fail",
          "completed": "pass", "NOT COMPLETED": "fail"}


def _cell(c: str) -> str:
    c = c.strip()
    if c in STATUS:
        return f'<td><span class="pill {STATUS[c]}">{html.escape(c)}</span></td>'
    num = re.fullmatch(r"-?[\d.,]+(e-?\d+)?|-?[\d.]+ ± [\d.]+|-?[\d.]+ \[[-\d., ]+\]", c)
    return f'<td class="{"num" if num else ""}">{_inline(c)}</td>'


def md_to_html(md: str, figs: dict[str, list[str]]) -> tuple[str, list[tuple[str, str]]]:
    out, toc = [], []
    lines = md.splitlines()
    i, in_list, section = 0, False, None

    def close_list():
        nonlocal in_list
        if in_list:
            out.append("</ul>")
            in_list = False

    def flush_figs(sec):
        for f in figs.get(sec or "", []):
            out.append(f)

    while i < len(lines):
        ln = lines[i]
        if ln.startswith("# "):
            i += 1
            continue
        if ln.startswith("## "):
            close_list()
            flush_figs(section)
            title = ln[3:].strip()
            m = re.match(r"(\d+)\.\s+(.*)", title)
            section = m.group(1) if m else None
            anchor = f"s{section}" if section else re.sub(r"\W+", "-", title.lower())
            label = m.group(2) if m else title
            toc.append((anchor, label))
            num = f'<span class="secno">{section}</span>' if section else ""
            out.append(f'</section><section id="{anchor}"><h2>{num}{_inline(label)}</h2>')
        elif ln.startswith("|") and i + 1 < len(lines) and re.match(r"^\|[-| ]+\|$", lines[i + 1]):
            close_list()
            head = [c.strip() for c in ln.strip("|").split("|")]
            i += 2
            body = []
            while i < len(lines) and lines[i].startswith("|"):
                body.append([c for c in lines[i].strip().strip("|").split("|")])
                i += 1
            th = "".join(f"<th>{_inline(h.replace('_', ' '))}</th>" for h in head)
            tb = "".join("<tr>" + "".join(_cell(c) for c in r) + "</tr>" for r in body)
            out.append(f'<div class="table"><table><thead><tr>{th}</tr></thead><tbody>{tb}</tbody></table></div>')
            continue
        elif ln.startswith("- "):
            if not in_list:
                out.append("<ul>")
                in_list = True
            out.append(f"<li>{_inline(ln[2:])}")
            j = i + 1
            while j < len(lines) and lines[j].startswith("  ") and lines[j].strip():
                out.append(f'<div class="sub">{_inline(lines[j].strip().lstrip("- "))}</div>')
                j += 1
            out.append("</li>")
            i = j
            continue
        elif ln.strip():
            close_list()
            out.append(f"<p>{_inline(ln)}</p>")
        else:
            close_list()
        i += 1
    close_list()
    flush_figs(section)
    return "\n".join(out), toc


def _headline(md: str) -> list[tuple[str, str, str]]:
    """Verdict cards built from the report's own hypothesis bullets (section 10)."""
    sec = md.split("## 10.", 1)[-1].split("## 11.", 1)[0]
    cards = []
    for b in re.findall(r"^- \*\*(H\d)\*\*(.*)$", sec, re.M):
        cards.append(b)
    out = []
    seen = set()
    for h, rest in cards:
        if h in seen:
            continue
        seen.add(h)
        out.append((h, rest.strip(" ,:")))
    return out


VERDICT = {"H1": ("Supported within GSE46687", "note"), "H2": ("Stability yes, accuracy not shown", "note"),
           "H3": ("Mechanism confirmed", "note"), "H4": ("Ranking transfers, threshold does not", "note")}


def build_html(cfg: Config, md_path: Path) -> Path:
    md = md_path.read_text(encoding="utf-8")
    fig_dir = cfg.path("results") / "figures" / "png"
    figs: dict[str, list[str]] = {}
    for sec, items in FIGURES.items():
        for stem, cap in items:
            p = fig_dir / f"{stem}.png"
            if p.exists():
                figs.setdefault(sec, []).append(
                    f'<figure><div class="plate"><img src="{_img(p)}" alt="{html.escape(cap)}" loading="lazy"></div>'
                    f'<figcaption><span class="figid">{stem.split("_")[0].replace("fig", "Fig. ")}</span> {html.escape(cap)}</figcaption></figure>')
    body, toc = md_to_html(md, figs)
    gen = re.search(r"Generated ([^.]+)\. Experiment `([^`]+)`, seed (\d+)", md)
    meta = f"Generated {gen.group(1)} · experiment <code>{gen.group(2)}</code> · seed {gen.group(3)}" if gen else ""
    audit = md.split("## 12. Audit trail", 1)[-1]
    n_pass, n_note, n_fail = (len(re.findall(rf"\| {s} \|", audit)) for s in ("PASS", "NOTE", "FAIL"))
    tests = re.search(r"(\d+) passed, (\d+) failed, (\d+) skipped of (\d+)", audit)
    tests_txt = f"{tests.group(1)}/{tests.group(4)} tests passed" if tests else "tests not recorded"
    cards = "".join(
        f'<div class="verdict"><div class="vh"><span class="hyp">{h}</span><span class="pill {VERDICT.get(h, ("", "note"))[1]}">'
        f'{html.escape(VERDICT.get(h, ("Reported", "note"))[0])}</span></div><p>{_inline(t[:420])}{"…" if len(t) > 420 else ""}</p></div>'
        for h, t in _headline(md))
    nav = "".join(f'<a href="#{a}">{html.escape(t)}</a>' for a, t in toc)
    page = TEMPLATE.format(meta=meta, cards=cards, nav=nav, body=body, n_pass=n_pass, n_note=n_note, n_fail=n_fail,
                           tests=tests_txt)
    out = md_path.with_name("final_report.html")
    out.write_text(page, encoding="utf-8")
    return out


TEMPLATE = """<title>X-DoseNet Results</title>
<meta name="claude:viewport-fit-sides" content="cover">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600;700&family=IBM+Plex+Sans+Condensed:wght@600;700&family=IBM+Plex+Mono:wght@400;500&display=swap">
<style>
/* Layout: lab-notebook report. Narrow reading column, sticky section index on wide screens, figures on white plates. */
:root {{
  --bg: #f6f7f9; --surface: #ffffff; --ink: #14171c; --ink-2: #4a5160; --rule: #dfe2e8; --tint: #eef0f4;
  --accent: #c8363d; --accent-ink: #9e2128; --plate: #ffffff;
  --pass-bg: #e3f3ea; --pass-fg: #0f6b3c; --note-bg: #fdf0d8; --note-fg: #8a5200; --fail-bg: #fbe1e1; --fail-fg: #a3161a;
  --sans: "IBM Plex Sans", "Segoe UI", system-ui, sans-serif; --cond: "IBM Plex Sans Condensed", "Arial Narrow", var(--sans);
  --mono: "IBM Plex Mono", ui-monospace, "Cascadia Mono", Consolas, monospace;
}}
@media (prefers-color-scheme: dark) {{ :root:not([data-theme="light"]) {{
  --bg: #111317; --surface: #181b21; --ink: #e8eaee; --ink-2: #a6adba; --rule: #2a2f38; --tint: #1f232b;
  --accent: #ff6b6f; --accent-ink: #ff8f92; --plate: #ffffff;
  --pass-bg: #123323; --pass-fg: #7fd8a6; --note-bg: #3a2a0d; --note-fg: #f3c46b; --fail-bg: #3d1517; --fail-fg: #ff9b9b; color-scheme: dark; }} }}
:root[data-theme="dark"] {{
  --bg: #111317; --surface: #181b21; --ink: #e8eaee; --ink-2: #a6adba; --rule: #2a2f38; --tint: #1f232b;
  --accent: #ff6b6f; --accent-ink: #ff8f92; --plate: #ffffff;
  --pass-bg: #123323; --pass-fg: #7fd8a6; --note-bg: #3a2a0d; --note-fg: #f3c46b; --fail-bg: #3d1517; --fail-fg: #ff9b9b; color-scheme: dark; }}
* {{ box-sizing: border-box; }}
body {{ background: var(--bg); color: var(--ink); font: 15px/1.6 var(--sans); margin: 0; }}
.wrap {{ max-width: 1180px; margin: 0 auto; padding-block: 2.5rem 4rem;
  padding-left: max(16px, env(safe-area-inset-left, 0px)); padding-right: max(16px, env(safe-area-inset-right, 0px)); }}
header {{ display: grid; gap: .6rem; padding-bottom: 1.6rem; border-bottom: 2px solid var(--ink); }}
.eyebrow {{ font: 600 .75rem/1 var(--mono); letter-spacing: .12em; text-transform: uppercase; color: var(--accent-ink); }}
h1 {{ font: 700 clamp(1.9rem, 4.5vw, 2.9rem)/1.08 var(--cond); margin: 0; text-wrap: balance; letter-spacing: -.01em; }}
h1 .x {{ color: var(--accent); }}
.lede {{ max-width: 68ch; color: var(--ink-2); margin: 0; }}
.meta {{ font: .8rem/1.4 var(--mono); color: var(--ink-2); }}
.strip {{ display: flex; flex-wrap: wrap; gap: .5rem; margin-top: .4rem; }}
.chip {{ font: 500 .78rem/1 var(--mono); padding: .45rem .65rem; border-radius: 4px; background: var(--tint); color: var(--ink); }}
.chip b {{ font-weight: 600; }}
.verdicts {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(250px, 1fr)); gap: 1px; background: var(--rule);
  border: 1px solid var(--rule); margin: 1.8rem 0 0; }}
.verdict {{ background: var(--surface); padding: 1rem 1.1rem; display: grid; gap: .5rem; align-content: start; min-width: 0; }}
.vh {{ display: flex; align-items: center; gap: .6rem; flex-wrap: wrap; }}
.hyp {{ font: 700 1.25rem/1 var(--cond); }}
.verdict p {{ margin: 0; font-size: .86rem; color: var(--ink-2); line-height: 1.5; }}
.layout {{ display: grid; grid-template-columns: 210px minmax(0, 1fr); gap: 2.5rem; margin-top: 2rem; }}
nav {{ position: sticky; top: calc(env(safe-area-inset-top, 0px) + 1rem); align-self: start; display: grid; gap: .15rem;
  font-size: .82rem; max-height: calc(100vh - 2rem); overflow-y: auto; }}
nav .navh {{ font: 600 .7rem/1 var(--mono); letter-spacing: .1em; text-transform: uppercase; color: var(--ink-2); margin-bottom: .5rem; }}
nav a {{ color: var(--ink-2); text-decoration: none; padding: .28rem .5rem; border-left: 2px solid transparent; line-height: 1.3; }}
nav a:hover, nav a:focus-visible {{ color: var(--ink); border-left-color: var(--accent); outline: none; }}
main {{ min-width: 0; }}
section {{ padding-top: .4rem; scroll-margin-top: 1rem; }}
section + section {{ margin-top: 2.2rem; border-top: 1px solid var(--rule); padding-top: 1.6rem; }}
h2 {{ font: 700 1.45rem/1.2 var(--cond); margin: 0 0 .9rem; display: flex; gap: .7rem; align-items: baseline; text-wrap: balance; }}
.secno {{ font: 500 .8rem/1 var(--mono); color: var(--accent-ink); border: 1px solid currentColor; border-radius: 3px; padding: .25rem .4rem; flex: none; }}
p, li {{ max-width: 78ch; }}
p {{ margin: .6rem 0; }}
ul {{ padding-left: 1.2rem; margin: .6rem 0; display: grid; gap: .35rem; }}
.sub {{ color: var(--ink-2); font-size: .9rem; margin-top: .2rem; }}
code {{ font: .84em var(--mono); background: var(--tint); padding: .08rem .3rem; border-radius: 3px; overflow-wrap: anywhere; }}
.table {{ overflow-x: auto; margin: 1rem 0; border: 1px solid var(--rule); background: var(--surface); border-radius: 4px; }}
table {{ border-collapse: collapse; width: 100%; font-size: .82rem; }}
th, td {{ padding: .45rem .7rem; text-align: left; border-bottom: 1px solid var(--rule); vertical-align: top; }}
th {{ font: 600 .72rem/1.3 var(--mono); text-transform: uppercase; letter-spacing: .04em; color: var(--ink-2); background: var(--tint); white-space: nowrap; }}
td.num {{ font-family: var(--mono); font-variant-numeric: tabular-nums; white-space: nowrap; }}
tbody tr:last-child td {{ border-bottom: 0; }}
tbody tr:hover td {{ background: var(--tint); }}
.pill {{ display: inline-block; font: 600 .7rem/1 var(--mono); letter-spacing: .05em; padding: .3rem .5rem; border-radius: 999px; white-space: nowrap; }}
.pill.pass {{ background: var(--pass-bg); color: var(--pass-fg); }}
.pill.note {{ background: var(--note-bg); color: var(--note-fg); }}
.pill.fail {{ background: var(--fail-bg); color: var(--fail-fg); }}
figure {{ margin: 1.4rem 0; display: grid; gap: .5rem; }}
.plate {{ background: var(--plate); border: 1px solid var(--rule); border-radius: 4px; padding: .6rem; }}
.plate img {{ display: block; width: 100%; height: auto; }}
figcaption {{ font-size: .84rem; color: var(--ink-2); }}
.figid {{ font: 600 .75rem var(--mono); color: var(--ink); margin-right: .35rem; }}
footer {{ margin-top: 3rem; padding-top: 1rem; border-top: 1px solid var(--rule); font-size: .8rem; color: var(--ink-2); }}
@media (max-width: 860px) {{ .layout {{ grid-template-columns: 1fr; gap: 1rem; }}
  nav {{ position: static; max-height: none; grid-auto-flow: row; border: 1px solid var(--rule); padding: .7rem; background: var(--surface); }} }}
@media (prefers-reduced-motion: no-preference) {{ html {{ scroll-behavior: smooth; }} }}
</style>
<div class="wrap">
<header>
  <div class="eyebrow">Turner syndrome · 45,X vs 46,XX · peripheral blood transcriptomes</div>
  <h1><span class="x">X</span>-DoseNet results and audit</h1>
  <p class="lede">A dosage-aware explainable machine-learning framework, run end to end on GSE46687 with leakage-free nested
  cross-validation and tested once on the independent cohort GSE126712. Every number on this page is read from files the
  pipeline wrote. This is research, not a diagnostic test; karyotyping remains the diagnosis.</p>
  <div class="meta">{meta}</div>
  <div class="strip">
    <span class="chip">audit: <b>{n_pass}</b> pass · <b>{n_note}</b> note · <b>{n_fail}</b> fail</span>
    <span class="chip">{tests}</span>
    <span class="chip">E8 external test: run once, locked</span>
  </div>
  <div class="verdicts">{cards}</div>
</header>
<div class="layout">
  <nav aria-label="Sections"><div class="navh">Sections</div>{nav}</nav>
  <main><section>{body}</section></main>
</div>
<footer>Source: <code>results/reports/final_summary_report.md</code>, figures in <code>results/figures/</code>, data behind each
figure in <code>results/figure_data/</code>, implementation decisions in <code>docs/METHODS_NOTES.md</code>.</footer>
</div>
"""
