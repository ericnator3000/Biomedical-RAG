"""Figures for the final report, from the run outputs and results/ in this repo.

    python paper/make_figures.py            # writes paper/figures/*.pdf

fig_architecture.pdf  system diagram (forward path, offline / query-time population, verifier)
fig_accuracy.pdf      answer accuracy per setup: bench_v3 (pre-cutoff) and bench_recent (post-cutoff, 3 repeats)
fig_paired.pdf        paired accuracy differences with 95% CIs (results/compare_recent_*.json)
fig_cost.pdf          cumulative LLM cost vs. number of questions (offline build amortised)
fig_examples.pdf      two benchmark questions with their facts, and the two systems' answers to one of them
                      (model-written text goes in a figure, as the course template requires)
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "paper" / "figures"
RUNS, RESULTS = ROOT / "runs", ROOT / "results"

# Reference categorical palette (light), fixed order; text and grid inks.
BLUE, ORANGE = "#257de0", "#f47230"
TEXT, TEXT_2, GRID, MUTED = "#1f1f1f", "#6b6b6b", "#e6e6e6", "#c9d3de"
COL = 3.15  # ACL single-column width, inches

plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
                     "font.size": 8, "axes.titlesize": 8, "pdf.fonttype": 42})


def style(ax, grid_axis="x"):
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=TEXT_2, labelsize=7.5, length=0)


def acc(run_dir: Path) -> float:
    return json.loads((run_dir / "metrics.json").read_text())["answer_acc"]


def compare(a: str, b: str, reps: bool) -> dict:
    return json.loads((RESULTS / f"compare_{a}_vs_{b}{'_reps' if reps else ''}.json").read_text())


# ---------------------------------------------------------------- accuracy
def fig_accuracy():
    v3 = [("Closed book", "v3_baseline_none"), ("BM25", "v3_baseline_bm25"),
          ("BM25 + dense (no KG)", "v3_baseline_fusion"), ("KG (seed, query-time learning)", "v3_default")]
    v3 = [(n, acc(RUNS / "caveats" / e)) for n, e in v3]
    reps = ["recent", "recent_rep2", "recent_rep3"]
    recent = [("Closed book", "recent_baseline_none"), ("BM25", "recent_baseline_bm25"),
              ("BM25 + dense (no KG)", "recent_baseline_fusion"), ("Seed KG only", "recent_kg_pop_none"),
              ("Query-time learning", "recent_kg_learn"), ("Offline-updated KG", "recent_kg_offline")]
    recent = [(n, [acc(RUNS / r / e) for r in reps]) for n, e in recent]

    fig, (a1, a2) = plt.subplots(2, 1, figsize=(COL, 3.3), sharex=True,
                                 gridspec_kw={"height_ratios": [len(v3), len(recent)], "hspace": 0.35})
    for ax, rows, title in ((a1, [(n, [v]) for n, v in v3], "Pre-cutoff benchmark (bench_v3, 80 questions, 1 run)"),
                            (a2, recent, "Post-cutoff benchmark (bench_recent, 101 questions, 3 repeats)")):
        names = [n for n, _ in rows][::-1]
        for y, (n, vals) in enumerate(rows[::-1]):
            mean = sum(vals) / len(vals)
            hi = n.startswith("Offline")
            ax.barh(y, mean * 100, height=0.62, color=BLUE if hi else MUTED, zorder=2)
            if len(vals) > 1:
                ax.scatter([v * 100 for v in vals], [y] * len(vals), s=9, color=TEXT, zorder=3, linewidths=0)
            ax.text(max(vals) * 100 + 2.5, y, f"{mean * 100:.1f}", va="center",
                    ha="left", fontsize=7, color=TEXT, zorder=4,
                    bbox=dict(facecolor="white", edgecolor="none", pad=0.4))
        ax.set_yticks(range(len(names)), names)
        ax.set_title(title, loc="left", color=TEXT, pad=3)
        style(ax)
        ax.set_xlim(0, 100)
    a2.set_xlabel("Answer accuracy (%); bars = mean, dots = repeats", color=TEXT_2)
    fig.savefig(OUT / "fig_accuracy.pdf", bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- paired differences
def fig_paired():
    rows = [  # label, (a, b) for Luna pooled, (a, b) for Terra single run or None
        ("Closed book → BM25 + dense", ("recent_baseline_none", "recent_baseline_fusion"),
         ("recent_terra_baseline_none", "recent_terra_baseline_fusion")),
        ("BM25 + dense → offline KG", ("recent_baseline_fusion", "recent_kg_offline"),
         ("recent_terra_baseline_fusion", "recent_terra_kg_offline")),
        ("Seed KG → offline KG", ("recent_kg_pop_none", "recent_kg_offline"),
         ("recent_terra_kg_pop_none", "recent_terra_kg_offline")),
        ("BM25 + dense → query-time learning", ("recent_baseline_fusion", "recent_kg_learn"), None),
        ("BM25 + dense → learning, 2nd pass", ("recent_baseline_fusion", "recent_kg_learn_twice_r2"), None),
        ("Seed KG → query-time learning", ("recent_kg_pop_none", "recent_kg_learn"), None),
    ]
    fig, ax = plt.subplots(figsize=(COL, 2.5))
    n = len(rows)
    for i, (label, luna, terra) in enumerate(rows):
        y = n - 1 - i
        for pair, reps, color, marker, dy, face in ((luna, True, BLUE, "o", 0.13, BLUE),
                                                     (terra, False, ORANGE, "s", -0.13, "white")):
            if pair is None:
                continue
            r = compare(*pair, reps)["answer_acc"]
            d, (lo, hi) = r["diff"] * 100, (c * 100 for c in r["ci95"])
            ax.plot([lo, hi], [y + dy, y + dy], color=color, linewidth=1.6, solid_capstyle="round", zorder=2)
            ax.scatter([d], [y + dy], s=26, marker=marker, facecolor=face, edgecolor=color, linewidths=1.4,
                       zorder=3)
    ax.axvline(0, color=TEXT_2, linewidth=0.8, zorder=1)
    ax.set_yticks(range(n), [r[0] for r in rows][::-1])
    ax.set_xlabel("Accuracy difference, percentage points (95% CI)", color=TEXT_2)
    style(ax)
    ax.scatter([], [], s=26, marker="o", color=BLUE, label="GPT-6 Luna, pooled over 3 repeats")
    ax.scatter([], [], s=26, marker="s", facecolor="white", edgecolor=ORANGE, linewidths=1.4,
               label="GPT-6.1 Terra, single run")
    ax.legend(loc="upper center", bbox_to_anchor=(0.35, 1.17), ncol=1, frameon=False, fontsize=7,
              labelcolor=TEXT, handletextpad=0.3)
    fig.savefig(OUT / "fig_paired.pdf", bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- amortised cost
BUILD_USD = 24.70  # offline extraction of 56,348 papers (spend counter before/after the build)
PER_Q = {"BM25 + dense (no KG)": 0.00057, "Offline-updated KG": 0.00054, "Query-time learning": 0.0044}


def fig_cost():
    import numpy as np
    from matplotlib.ticker import FuncFormatter, NullLocator

    q = np.logspace(1, np.log10(3e4), 200)
    lines = {"BM25 + dense (no KG)": (PER_Q["BM25 + dense (no KG)"] * q, TEXT_2),
             "Offline KG (incl. build)": (BUILD_USD + PER_Q["Offline-updated KG"] * q, BLUE),
             "Query-time learning": (PER_Q["Query-time learning"] * q, ORANGE)}
    fig, ax = plt.subplots(figsize=(COL, 2.1))
    for name, (y, c) in lines.items():
        ax.plot(q, y, color=c, linewidth=2, solid_capstyle="round")
        ax.text(q[-1] * 1.2, y[-1], name, va="center", fontsize=7, color=TEXT)
    cross = BUILD_USD / (PER_Q["Query-time learning"] - PER_Q["Offline-updated KG"])
    yc = PER_Q["Query-time learning"] * cross
    ax.scatter([cross], [yc], s=30, color="white", edgecolor=TEXT, linewidths=1.2, zorder=4)
    ax.annotate(f"break-even ≈ {round(cross, -2):,.0f} questions", (cross, yc), xytext=(-8, 10),
                textcoords="offset points", ha="right", fontsize=7, color=TEXT)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(10, 3e4)
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_minor_locator(NullLocator())
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"${v:g}"))
    ax.set_xlabel("Questions answered", color=TEXT_2)
    ax.set_ylabel("Cumulative LLM cost", color=TEXT_2)
    style(ax, "both")
    fig.savefig(OUT / "fig_cost.pdf", bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- architecture
def fig_architecture():
    fig, ax = plt.subplots(figsize=(6.4, 2.75))
    ax.set_xlim(-2, 102)  # room for the rounded box padding, which bbox_inches="tight" would clip
    ax.set_ylim(-6, 46)
    ax.axis("off")
    fs = 6.6

    def box(x, y, w, h, text, fill="white", edge=TEXT_2):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.25,rounding_size=1.0", facecolor=fill,
                                    edgecolor=edge, linewidth=0.9))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=TEXT, linespacing=1.15)

    def arrow(p, q, color=TEXT_2, style="-", rad=0.0):
        ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=8, color=color, linewidth=0.9,
                                     linestyle=style, connectionstyle=f"arc3,rad={rad}"))

    # forward path (top row)
    y, h = 31, 11
    ax.text(0, 44.5, "Forward path (per question)", fontsize=7.5, color=TEXT, fontweight="bold")
    cols = [(0, 9, "Question"), (12, 16, "Entity linking\nscispaCy +\nSapBERT → UMLS"),
            (31, 15, "2-hop KG paths,\nevidence-first\nranking"), (49, 16, "PPR expansion +\nBM25 / MedCPT\nfusion (RRF)"),
            (68, 14, "Context:\n30 KG facts +\n10 abstracts"), (85, 15, "Answer LLM\n(GPT-6 Luna)")]
    for i, (x, w, t) in enumerate(cols):
        box(x, y, w, h, t, *(("#eaf1f8", BLUE) if i == 5 else ()))
        if i:
            px, pw, _ = cols[i - 1]
            arrow((px + pw + 0.5, y + h / 2), (x - 0.5, y + h / 2))

    # knowledge graph (middle)
    box(26, 14, 26, 11, "Knowledge graph (UMLS IDs)\ntrusted: PrimeKG + facts\nfrom ≥2 papers\nlearned: 1-paper facts",
        fill="#eaf1f8", edge=BLUE)
    arrow((38.5, 25.4), (38.5, y - 0.4), color=BLUE)

    # offline population (bottom)
    box(0, 0, 13, 7, "New PubMed\npapers")
    box(17, 0, 13, 7, "LLM triple\nextraction")
    box(34, 0, 16, 7, "UMLS linking +\nevidence merge")
    arrow((13.5, 3.5), (16.5, 3.5))
    arrow((30.5, 3.5), (33.5, 3.5))
    arrow((42, 7.4), (42, 13.6), color=BLUE)
    ax.text(0, -4, "Offline population (incremental, per batch of new papers)", fontsize=7.5, color=TEXT,
            fontweight="bold")

    # query-time learning (dashed, from retrieved abstracts back to extraction)
    arrow((72, y - 0.4), (25, 7.4), color=ORANGE, style="--", rad=-0.3)
    ax.text(62, 16, "query-time learning:\nextract from the\nretrieved abstracts", fontsize=fs, color=TEXT,
            ha="left", va="center")

    # verifier
    box(83, 13, 17, 12, "Verifier: claims →\ngraph / passage /\nunsupported\n(GPT-6.1 Terra)")
    arrow((92.5, y - 0.4), (92.5, 25.4))
    fig.savefig(OUT / "fig_architecture.pdf", bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


# ---------------------------------------------------------------- examples
def _first_sentence(text: str) -> str:
    return text.strip().split(". ")[0].rstrip(".") + "."


def fig_examples():
    import textwrap
    bench = ROOT / "bench_recent"
    qs = {json.loads(l)["qid"]: json.loads(l) for l in open(bench / "questions.jsonl", encoding="utf-8")}
    meta = json.loads((bench / "meta.json").read_text())
    ans = {e: {json.loads(l)["qid"]: json.loads(l)["answer"]
               for l in open(RUNS / "recent" / e / "records.jsonl", encoding="utf-8")}
           for e in ("recent_baseline_fusion", "recent_kg_offline")}
    # Concept names for the hop facts (preferred names from the concept table).
    ex1, ex2 = "q0001", "q0011"
    facts = {ex1: ("nivolumab", "indication", "lung cancer", "drug effect", "central diabetes insipidus"),
             ex2: ("eribulin", "indication", "liposarcoma", "drug effect", "pleural effusion")}

    def block(qid, extra):
        q, m = qs[qid], meta[qid]
        d, r1, e1, r2, e2 = facts[qid]
        lines = [("b", f"Question ({qid}): ") , ("", q["question"]), ("b", "Gold answer: "), ("", q["answer"]),
                 ("b", "Hop 1, PrimeKG fact: "), ("", f"{d} \u2014{r1}\u2192 {e1}  (document {m['hop1_doc']})"),
                 ("b", "Hop 2, new finding: "),
                 ("", f"{d} \u2014{r2}\u2192 {e2}  ({m['recent_doc']}, entered PubMed {m['edat']}; "
                      f"no PrimeKG edge)")] + extra
        return lines

    blocks = [("(a) A benchmark question", block(ex1, [])),
              ("(b) A question fixed by the offline KG", block(ex2, [
                  ("b", "BM25 + dense answer: "), ("", f"\u201c{_first_sentence(ans['recent_baseline_fusion'][ex2])}\u201d (wrong)"),
                  ("b", "Offline KG answer: "), ("", f"\u201c{_first_sentence(ans['recent_kg_offline'][ex2])}\u201d (correct)"),
                  ("b", "Hop-2 paper in top 10: "), ("", "no (both systems)")]))]
    width = 54
    rendered = []
    for head, lines in blocks:
        out = [(head, "h")]
        for i in range(0, len(lines), 2):
            label, text = lines[i][1], lines[i + 1][1]
            wrapped = textwrap.wrap(label + text, width) or [""]
            for j, w in enumerate(wrapped):
                out.append((w, "lb" if j == 0 else ""))
        rendered.append(out)
    n = sum(len(r) for r in rendered) + 1
    fig, ax = plt.subplots(figsize=(COL, 0.128 * n + 0.15))
    ax.set_axis_off()
    y, step = 1.0, 1.0 / n
    for out in rendered:
        for text, kind in out:
            if kind == "h":
                ax.text(0.0, y, text, fontsize=7.6, fontweight="bold", color=BLUE, va="top", transform=ax.transAxes)
            elif kind == "lb":
                label = next((l for l in ("Question", "Gold answer:", "Hop 1, PrimeKG fact:", "Hop 2, new finding:",
                                          "BM25 + dense answer:", "Offline KG answer:", "Hop-2 paper in top 10:") if text.startswith(l)), "")
                rest = text[len(label):]
                t = ax.text(0.02, y, label, fontsize=7, fontweight="bold", color=TEXT, va="top", transform=ax.transAxes)
                if label.startswith("Question"):  # "Question (qid): " label carries the qid
                    label_end = text.index(":") + 1
                    t.set_text(text[:label_end])
                    rest = text[label_end:]
                fig.canvas.draw()
                bb = t.get_window_extent().transformed(ax.transAxes.inverted())
                ax.text(bb.x1, y, rest, fontsize=7, color=TEXT, va="top", transform=ax.transAxes)
            else:
                ax.text(0.02, y, text, fontsize=7, color=TEXT, va="top", transform=ax.transAxes)
            y -= step
        if out is not rendered[-1]:
            ax.plot([0, 1], [y - step * 0.15] * 2, color=MUTED, linewidth=0.6, transform=ax.transAxes)
        y -= step * 0.6 if out is rendered[-1] else step * 0.9
    fig.savefig(OUT / "fig_examples.pdf", bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    fig_architecture()
    fig_accuracy()
    fig_paired()
    fig_cost()
    fig_examples()
    print("wrote", sorted(p.name for p in OUT.glob("*.pdf")))
