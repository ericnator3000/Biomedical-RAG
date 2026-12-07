"""Report figures (spec Person 1 item 9) from Person 4's results/over_time.csv.

    python -m biorag.data.figures [--results results] [--out figures] [--exp EXP ...]

Writes
    figures/quality_vs_stream.pdf  cumulative answer accuracy and recall@10 vs. stream_idx
                                   (two panels sharing the x axis; never two y scales on one axis)
    figures/cost_vs_stream.pdf     cumulative LLM tokens vs. stream_idx
One line per experiment. Colours follow the experiment (fixed categorical order by --exp, or the
CSV's order), so a figure with fewer experiments does not repaint the rest. More than 8
experiments is an error: split them into several figures.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

# Reference categorical palette (light mode), fixed order; validated for CVD separation.
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT, TEXT_2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"


def _style(ax, ylabel: str) -> None:
    ax.set_ylabel(ylabel, color=TEXT_2)
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=TEXT_2, labelsize=8, length=0)


def _lines(ax, df: pd.DataFrame, col: str, exps: list[str], label_ends: bool) -> None:
    for i, exp in enumerate(exps):
        d = df[df.exp_id == exp].sort_values("stream_idx")
        if d.empty:
            continue
        ax.plot(d.stream_idx, d[col], color=SERIES[i], linewidth=1.5, label=exp, solid_capstyle="round")
        if label_ends:  # selective direct labels: series names at the line ends, in text ink
            ax.annotate(exp, (d.stream_idx.iloc[-1], d[col].iloc[-1]), xytext=(4, 0),
                        textcoords="offset points", va="center", fontsize=7, color=TEXT)


def plot(over_time: pd.DataFrame, exps: list[str], out: Path) -> list[Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if len(exps) > len(SERIES):
        raise SystemExit(f"{len(exps)} experiments; at most {len(SERIES)} per figure (use --exp to split)")
    out.mkdir(parents=True, exist_ok=True)
    label_ends = len(exps) <= 4
    written = []

    fig, axes = plt.subplots(2, 1, figsize=(6.5, 5.2), sharex=True)
    for ax, col, label in ((axes[0], "answer_acc_cum", "Answer accuracy (cumulative)"),
                           (axes[1], "recall10_cum", "Recall@10 (cumulative)")):
        _lines(ax, over_time, col, exps, label_ends)
        _style(ax, label)
        ax.set_ylim(0, 1)
    axes[1].set_xlabel("Questions answered (stream_idx)", color=TEXT_2)
    axes[0].set_title("Quality over the question stream", loc="left", color=TEXT, fontsize=10)
    if len(exps) >= 2:
        axes[0].legend(frameon=False, fontsize=7, ncol=min(4, len(exps)), loc="lower right")
    fig.tight_layout()
    written.append(out / "quality_vs_stream.pdf")
    fig.savefig(written[-1])
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.5, 3.2))
    over_time = over_time.assign(ktok=over_time.cost_tokens_cum / 1000)
    _lines(ax, over_time, "ktok", exps, label_ends)
    _style(ax, "LLM tokens, cumulative (thousands)")
    ax.set_xlabel("Questions answered (stream_idx)", color=TEXT_2)
    ax.set_title("Cumulative cost over the question stream", loc="left", color=TEXT, fontsize=10)
    if len(exps) >= 2:
        ax.legend(frameon=False, fontsize=7, ncol=min(4, len(exps)), loc="upper left")
    fig.tight_layout()
    written.append(out / "cost_vs_stream.pdf")
    fig.savefig(written[-1])
    plt.close(fig)
    return written


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="figures")
    ap.add_argument("--exp", nargs="*", help="experiments to plot, in colour order (default: all, CSV order)")
    a = ap.parse_args(argv)
    df = pd.read_csv(Path(a.results) / "over_time.csv")
    exps = a.exp or list(dict.fromkeys(df.exp_id))
    for p in plot(df, exps, Path(a.out)):
        print(p)


if __name__ == "__main__":
    main()
