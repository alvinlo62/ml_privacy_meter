"""Figures for step D: range AUC vs number of OUT reference models per image (k = 3, 4, 6, 9, 12).

k = 3, 4, 6 come from demo_cifar10*_r14/heuristic/e8_*, k = 9, 12 from demo_cifar10*_r26/heuristic/e8_*.
Search methods at k = 3 come from step B (e6_*, same ranges and reference models; lambda grid {0, 0.5, 1, 2}).
Missing levels are skipped, so this also works while the k = 9, 12 runs are incomplete.

Writes demo_cifar10_r26/heuristic/e8_auc_vs_refs.png, e8_gap_vs_refs.png and e8_refs_table.md.
"""

import os
import sys

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from common import ROOT  # noqa: E402
from e6_summarize import load  # noqa: E402

CONDITIONS = [("No augmentation, large range", "demo_cifar10", "large"),
              ("No augmentation, small range", "demo_cifar10", "small"),
              ("Augmentation, large range", "demo_cifar10_aug", "large"),
              ("Augmentation, small range", "demo_cifar10_aug", "small")]
# (key, label, color, marker); colors: validated categorical slots 1-4 in fixed order
SERIES = [("B1", "B1: paper (random + trimmed RMIA)", "#257de0", "o"),
          ("random", "Random + phi", "#f47230", "s"),
          ("sim_anneal", "Simulated annealing + phi", "#00b894", "^"),
          ("genetic", "Genetic algorithm + phi", "#f2a600", "D")]
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"


def readout(sel):
    """Search rows: best of the max / top-k readouts (as in the step B-D tables)."""
    return max(sel["max"]["auc"], sel["topk"]["auc"])


def collect(log_dir, size):
    """{series: {k: [auc per seed]}} for one condition."""
    data = {key: {} for key, *_ in SERIES}
    for r in load(log_dir, f"e6_{size}"):
        for m in ("sim_anneal", "genetic"):
            data[m].setdefault(3, []).append(readout(r[m]["selected"]))
    for suffix in ("_r14", "_r26"):
        for r in load(log_dir + suffix, f"e8_{size}"):
            for k, res in r.items():
                k = int(k)
                data["B1"].setdefault(k, []).append(res["B1_random_rmia"]["trimmed"]["auc"])
                for m in ("random", "sim_anneal", "genetic"):
                    if m in res:
                        data[m].setdefault(k, []).append(readout(res[m]["selected"]))
    return data


def style(ax):
    ax.set_facecolor("white")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=TEXT, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def label_ends(ax, ends):
    """Direct labels at the right end of each line, nudged apart so they never overlap."""
    if not ends:
        return
    ends.sort(key=lambda e: e[1])
    lo, hi = ax.get_ylim()
    gap = (hi - lo) * 0.06
    placed = []
    for x, y, text in ends:
        y_text = max(y, placed[-1] + gap) if placed else y
        placed.append(y_text)
        ax.annotate(text, (x, y), xytext=(x + 0.35, y_text), fontsize=8, color=TEXT, va="center",
                    arrowprops=dict(arrowstyle="-", color=GRID, lw=0.8) if abs(y_text - y) > gap / 3 else None)


def main():
    out_dir = os.path.join(ROOT, "demo_cifar10_r26", "heuristic")
    os.makedirs(out_dir, exist_ok=True)
    all_data = {title: collect(d, size) for title, d, size in CONDITIONS}
    ks = sorted({k for data in all_data.values() for k in data["B1"]})
    short = {"B1": "B1", "random": "Random", "sim_anneal": "SA", "genetic": "GA"}

    # ---- Figure 1: AUC vs k, one panel per condition
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5), sharex=True)
    for ax, (title, data) in zip(axes.flat, all_data.items()):
        style(ax)
        ends = []
        for key, label, color, marker in SERIES:
            pts = sorted((k, np.mean(v), np.std(v, ddof=1) if len(v) > 1 else 0) for k, v in data[key].items())
            if not pts:
                continue
            x, y, s = map(np.array, zip(*pts))
            ax.plot(x, y, color=color, lw=2, marker=marker, ms=8, mec="white", mew=2, label=label, zorder=3)
            ends.append((x[-1], y[-1], short[key]))
        ax.set_title(title, fontsize=11, color=TEXT, loc="left")
        ax.set_xticks(ks)
        ax.set_xlim(ks[0] - 0.5, ks[-1] + 1.6)
        label_ends(ax, ends)
    for ax in axes[1]:
        ax.set_xlabel("OUT reference models per image (k)", fontsize=10, color=TEXT)
    for ax in axes[:, 0]:
        ax.set_ylabel("Range AUC", fontsize=10, color=TEXT)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False, fontsize=9, bbox_to_anchor=(0.5, 0.995))
    fig.suptitle("Range AUC vs number of reference models (B = 50, mean over 3 seeds)",
                 fontsize=12, color=TEXT, y=1.04)
    fig.text(0.5, -0.01, "Search rows: best of max / top-k readout. k = 3 search results from step B (same ranges). Std per point in e8_refs_table.md.",
             ha="center", fontsize=8, color=MUTED)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "e8_auc_vs_refs.png"), dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # ---- Figure 2: random + phi minus B1, per condition (same ranges, so paired per seed)
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    style(ax)
    ax.axhline(0, color=MUTED, lw=1, zorder=1)
    ends = []
    dodge = [-0.09, -0.03, 0.03, 0.09]  # keep the error bars of the four conditions apart
    for (title, data), color, marker, dx in zip(all_data.items(), [c for _, _, c, _ in SERIES],
                                                [m for *_, m in SERIES], dodge):
        pts = []
        for k in sorted(data["random"]):
            if k in data["B1"] and len(data["B1"][k]) == len(data["random"][k]):
                gap = np.array(data["random"][k]) - np.array(data["B1"][k])
                pts.append((k, gap.mean(), gap.std(ddof=1) if len(gap) > 1 else 0))
        if not pts:
            continue
        x, y, s = map(np.array, zip(*pts))
        ax.errorbar(x + dx, y, yerr=s, color=color, lw=2, marker=marker, ms=8, mec="white", mew=2, capsize=3,
                    elinewidth=1, label=title, zorder=3)
        ends.append((x[-1] + dx, y[-1], title.replace("No augmentation", "No aug").replace("Augmentation", "Aug")
                     .replace(" range", "")))
    ax.set_xticks(ks)
    ax.set_xlim(ks[0] - 0.5, ks[-1] + 3.2)
    ax.set_xlabel("OUT reference models per image (k)", fontsize=10, color=TEXT)
    ax.set_ylabel("AUC gap: random + phi − B1\n(above 0 = beats the paper's method)", fontsize=10, color=TEXT)
    ax.set_title("Random + phi vs the paper's method (mean ± std over 3 seeds)",
                 fontsize=11, color=TEXT, loc="left")
    label_ends(ax, ends)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "e8_gap_vs_refs.png"), dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # ---- table view of the plotted numbers
    lines = ["# Range AUC vs number of OUT reference models (mean ± std, 3 seeds)", "",
             "| condition | method | " + " | ".join(f"k = {k}" for k in ks) + " |", "|---|---|" + "---|" * len(ks)]
    for title, data in all_data.items():
        for key, label, *_ in SERIES:
            cells = [f"{np.mean(data[key][k]):.3f} ± {np.std(data[key][k], ddof=1):.3f}" if k in data[key] else "–"
                     for k in ks]
            lines.append(f"| {title} | {label} | " + " | ".join(cells) + " |")
    text = "\n".join(lines) + "\n"
    with open(os.path.join(out_dir, "e8_refs_table.md"), "w", encoding="utf-8") as f:
        f.write(text)
    sys.stdout.reconfigure(encoding="utf-8")
    print(text)
    print("saved to", out_dir)


if __name__ == "__main__":
    main()
