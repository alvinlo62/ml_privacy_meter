"""Tables and figures for e5_signals.py over the four conditions.

    python e5_summarize.py   # writes demo_cifar10/heuristic/e5_summary.md and e5_*.png
"""

import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from common import ROOT
from e5_signals import SIGNALS

CONDITIONS = [("no aug, large", "demo_cifar10", "e5_large"), ("no aug, small", "demo_cifar10", "e5_small"),
              ("aug, large", "demo_cifar10_aug", "e5_large"), ("aug, small", "demo_cifar10_aug", "e5_small")]
READOUTS = ("one", "mean", "max", "trimmed")
OUT = os.path.join(ROOT, "demo_cifar10", "heuristic")


def load(log_dir, tag):
    with open(os.path.join(ROOT, log_dir, "heuristic", tag, "e5_signals.json")) as f:
        return json.load(f)


def stat(res, signal, readout, metric):
    v = np.array([res["ranges"][s][signal][readout][metric] for s in res["ranges"]])
    return v.mean(), v.std(ddof=1) if len(v) > 1 else 0.0


def main():
    data = {name: load(d, t) for name, d, t in CONDITIONS}
    lines = ["# Step A: membership signals (random sampling, B = 50, 3 seeds)", ""]

    lines += ["## Single-query AUC at the source image and at 3° rotation", "",
              "| signal | " + " | ".join(f"{n} @0° | {n} @3°" for n in data) + " |",
              "|---|" + "---|---|" * len(data)]
    for s in SIGNALS:
        cells = []
        for res in data.values():
            rot = {r["value"]: r for r in res["landscape"]["rot"]}
            cells += [f"{rot[0.0][s]['auc']:.3f}", f"{rot[3.0][s]['auc']:.3f}"]
        lines.append(f"| {s} | " + " | ".join(cells) + " |")

    for metric in ("auc", "tpr@1%fpr"):
        lines += ["", f"## Range {metric} (mean ± std over seeds)", ""]
        for readout in READOUTS:
            lines += [f"### readout: {readout}", "", "| signal | " + " | ".join(data) + " |",
                      "|---|" + "---|" * len(data)]
            for s in SIGNALS:
                cells = [f"{m:.3f} ± {sd:.3f}" for m, sd in (stat(r, s, readout, metric) for r in data.values())]
                lines.append(f"| {s} | " + " | ".join(cells) + " |")
            lines.append("")

    lines += ["## Maximization bias: AUC(max) − AUC(one random point)", "",
              "| signal | " + " | ".join(data) + " |", "|---|" + "---|" * len(data)]
    for s in SIGNALS:
        cells = [f"{stat(r, s, 'max', 'auc')[0] - stat(r, s, 'one', 'auc')[0]:+.3f}" for r in data.values()]
        lines.append(f"| {s} | " + " | ".join(cells) + " |")

    with open(os.path.join(OUT, "e5_summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    # Figure 1: landscape (rotation) per signal, no-aug vs aug
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
    for ax, (title, res) in zip(axes, [("no aug", data["no aug, large"]), ("aug", data["aug, large"])]):
        for s in SIGNALS:
            rows = res["landscape"]["rot"]
            ax.plot([r["value"] for r in rows], [r[s]["auc"] for r in rows], "-o", ms=3, label=s)
        ax.axhline(0.5, color="gray", ls=":")
        ax.set(title=f"Single-query AUC vs rotation ({title})", xlabel="rotation (degrees)")
    axes[0].set_ylabel("AUC")
    axes[1].legend(fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "e5_landscape.png"), dpi=130)

    # Figure 2: range AUC per signal, trimmed vs max, per condition
    fig, axes = plt.subplots(1, 4, figsize=(18, 4.5), sharey=True)
    x = np.arange(len(SIGNALS))
    for ax, (name, res) in zip(axes, data.items()):
        for dx, readout in ((-0.2, "trimmed"), (0.2, "max")):
            m = [stat(res, s, readout, "auc") for s in SIGNALS]
            ax.bar(x + dx, [v[0] for v in m], 0.4, yerr=[v[1] for v in m], label=readout)
        ax.set_xticks(x, SIGNALS, rotation=45)
        ax.set_title(name)
        ax.set_ylim(0.45, None)
    axes[0].set_ylabel("range AUC (B = 50)")
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "e5_ranges.png"), dpi=130)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
