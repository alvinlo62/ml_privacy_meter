"""Tables and figures (E1-E3) from run_search.py outputs.

Usage:
    python experiments/heuristic/summarize.py demo_cifar10/heuristic/main_large
"""

import glob
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve

METRICS = ("auc", "tpr@1%fpr", "tpr@0.1%fpr")
BASELINE = ("random", "trimmed")  # B1: random sampling + the paper's trimmed mean


def load(run_dir):
    seeds = sorted(glob.glob(os.path.join(run_dir, "results_seed*.json")))
    return {os.path.basename(p)[12:-5]: json.load(open(p)) for p in seeds}


def fmt(v):
    return f"{np.mean(v):.4f} ± {np.std(v, ddof=1) if len(v) > 1 else 0:.4f}"


def table(results):
    lines = []
    budgets = next(iter(results.values()))["budgets"]
    for b in budgets:
        lines.append(f"\n### B = {b}\n")
        lines.append("| method | readout | AUC | TPR@1%FPR | TPR@0.1%FPR | ΔAUC vs B1 (paired) | queries/range |")
        lines.append("|---|---|---|---|---|---|---|")
        base = [r["budgets"][b][BASELINE[0]]["readouts"][BASELINE[1]]["auc"] for r in results.values()]
        for m, res in budgets[b].items():
            for ro in res["readouts"]:
                vals = {k: [r["budgets"][b][m]["readouts"][ro][k] for r in results.values()] for k in METRICS}
                diff = np.array(vals["auc"]) - np.array(base)
                q = res["target_queries_per_range"]
                lines.append(f"| {m} | {ro} | " + " | ".join(fmt(vals[k]) for k in METRICS)
                             + f" | {fmt(diff)} | {q:g} |")
    return "\n".join(lines)


def fpr_table(results):
    lines = ["\n### FPR control (max readout, thresholds set on the pseudo-target)\n",
             "| B | method | nominal FPR | actual FPR | TPR |", "|---|---|---|---|---|"]
    for b, res_b in next(iter(results.values()))["budgets"].items():
        for m in res_b:
            for nom in res_b[m]["fpr_control_max"]:
                f = [r["budgets"][b][m]["fpr_control_max"][nom]["fpr"] for r in results.values()]
                t = [r["budgets"][b][m]["fpr_control_max"][nom]["tpr"] for r in results.values()]
                lines.append(f"| {b} | {m} | {nom.split('_')[-1]} | {fmt(f)} | {fmt(t)} |")
    return "\n".join(lines)


def plots(run_dir, budget):
    h = np.load(os.path.join(run_dir, "histories_seed0.npz"))
    is_in = h["is_in"]
    methods = [k.split("_", 1)[1].rsplit("_", 1)[0] for k in h.files if k.startswith(f"B{budget}_") and k.endswith("_eval")]

    # E1: best score found vs number of queries
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for i, m in enumerate(methods):
        run_max = np.maximum.accumulate(h[f"B{budget}_{m}_eval"], 1)
        t = np.arange(1, budget + 1)
        axes[0].plot(t, run_max[is_in].mean(0), "-", color=f"C{i}", label=f"{m} IN")
        axes[0].plot(t, run_max[~is_in].mean(0), "--", color=f"C{i}", label=f"{m} OUT")
        axes[1].plot(t, [roc_auc_score(is_in, run_max[:, j]) for j in range(budget)], color=f"C{i}", label=m)
    axes[0].set(xlabel="target queries", ylabel="mean best RMIA score so far", title="E1: best score vs queries")
    axes[1].set(xlabel="target queries", ylabel="range AUC of running max", title="E1: AUC of running max")
    axes[0].legend(fontsize=7, ncol=2)
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(run_dir, f"e1_queries_B{budget}.png"), dpi=120)

    # E2: ROC and log-ROC (max readout, plus B1 baseline)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    curves = {f"{m} (max)": h[f"B{budget}_{m}_eval"].max(1) for m in methods}
    curves["random (mean, ~B1)"] = h[f"B{budget}_random_eval"].mean(1)
    if f"B{budget}_genetic_null" in h.files:
        curves["genetic (calibrated)"] = h[f"B{budget}_genetic_eval"].max(1) - h[f"B{budget}_genetic_null"]
    for name, s in curves.items():
        fpr, tpr, _ = roc_curve(is_in, s)
        for ax in axes:
            ax.plot(fpr, tpr, label=f"{name} AUC={roc_auc_score(is_in, s):.3f}")
    axes[0].plot([0, 1], [0, 1], "k:")
    axes[1].plot([1e-3, 1], [1e-3, 1], "k:")
    axes[1].set(xscale="log", yscale="log", xlim=(1e-3, 1), ylim=(1e-3, 1))
    for ax, title in zip(axes, ("E2: ROC", "E2: log-scale ROC")):
        ax.set(xlabel="FPR", ylabel="TPR", title=f"{title} (B={budget}, seed 0)")
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(run_dir, f"e2_roc_B{budget}.png"), dpi=120)

    # E3: distribution of the max readout on OUT vs IN ranges
    fig, axes = plt.subplots(1, len(methods), figsize=(4 * len(methods), 3.5), sharey=True)
    for ax, m in zip(axes, methods):
        s = h[f"B{budget}_{m}_eval"].max(1)
        ax.hist(s[~is_in], bins=40, range=(0, 1), alpha=0.6, label="OUT")
        ax.hist(s[is_in], bins=40, range=(0, 1), alpha=0.6, label="IN")
        ax.set(title=f"{m}: max score (B={budget})", xlabel="range score")
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(os.path.join(run_dir, f"e3_out_dist_B{budget}.png"), dpi=120)


def main():
    run_dir = sys.argv[1]
    results = load(run_dir)
    text = f"# {run_dir} ({len(results)} seeds: {', '.join(results)})\n"
    text += f"\nrange spec: {next(iter(results.values()))['spec']}\n"
    text += table(results) + "\n" + fpr_table(results)
    with open(os.path.join(run_dir, "summary.md"), "w", encoding="utf-8") as f:
        f.write(text)
    print(text)
    for b in next(iter(results.values()))["budgets"]:
        plots(run_dir, int(b))


if __name__ == "__main__":
    main()
