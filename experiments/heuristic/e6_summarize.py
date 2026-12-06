"""Tables for e6_objective.py over the four conditions (writes demo_cifar10/heuristic/e6_summary.md).

Also pulls the RMIA-objective search results of run_search.py (main_*, B = 50) for reference.
"""

import glob
import json
import os

import numpy as np

from common import ROOT
from e6_objective import METHODS

CONDITIONS = [("no aug, large", "demo_cifar10", "large"), ("no aug, small", "demo_cifar10", "small"),
              ("aug, large", "demo_cifar10_aug", "large"), ("aug, small", "demo_cifar10_aug", "small")]
SEARCH = ("hill_climb", "sim_anneal", "genetic")


def load(log_dir, tag):
    return [json.load(open(p)) for p in sorted(glob.glob(os.path.join(ROOT, log_dir, "heuristic", tag, "results_seed*.json")))]


def ms(values):
    v = np.array(values)
    return f"{v.mean():.3f} ± {v.std(ddof=1):.3f}" if len(v) > 1 else f"{v.mean():.3f}"


def main():
    e6 = {name: load(d, f"e6_{size}") for name, d, size in CONDITIONS}
    main_res = {name: load(d, f"main_{size}") for name, d, size in CONDITIONS}
    lines = ["# Step B: two-term objective J = c (d − λ σ) on phi (B = 50, 3 seeds)", ""]

    for metric in ("auc", "tpr@1%fpr", "tpr@0.1%fpr"):
        lines += [f"## {metric}", "", "| method | readout | " + " | ".join(e6) + " |", "|---|---|" + "---|" * len(e6)]
        rows = [("B1 paper (random, RMIA)", "trimmed", lambda r: r["B1_random_rmia"]["trimmed"][metric])]
        for m in METHODS:
            for ro in ("max", "topk", "trimmed"):
                rows.append((f"{m} (λ tuned)", ro, lambda r, m=m, ro=ro: r[m]["selected"][ro][metric]))
        for label, ro, get in rows:
            lines.append(f"| {label} | {ro} | " + " | ".join(ms([get(r) for r in res]) for res in e6.values()) + " |")
        # reference: best RMIA-objective search of run_search.py
        cells = []
        for res in main_res.values():
            cands = [[r["budgets"]["50"][m]["readouts"][ro][metric] for r in res] for m in SEARCH for ro in ("max", "topk")]
            cells.append(ms(max(cands, key=np.mean)))
        lines += [f"| previous best RMIA search | max/topk | " + " | ".join(cells) + " |", ""]

    lines += ["## λ chosen on the pseudo-target (per seed)", "", "| method | " + " | ".join(e6) + " |",
              "|---|" + "---|" * len(e6)]
    for m in METHODS:
        lines.append(f"| {m} | " + " | ".join(",".join(f"{r[m]['lambda_tuned']:g}" for r in res) for res in e6.values()) + " |")

    lines += ["", "## Ablation: target AUC of the max readout for every λ (not used for selection)", "",
              "| method | λ | " + " | ".join(e6) + " |", "|---|---|" + "---|" * len(e6)]
    lams = list(e6["no aug, large"][0]["random"]["per_lambda"])
    for m in METHODS:
        for lam in lams:
            lines.append(f"| {m} | {lam} | " + " | ".join(
                ms([r[m]["per_lambda"][lam]["max"]["auc"] for r in res]) for res in e6.values()) + " |")

    text = "\n".join(lines) + "\n"
    with open(os.path.join(ROOT, "demo_cifar10", "heuristic", "e6_summary.md"), "w", encoding="utf-8") as f:
        f.write(text)
    print(text)


if __name__ == "__main__":
    main()
