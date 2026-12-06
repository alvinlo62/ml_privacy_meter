"""Tables for e7_neighborhood.py over the four conditions (writes demo_cifar10/heuristic/e7_summary.md)."""

import json
import os

import numpy as np

from common import ROOT
from e6_objective import METHODS
from e6_summarize import CONDITIONS, SEARCH, load, ms
from e7_neighborhood import CONFIGS


def main():
    e7 = {name: load(d, f"e7_{size}") for name, d, size in CONDITIONS}
    main_res = {name: load(d, f"main_{size}") for name, d, size in CONDITIONS}
    lines = ["# Step C: neighbourhood-averaged phi objective (B = 50, 3 seeds)", ""]

    for metric in ("auc", "tpr@1%fpr", "tpr@0.1%fpr"):
        lines += [f"## {metric}", "", "| method | readout | " + " | ".join(e7) + " |", "|---|---|" + "---|" * len(e7)]
        rows = [("B1 paper (random, RMIA)", "trimmed", lambda r: r["B1_random_rmia"]["trimmed"][metric])]
        for m in METHODS:
            for ro in ("max", "topk", "trimmed"):
                rows.append((f"{m} ((m, s) tuned)", ro, lambda r, m=m, ro=ro: r[m]["selected"][ro][metric]))
        for label, ro, get in rows:
            lines.append(f"| {label} | {ro} | " + " | ".join(ms([get(r) for r in res]) for res in e7.values()) + " |")
        cells = []
        for res in main_res.values():
            cands = [[r["budgets"]["50"][m]["readouts"][ro][metric] for r in res] for m in SEARCH for ro in ("max", "topk")]
            cells.append(ms(max(cands, key=np.mean)))
        lines += ["| previous best RMIA search | max/topk | " + " | ".join(cells) + " |", ""]

    lines += ["## (m, s) chosen on the pseudo-target (per seed)", "", "| method | " + " | ".join(e7) + " |",
              "|---|" + "---|" * len(e7)]
    for m in METHODS:
        lines.append(f"| {m} | " + " | ".join(",".join(r[m]["config_tuned"] for r in res) for res in e7.values()) + " |")

    lines += ["", "## Ablation: target AUC of the best of max / top-k for every (m, s) (not used for selection)", "",
              "| method | config | " + " | ".join(e7) + " |", "|---|---|" + "---|" * len(e7)]
    for m in METHODS:
        for mm, s in CONFIGS:
            key = f"m{mm}_s{s:g}"
            cells = []
            for res in e7.values():
                if key not in res[0][m]["per_config"]:
                    cells.append("–")
                    continue
                cells.append(ms([max(r[m]["per_config"][key]["max"]["auc"], r[m]["per_config"][key]["topk"]["auc"])
                                 for r in res]))
            lines.append(f"| {m} | {key} | " + " | ".join(cells) + " |")

    text = "\n".join(lines) + "\n"
    with open(os.path.join(ROOT, "demo_cifar10", "heuristic", "e7_summary.md"), "w", encoding="utf-8") as f:
        f.write(text)
    print(text)


if __name__ == "__main__":
    main()
