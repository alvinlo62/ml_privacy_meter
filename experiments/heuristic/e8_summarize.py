"""Tables for e8_refs.py over the four conditions (writes demo_cifar10_r14/heuristic/e8_summary.md)."""

import os
import sys

import numpy as np

from common import ROOT
from e6_summarize import load, ms
from e8_refs import FULL_METHODS

CONDITIONS = [("no aug, large", "demo_cifar10_r14", "large"), ("no aug, small", "demo_cifar10_r14", "small"),
              ("aug, large", "demo_cifar10_aug_r14", "large"), ("aug, small", "demo_cifar10_aug_r14", "small")]


def best_search(sel, metric):
    """Best of the max / top-k readouts (top-k's k is tuned on the pseudo-target)."""
    return max(sel["max"][metric], sel["topk"][metric])


def main():
    e8 = {name: load(d, f"e8_{size}") for name, d, size in CONDITIONS}
    e6 = {name: load(d.replace("_r14", ""), f"e6_{size}") for name, d, size in CONDITIONS}
    levels = sorted(e8[next(iter(e8))][0], key=int)
    lines = ["# Step D: more reference models (B = 50, 3 seeds)", "",
             "k = number of OUT reference models per image. Search rows: best of max / top-k readout.", ""]

    for metric in ("auc", "tpr@1%fpr"):
        lines += [f"## {metric}", "", "| k | method | " + " | ".join(e8) + " |", "|---|---|" + "---|" * len(e8)]
        for k in levels:
            rows = [("point, RMIA (1 query at the original image)", lambda r: r[k]["point"]["rmia"][metric]),
                    ("point, phi", lambda r: r[k]["point"]["phi"][metric]),
                    ("**B1 paper (random, trimmed RMIA)**", lambda r: r[k]["B1_random_rmia"]["trimmed"][metric])]
            for m in FULL_METHODS:
                if m in e8[next(iter(e8))][0][k]:
                    rows.append((f"{m} + phi (λ tuned)", lambda r, m=m: best_search(r[k][m]["selected"], metric)))
            for label, get in rows:
                lines.append(f"| {k} | {label} | " + " | ".join(ms([get(r) for r in res]) for res in e8.values()) + " |")
        lines.append("| 3 | step B (e6) B1, same ranges | "
                     + " | ".join(ms([r["B1_random_rmia"]["trimmed"][metric] for r in res]) for res in e6.values()) + " |")
        for m in ("sim_anneal", "genetic"):
            lines.append(f"| 3 | step B (e6) {m} + phi | "
                         + " | ".join(ms([best_search(r[m]["selected"], metric) for r in res]) for res in e6.values())
                         + " |")
        lines.append("")

    lines += ["## Gap to B1 (AUC, search − B1; > 0 means search wins)", "",
              "| k | method | " + " | ".join(e8) + " |", "|---|---|" + "---|" * len(e8)]
    for k in levels:
        for m in FULL_METHODS:
            if m not in e8[next(iter(e8))][0][k]:
                continue
            lines.append(f"| {k} | {m} | " + " | ".join(
                ms([best_search(r[k][m]["selected"], "auc") - r[k]["B1_random_rmia"]["trimmed"]["auc"] for r in res])
                for res in e8.values()) + " |")

    lines += ["", "## λ chosen on the pseudo-target (per seed)", "", "| k | method | " + " | ".join(e8) + " |",
              "|---|---|" + "---|" * len(e8)]
    for k in levels:
        for m in FULL_METHODS:
            if m in e8[next(iter(e8))][0][k]:
                lines.append(f"| {k} | {m} | " + " | ".join(
                    ",".join(f"{r[k][m]['lambda_tuned']:g}" for r in res) for res in e8.values()) + " |")

    text = "\n".join(lines) + "\n"
    out = os.path.join(ROOT, "demo_cifar10_r14", "heuristic")
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "e8_summary.md"), "w", encoding="utf-8") as f:
        f.write(text)
    sys.stdout.reconfigure(encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
