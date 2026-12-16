"""Is random + phi really better than the paper's method (B1) at k = 12 OUT references?

Combines seeds 0-2 (demo_cifar10*_r26/heuristic/e8_*) with seeds 3-9 (e9_seeds_*) and runs paired
tests across seeds on the AUC gap  random + phi - B1.

Two readouts for random + phi:
  * fair:       top-k with k chosen on the pseudo-target (k = 1 is plain max), nothing chosen on the target
  * optimistic: better of max / top-k on the target (what e8_plot.py reports)
B1 always uses its trimmed readout (the paper's method).

Writes demo_cifar10_r26/heuristic/e9_seeds_summary.md.
"""

import glob
import json
import os
import re
import sys

import numpy as np
from scipy import stats

from common import ROOT

sys.stdout.reconfigure(encoding="utf-8")
LEVEL = "12"
CONDITIONS = [("demo_cifar10", "large", "No augmentation, large range"),
              ("demo_cifar10", "small", "No augmentation, small range"),
              ("demo_cifar10_aug", "large", "Augmentation, large range"),
              ("demo_cifar10_aug", "small", "Augmentation, small range")]


def load(log_dir, size):
    rows = {}
    for sub in (f"e8_{size}", f"e9_seeds_{size}"):
        for path in glob.glob(os.path.join(ROOT, f"{log_dir}_r26", "heuristic", sub, "results_seed*.json")):
            seed = int(re.search(r"seed(\d+)", path).group(1))
            with open(path) as f:
                r = json.load(f)[LEVEL]
            sel = r["random"]["selected"]
            rows[seed] = {"b1": r["B1_random_rmia"]["trimmed"]["auc"], "fair": sel["topk"]["auc"],
                          "opt": max(sel["max"]["auc"], sel["topk"]["auc"]), "lam": r["random"]["lambda_tuned"]}
    return dict(sorted(rows.items()))


def test(gap):
    t = stats.ttest_1samp(gap, 0.0)
    w = stats.wilcoxon(gap) if len(gap) >= 6 and np.any(gap != 0) else None
    return t.pvalue, (w.pvalue if w else float("nan"))


def main():
    lines = [f"# k = {LEVEL} OUT references: random + phi vs B1 across seeds", "",
             "Gap = AUC(random + phi) - AUC(B1 trimmed). p-values are two-sided, across seeds (paired).",
             "Fair readout: top-k with k chosen on the pseudo-target. Optimistic: better of max / top-k on the target.",
             "", "| condition | seeds | B1 | random + phi (fair) | gap (fair) | wins | t-test p | Wilcoxon p | gap (optimistic) |",
             "|---|---|---|---|---|---|---|---|---|"]
    per_seed = ["", "## Per seed (fair gap)", "", "| condition | " + " | ".join(f"seed {s}" for s in range(10)) + " |",
                "|---|" + "---|" * 10]
    for log_dir, size, title in CONDITIONS:
        rows = load(log_dir, size)
        if not rows:
            continue
        b1 = np.array([r["b1"] for r in rows.values()])
        fair = np.array([r["fair"] for r in rows.values()])
        opt = np.array([r["opt"] for r in rows.values()])
        gap, gap_opt = fair - b1, opt - b1
        p_t, p_w = test(gap)
        lines.append(f"| {title} | {len(rows)} | {b1.mean():.4f} | {fair.mean():.4f} | {gap.mean():+.4f} ± {gap.std(ddof=1):.4f} "
                     f"| {int((gap > 0).sum())}/{len(gap)} | {p_t:.3f} | {p_w:.3f} | {gap_opt.mean():+.4f} |")
        cells = [f"{rows[s]['fair'] - rows[s]['b1']:+.4f}" if s in rows else "–" for s in range(10)]
        per_seed.append(f"| {title} | " + " | ".join(cells) + " |")
        print(f"{title}: n={len(rows)} gap={gap.mean():+.4f}±{gap.std(ddof=1):.4f} wins={int((gap > 0).sum())} "
              f"t p={p_t:.3f} wilcoxon p={p_w:.3f}")
    out = os.path.join(ROOT, "demo_cifar10_r26", "heuristic", "e9_seeds_summary.md")
    with open(out, "w", encoding="utf-8") as f:
        f.write("\n".join(lines + per_seed) + "\n")
    print("saved to", out)


if __name__ == "__main__":
    main()
