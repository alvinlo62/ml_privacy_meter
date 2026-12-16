"""Step E: readouts that correct the max bias (no extra target queries).

The max of B noisy scores is pushed up by noise, more so for ranges whose scores vary more. This
script re-reads the saved [n, B] score histories of e9_seeds_* (k = 12 OUT references, B = 50) with
readouts that try to correct for that. Every parameter is chosen on the pseudo-target histories
(tu) and applied unchanged to the target histories (ev), as in every earlier step.

Readouts (each applied to B1's RMIA histories and to random + phi's histories at the lambda chosen
on the pseudo-target):
    max, mean, topk, trimmed          as before (topk / trimmed tuned on the pseudo-target)
    quantile                          q-th quantile, q tuned
    softmax                           tau * log mean exp(s / tau), tau tuned (between mean and max)
    max_minus_std                     max - c * std, c tuned (penalize ranges whose scores vary a lot)
    debiased_max                      max - (mean + e_B * std), e_B = expected max of B standard normals
    learned                           logistic regression on the sorted scores (best linear L-statistic)

Usage (after run_e9_seeds.sh):
    python e10_readout.py
Writes demo_cifar10_r26/heuristic/e10_readout_summary.md.
"""

import glob
import json
import os
import re
import sys

import numpy as np
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from common import ROOT
from run_search import apply_k, tune_k

sys.stdout.reconfigure(encoding="utf-8")
LEVEL = 12
CONDITIONS = [("demo_cifar10", "large", "No augmentation, large range"),
              ("demo_cifar10", "small", "No augmentation, small range"),
              ("demo_cifar10_aug", "large", "Augmentation, large range"),
              ("demo_cifar10_aug", "small", "Augmentation, small range")]


def expected_max_normal(b, n=200_000, seed=0):
    return float(np.random.default_rng(seed).standard_normal((n // b, b)).max(1).mean())


def grid_readout(fn, grid):
    """Family fn(hist, param) -> [n]; pick param by AUC on the pseudo-target."""
    def readout(tu, tu_in, ev):
        best = max(grid, key=lambda g: roc_auc_score(tu_in, fn(tu, g)))
        return fn(ev, best), best
    return readout


def softmax(h, tau):
    m = h.max(1, keepdims=True)
    return (m + tau * np.log(np.exp((h - m) / tau).mean(1, keepdims=True)))[:, 0]


def make_readouts(b):
    e_b = expected_max_normal(b)
    rel = lambda h: h.std()  # grids are scaled by the overall spread of the pseudo-target scores

    def topk(tu, tu_in, ev):
        d, k = tune_k(tu, tu_in)
        return apply_k(ev, d, k), k

    def trimmed(tu, tu_in, ev):
        d, k = tune_k(tu, tu_in, ("top", "bottom"))
        return apply_k(ev, d, k), f"{d}{k}"

    def soft(tu, tu_in, ev):
        s = rel(tu)
        return grid_readout(lambda h, t: softmax(h, t * s), [0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5])(tu, tu_in, ev)

    def learned(tu, tu_in, ev):
        mu, sd = tu.mean(), tu.std()
        feat = lambda h: np.sort((h - mu) / sd, 1)
        best = None
        for c in (0.01, 0.1, 1.0):
            half = np.arange(len(tu_in)) % 2 == 0
            clf = LogisticRegression(C=c, max_iter=2000).fit(feat(tu[half]), tu_in[half])
            auc = roc_auc_score(tu_in[~half], clf.decision_function(feat(tu[~half])))
            best = max(best or (auc, c), (auc, c))
        clf = LogisticRegression(C=best[1], max_iter=2000).fit(feat(tu), tu_in)
        return clf.decision_function(feat(ev)), best[1]

    return {
        "max": lambda tu, tu_in, ev: (ev.max(1), None),
        "mean": lambda tu, tu_in, ev: (ev.mean(1), None),
        "topk": topk,
        "trimmed": trimmed,
        "quantile": grid_readout(lambda h, q: np.quantile(h, q, axis=1), np.linspace(0.5, 1.0, 11)),
        "softmax": soft,
        "max_minus_std": grid_readout(lambda h, c: h.max(1) - c * h.std(1), [-1, -0.5, 0, 0.25, 0.5, 1, 1.5, 2, 3]),
        "debiased_max": lambda tu, tu_in, ev: (ev.max(1) - ev.mean(1) - e_b * ev.std(1), None),
        "learned": learned,
    }


def load_seed(path):
    seed = int(re.search(r"seed(\d+)", path).group(1))
    z = np.load(path)
    with open(path.replace("histories_", "results_").replace(".npz", ".json")) as f:
        lam = json.load(f)[str(LEVEL)]["random"]["lambda_tuned"]
    return seed, {"ev_in": z["ev_in"], "tu_in": z["tu_in"],
                  "B1": (z[f"k{LEVEL}_B1_tu"], z[f"k{LEVEL}_B1_ev"]),
                  "phi": (z[f"k{LEVEL}_random_l{lam:g}_tu"], z[f"k{LEVEL}_random_l{lam:g}_ev"])}


def main():
    lines = [f"# Step E: max-bias-corrected readouts (k = {LEVEL}, B = 50, seeds 3-9)", "",
             "Range AUC, mean over seeds. Every readout parameter is chosen on the pseudo-target.",
             "Gap = readout AUC - B1 trimmed AUC (the paper's method), paired across seeds; p from a t-test.", ""]
    for log_dir, size, title in CONDITIONS:
        paths = sorted(glob.glob(os.path.join(ROOT, f"{log_dir}_r26", "heuristic", f"e9_seeds_{size}", "histories_seed*.npz")))
        if not paths:
            continue
        data = dict(load_seed(p) for p in paths)
        readouts = make_readouts(next(iter(data.values()))["B1"][0].shape[1])
        auc = {(sig, r): [] for sig in ("B1", "phi") for r in readouts}
        for seed, d in data.items():
            for sig in ("B1", "phi"):
                tu, ev = d[sig]
                for name, fn in readouts.items():
                    s, _ = fn(tu, d["tu_in"], ev)
                    auc[(sig, name)].append(roc_auc_score(d["ev_in"], s))
        base = np.array(auc[("B1", "trimmed")])
        lines += [f"## {title} ({len(data)} seeds)", "",
                  "| readout | RMIA (B1 queries) | gap | p | phi (random + phi queries) | gap | p |", "|---|---|---|---|---|---|---|"]
        for name in readouts:
            cells = []
            for sig in ("B1", "phi"):
                a = np.array(auc[(sig, name)])
                g = a - base
                p = stats.ttest_1samp(g, 0).pvalue if len(g) > 1 and np.any(g != 0) else float("nan")
                cells += [f"{a.mean():.4f}", f"{g.mean():+.4f}", "–" if np.isnan(p) else f"{p:.3f}"]
            lines.append(f"| {name} | " + " | ".join(cells) + " |")
        lines.append("")
        best = max(auc, key=lambda k: np.mean(auc[k]))
        print(f"{title}: B1 trimmed={base.mean():.4f}  best={best} {np.mean(auc[best]):.4f}")
    out = os.path.join(ROOT, "demo_cifar10_r26", "heuristic", "e10_readout_summary.md")
    with open(out, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print("saved to", out)


if __name__ == "__main__":
    main()
