"""E1-E3: random sampling vs heuristic search inside CIFAR-10 ranges, at equal query budgets.

For each seed, IN ranges are built from members of the target model and OUT
ranges from non-members. Every strategy spends exactly B target-model queries
per range; the per-query RMIA scores are then aggregated into one range score:

    max        largest score found (GLRT-style)
    topk       mean of the k best scores, k tuned on the pseudo-target
    trimmed    the paper's trimmed mean (direction and k tuned on the pseudo-target)
    calibrated max minus the mean max found by the same search on reference models
               that are OUT for the range's source image (per-range null; costs
               no extra target queries)

All tuning (offline_a, k, trimming, FPR thresholds) uses the paired model as a
pseudo-target on a disjoint set of ranges, never the target model.

Usage:
    python experiments/heuristic/run_search.py --log_dir demo_cifar10 --target 0 --seeds 0 1 2
"""

import argparse
import json
import os
import time

import numpy as np
import torch
from sklearn.metrics import roc_auc_score, roc_curve

from common import (
    RangeObjective, RangeSpec, RMIAScorer, ROOT, load_cifar, load_models, true_class_probs,
)
from search import STRATEGIES


def attack_metrics(scores, is_in):
    fpr, tpr, _ = roc_curve(is_in, scores)
    return {
        "auc": float(roc_auc_score(is_in, scores)),
        "tpr@1%fpr": float(tpr[fpr <= 0.01].max()),
        "tpr@0.1%fpr": float(tpr[fpr <= 0.001].max()),
    }


def topk_mean(history, k):
    return -np.sort(-history, 1)[:, :k].mean(1)


def bottomk_mean(history, k):
    return np.sort(history, 1)[:, :k].mean(1)


def tune_k(history, is_in, directions=("top",)):
    """Pick (direction, k) maximizing AUC on the pseudo-target."""
    best = (-1.0, "top", 1)
    for k in range(1, history.shape[1] + 1):
        for d in directions:
            s = (topk_mean if d == "top" else bottomk_mean)(history, k)
            best = max(best, (roc_auc_score(is_in, s), d, k), key=lambda b: b[0])
    return best[1], best[2]


def apply_k(history, direction, k):
    return (topk_mean if direction == "top" else bottomk_mean)(history, k)


def make_ranges(member_mask, exclude, n_per_class, spec, rng):
    """Pick IN (member) and OUT (non-member) source images and their range boxes."""
    pool_in = np.setdiff1d(np.where(member_mask)[0], exclude)
    pool_out = np.setdiff1d(np.where(~member_mask)[0], exclude)
    src = np.concatenate([
        rng.choice(pool_in, n_per_class, replace=False),
        rng.choice(pool_out, n_per_class, replace=False),
    ])
    is_in = member_mask[src]
    low, high = spec.bounds(spec.sample_offsets(len(src), rng))
    return src, is_in, low, high


def run_strategy(name, objective, n, budget, seed, hparams):
    rng = np.random.default_rng(seed)
    return STRATEGIES[name](objective, n, budget, rng, flip=objective.spec.flip, **hparams.get(name, {}))


def calibration_null(name, objective, scorers, budget, seed, hparams):
    """Mean search-max over reference models that are OUT for each range's source image."""
    total = np.zeros(len(objective.src_idx))
    count = np.zeros(len(objective.src_idx))
    for j, scorer in enumerate(scorers):
        mask = ~scorer.memberships[scorer.target, objective.src_idx]
        sub = objective.subset(mask, scorer)
        hist = run_strategy(name, sub, mask.sum(), budget, seed + 1000 * (j + 1), hparams)
        total[mask] += hist.max(1)
        count[mask] += 1
    return total / np.maximum(count, 1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--log_dir", default="demo_cifar10")
    parser.add_argument("--target", type=int, default=0)
    parser.add_argument("--refs", type=int, nargs="*", default=None,
                        help="Default: every model except the target and its paired model.")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--n_per_class", type=int, default=1000)
    parser.add_argument("--budgets", type=int, nargs="+", default=[10, 20, 50])
    parser.add_argument("--methods", nargs="+", default=list(STRATEGIES))
    parser.add_argument("--rot", type=float, default=15.0)
    parser.add_argument("--bri", type=float, default=0.2)
    parser.add_argument("--con", type=float, default=0.2)
    parser.add_argument("--no_flip", action="store_true")
    parser.add_argument("--hparams", default=None, help="JSON file {strategy: {kwarg: value}}")
    parser.add_argument("--no_calibration", action="store_true")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    device = "cuda:0"
    log_dir = os.path.join(ROOT, args.log_dir)
    out_dir = args.out or os.path.join(log_dir, "heuristic", "main")
    os.makedirs(out_dir, exist_ok=True)
    hparams = {}
    if args.hparams:
        with open(args.hparams) as f:
            hparams = json.load(f)
    spec = RangeSpec(rot=args.rot, bri=args.bri, con=args.con, flip=not args.no_flip)

    images, labels, pop_images, pop_labels = load_cifar()
    models, memberships = load_models(log_dir, device)
    memberships = memberships.astype(bool)
    target = args.target
    paired = target + 1 if target % 2 == 0 else target - 1
    refs = args.refs if args.refs is not None else [
        i for i in range(len(models)) if i not in (target, paired)
    ]
    print(f"target {target}, pseudo-target {paired}, refs {refs}", flush=True)
    pop_probs = true_class_probs(models, pop_images.to(device), pop_labels.to(device))

    for seed in args.seeds:
        start = time.time()
        rng = np.random.default_rng(seed)
        torch.manual_seed(seed)
        ev_src, ev_in, ev_low, ev_high = make_ranges(memberships[target], [], args.n_per_class, spec, rng)
        tu_src, tu_in, tu_low, tu_high = make_ranges(memberships[paired], ev_src, args.n_per_class, spec, rng)

        tgt = RMIAScorer(models, memberships, target, refs, pop_probs)
        pseudo = RMIAScorer(models, memberships, paired, refs, pop_probs)
        offline_a = pseudo.tune_offline_a(
            images[tu_src].to(device), labels[tu_src].to(device), tu_src, tu_in
        )
        tgt.set_offline_a(offline_a)
        null_scorers = [
            RMIAScorer(models, memberships, r, [m for m in refs if m != r], pop_probs, offline_a)
            for r in refs
        ]

        def objective(scorer, src, low, high):
            return RangeObjective(scorer, spec, images[src].to(device), labels[src].to(device),
                                  src, low, high, device)

        ev_obj = objective(tgt, ev_src, ev_low, ev_high)
        tu_obj = objective(pseudo, tu_src, tu_low, tu_high)
        n = len(ev_src)

        results = {"offline_a": float(offline_a), "spec": spec.to_dict(), "budgets": {}}
        histories = {}
        for budget in args.budgets:
            res_b = {}
            for name in args.methods:
                t0 = time.time()
                q0 = tgt.target_queries
                ev_hist = run_strategy(name, ev_obj, n, budget, seed * 7919 + budget, hparams)
                queries = (tgt.target_queries - q0) / n
                assert queries == budget, (name, queries)
                tu_hist = run_strategy(name, tu_obj, n, budget, seed * 7919 + budget + 1, hparams)
                histories[f"B{budget}_{name}_eval"] = ev_hist.astype(np.float32)
                histories[f"B{budget}_{name}_tune"] = tu_hist.astype(np.float32)

                readouts = {"max": ev_hist.max(1)}
                k_dir, k = tune_k(tu_hist, tu_in)
                readouts["topk"] = apply_k(ev_hist, k_dir, k)
                t_dir, t_k = tune_k(tu_hist, tu_in, ("top", "bottom"))
                readouts["trimmed"] = apply_k(ev_hist, t_dir, t_k)
                if not args.no_calibration:
                    null = calibration_null(name, ev_obj, null_scorers, budget, seed, hparams)
                    readouts["calibrated"] = readouts["max"] - null
                    histories[f"B{budget}_{name}_null"] = null.astype(np.float32)

                # FPR control: thresholds set on pseudo-target OUT ranges, applied to the target
                tu_max = tu_hist.max(1)
                fpr_ctrl = {}
                for q in (0.99, 0.999):
                    thr = np.quantile(tu_max[~tu_in], q)
                    pred = readouts["max"] > thr
                    fpr_ctrl[f"nominal_fpr_{1 - q:.3f}"] = {
                        "fpr": float(pred[~ev_in].mean()), "tpr": float(pred[ev_in].mean()),
                    }
                res_b[name] = {
                    "target_queries_per_range": queries,
                    "k": [k_dir, k], "trim": [t_dir, t_k],
                    "readouts": {r: attack_metrics(s, ev_in) for r, s in readouts.items()},
                    "max_mean_in": float(readouts["max"][ev_in].mean()),
                    "max_mean_out": float(readouts["max"][~ev_in].mean()),
                    "fpr_control_max": fpr_ctrl,
                }
                print(f"[seed {seed} B={budget} {name:10s}] "
                      + "  ".join(f"{r}={m['auc']:.4f}/{m['tpr@1%fpr']:.3f}"
                                  for r, m in res_b[name]["readouts"].items())
                      + f"  ({time.time() - t0:.0f}s)", flush=True)
            results["budgets"][str(budget)] = res_b

        np.savez_compressed(os.path.join(out_dir, f"histories_seed{seed}.npz"),
                            is_in=ev_in, tune_is_in=tu_in, src=ev_src, **histories)
        with open(os.path.join(out_dir, f"results_seed{seed}.json"), "w") as f:
            json.dump(results, f, indent=2)
        print(f"seed {seed} done in {time.time() - start:.0f}s", flush=True)


if __name__ == "__main__":
    main()
