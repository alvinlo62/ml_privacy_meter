"""Tune search hyperparameters on the pseudo-target (paired model) only; also serves as E4 ablation.

Writes the grid results and the best setting per strategy (by range AUC of the
max readout, or of the tuned top-k readout) to a JSON usable by run_search.py --hparams.

Usage:
    python experiments/heuristic/tune_hparams.py --log_dir demo_cifar10 --target 0 --budget 20
"""

import argparse
import itertools
import json
import os

import numpy as np
from sklearn.metrics import roc_auc_score

from common import RangeObjective, RangeSpec, RMIAScorer, ROOT, load_cifar, load_models, true_class_probs
from run_search import apply_k, make_ranges, tune_k
from search import STRATEGIES

GRIDS = {
    "hill_climb": {"sigma": [0.05, 0.1, 0.2, 0.4], "patience": [3, 5, 10]},
    "sim_anneal": {"sigma": [0.05, 0.1, 0.2, 0.4], "t0": [0.01, 0.05, 0.2]},
    "genetic": {"sigma": [0.05, 0.1, 0.2, 0.4], "pop_size": [5, 10]},
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--log_dir", default="demo_cifar10")
    parser.add_argument("--target", type=int, default=0)
    parser.add_argument("--refs", type=int, nargs="*", default=None)
    parser.add_argument("--budget", type=int, default=20)
    parser.add_argument("--n_per_class", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=100, help="Different from the evaluation seeds.")
    parser.add_argument("--rot", type=float, default=15.0)
    parser.add_argument("--bri", type=float, default=0.2)
    parser.add_argument("--con", type=float, default=0.2)
    parser.add_argument("--no_flip", action="store_true")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    device = "cuda:0"
    spec = RangeSpec(rot=args.rot, bri=args.bri, con=args.con, flip=not args.no_flip)
    images, labels, pop_images, pop_labels = load_cifar()
    models, memberships = load_models(os.path.join(ROOT, args.log_dir), device)
    memberships = memberships.astype(bool)
    paired = args.target + 1 if args.target % 2 == 0 else args.target - 1
    refs = args.refs if args.refs is not None else [
        i for i in range(len(models)) if i not in (args.target, paired)
    ]
    pop_probs = true_class_probs(models, pop_images.to(device), pop_labels.to(device))
    pseudo = RMIAScorer(models, memberships, paired, refs, pop_probs)

    rng = np.random.default_rng(args.seed)
    # Two disjoint range sets on the pseudo-target: one to pick k, one to score the setting
    src, is_in, low, high = make_ranges(memberships[paired], [], 2 * args.n_per_class, spec, rng)
    pseudo.tune_offline_a(images[src].to(device), labels[src].to(device), src, is_in)
    obj = RangeObjective(pseudo, spec, images[src].to(device), labels[src].to(device), src, low, high, device)
    half = np.arange(len(src)) % 2 == 0

    rows = []
    settings = [("random", {})] + [
        (name, dict(zip(grid, values)))
        for name, grid in GRIDS.items()
        for values in itertools.product(*grid.values())
    ]
    for name, kw in settings:
        if name == "genetic" and args.budget % kw["pop_size"]:
            continue
        hist = STRATEGIES[name](obj, len(src), args.budget, np.random.default_rng(args.seed + 1),
                                flip=spec.flip, **kw)
        k_dir, k = tune_k(hist[half], is_in[half])
        row = {
            "strategy": name, "hparams": kw,
            "auc_max": float(roc_auc_score(is_in[~half], hist[~half].max(1))),
            "auc_topk": float(roc_auc_score(is_in[~half], apply_k(hist[~half], k_dir, k))),
            "k": k,
            "max_mean_in": float(hist[is_in].max(1).mean()),
            "max_mean_out": float(hist[~is_in].max(1).mean()),
        }
        rows.append(row)
        print(f"{name:10s} {json.dumps(kw):40s} max={row['auc_max']:.4f} topk={row['auc_topk']:.4f} "
              f"(k={k})  maxIN={row['max_mean_in']:.3f} maxOUT={row['max_mean_out']:.3f}", flush=True)

    best = {}
    for name in GRIDS:
        cand = [r for r in rows if r["strategy"] == name]
        best[name] = max(cand, key=lambda r: max(r["auc_max"], r["auc_topk"]))["hparams"]
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump({"args": vars(args), "grid": rows, "best": best}, f, indent=2)
    with open(args.out.replace(".json", "_best.json"), "w") as f:
        json.dump(best, f, indent=2)
    print("best:", best)


if __name__ == "__main__":
    main()
