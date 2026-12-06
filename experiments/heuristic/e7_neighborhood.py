"""Step C: neighbourhood-averaged objective (the third term of the multi-term objective).

Each evaluation of a location theta queries the target at theta and at m - 1
random neighbours within +-s degrees of rotation and +-0.02 s of brightness and
contrast (flip unchanged, clipped to the range box), and returns the mean phi
difference d (step B with lambda = 0). A true member peak keeps its neighbours
high; an isolated noise peak does not. With the budget fixed at B target queries
per range, a strategy can evaluate only B / m locations:

    m = 1   B locations (plain phi search, step B lambda = 0)
    m = 2   B / 2 locations
    m = 5   B / 5 locations

(m, s) is chosen per strategy on the pseudo-target only; every strategy still
spends exactly B target queries per range (asserted). The paper's method
(random sampling + trimmed RMIA) is rerun on the same ranges as B1.

Usage:
    python e7_neighborhood.py --log_dir demo_cifar10 --rot 15 --bri 0.2 --con 0.2 \
        --hparams ../../demo_cifar10/heuristic/tune_large_best.json --out ../../demo_cifar10/heuristic/e7_large
"""

import argparse
import json
import os
import time

import numpy as np

from common import RangeObjective, RangeSpec, RMIAScorer, ROOT, load_cifar, load_models, true_class_probs
from e6_objective import METHODS, PhiLCBObjective, readout_metrics, tune_score
from run_search import make_ranges, run_strategy

CONFIGS = [(1, 0.0), (2, 1.0), (2, 2.0), (5, 1.0), (5, 2.0)]  # (m, s)


class NeighborhoodObjective:
    """u [n, 4] -> mean d over theta and m - 1 neighbours; costs m target queries per range."""

    def __init__(self, base: PhiLCBObjective, m, s, seed):
        self.base, self.m = base, m
        self.radius = np.array([s, 0.0, 0.02 * s, 0.02 * s])
        self.rng = np.random.default_rng(seed)
        self.spec = base.spec
        self.width = np.where(base.high > base.low, base.high - base.low, 1.0)

    @property
    def target_queries(self):
        return self.base.target_queries

    def __call__(self, u):
        theta = self.base.theta(u)
        total = self.base.terms(u)[0]
        for _ in range(self.m - 1):
            nb = theta + self.rng.uniform(-1, 1, theta.shape) * self.radius
            nb = np.clip(nb, self.base.low, self.base.high)
            total = total + self.base.terms((nb - self.base.low) / self.width)[0]
        return self.base.scale * total / self.m


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--log_dir", default="demo_cifar10")
    parser.add_argument("--target", type=int, default=0)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--n_per_class", type=int, default=1000)
    parser.add_argument("--budget", type=int, default=50)
    parser.add_argument("--rot", type=float, default=15.0)
    parser.add_argument("--bri", type=float, default=0.2)
    parser.add_argument("--con", type=float, default=0.2)
    parser.add_argument("--hparams", required=True)
    parser.add_argument("--methods", nargs="+", default=list(METHODS))
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    device = "cuda:0"
    os.makedirs(args.out, exist_ok=True)
    with open(args.hparams) as f:
        hparams = json.load(f)
    spec = RangeSpec(rot=args.rot, bri=args.bri, con=args.con, flip=True)
    images, labels, pop_images, pop_labels = load_cifar()
    models, memberships = load_models(os.path.join(ROOT, args.log_dir), device)
    memberships = memberships.astype(bool)
    target = args.target
    paired = target + 1 if target % 2 == 0 else target - 1
    refs = [i for i in range(len(models)) if i not in (target, paired)]
    pop_probs = true_class_probs(models, pop_images.to(device), pop_labels.to(device))
    budget = args.budget

    for seed in args.seeds:
        if os.path.exists(os.path.join(args.out, f"results_seed{seed}.json")):
            print(f"[seed {seed}] already done, skipped", flush=True)
            continue
        start = time.time()
        rng = np.random.default_rng(seed)
        ev_src, ev_in, ev_low, ev_high = make_ranges(memberships[target], [], args.n_per_class, spec, rng)
        tu_src, tu_in, tu_low, tu_high = make_ranges(memberships[paired], ev_src, args.n_per_class, spec, rng)
        dev = lambda t, s: t[s].to(device)

        # ---- B1: the paper's method on the same ranges
        tgt = RMIAScorer(models, memberships, target, refs, pop_probs)
        pseudo = RMIAScorer(models, memberships, paired, refs, pop_probs)
        tgt.set_offline_a(pseudo.tune_offline_a(dev(images, tu_src), dev(labels, tu_src), tu_src, tu_in))
        rmia_obj = lambda sc, src, lo, hi: RangeObjective(sc, spec, dev(images, src), dev(labels, src),
                                                          src, lo, hi, device)
        b1_ev = run_strategy("random", rmia_obj(tgt, ev_src, ev_low, ev_high), len(ev_src), budget, seed * 7919, {})
        b1_tu = run_strategy("random", rmia_obj(pseudo, tu_src, tu_low, tu_high), len(tu_src), budget,
                             seed * 7919 + 1, {})
        results = {"B1_random_rmia": readout_metrics(b1_ev, b1_tu, ev_in, tu_in)}

        # ---- scale c as in step B
        probe = PhiLCBObjective(models, paired, refs, memberships, spec, dev(images, tu_src),
                                dev(labels, tu_src), tu_src, tu_low, tu_high, device)
        d, _ = probe.terms(np.random.default_rng(seed).uniform(size=(len(tu_src), 4)))
        scale = float(b1_tu.std() / d.std())
        results["scale"] = scale

        def objective(m, s, scored, src, lo, hi, obj_seed):
            base = PhiLCBObjective(models, scored, refs, memberships, spec, dev(images, src),
                                   dev(labels, src), src, lo, hi, device, 0.0, scale)
            return NeighborhoodObjective(base, m, s, obj_seed)

        for name in args.methods:
            per_cfg, tune_scores = {}, {}
            for m, s in CONFIGS:
                locations = budget // m
                if name == "genetic" and locations % hparams.get("genetic", {}).get("pop_size", 5):
                    continue
                key = f"m{m}_s{s:g}"
                tu_obj = objective(m, s, paired, tu_src, tu_low, tu_high, seed + 11)
                tu_hist = run_strategy(name, tu_obj, len(tu_src), locations, seed * 7919 + budget + 1, hparams)
                ev_obj = objective(m, s, target, ev_src, ev_low, ev_high, seed + 13)
                ev_hist = run_strategy(name, ev_obj, len(ev_src), locations, seed * 7919 + budget, hparams)
                assert ev_obj.target_queries == budget * len(ev_src), (name, key, ev_obj.target_queries)
                tune_scores[key] = float(tune_score(tu_hist, tu_in))
                per_cfg[key] = readout_metrics(ev_hist, tu_hist, ev_in, tu_in)
            best = max(tune_scores, key=tune_scores.get)
            results[name] = {"config_tuned": best, "tune_scores": tune_scores,
                             "selected": per_cfg[best], "per_config": per_cfg}
            sel = per_cfg[best]
            print(f"[seed {seed}] {name:10s} {best:8s} "
                  + "  ".join(f"{r}={sel[r]['auc']:.4f}/{sel[r]['tpr@1%fpr']:.3f}" for r in ("max", "topk", "trimmed"))
                  + "   per-config max AUC: "
                  + " ".join(f"{k}:{v['max']['auc']:.3f}" for k, v in per_cfg.items()), flush=True)

        b1 = results["B1_random_rmia"]["trimmed"]
        print(f"[seed {seed}] B1 trimmed={b1['auc']:.4f}/{b1['tpr@1%fpr']:.3f}  ({time.time() - start:.0f}s)", flush=True)
        with open(os.path.join(args.out, f"results_seed{seed}.json"), "w") as f:
            json.dump(results, f, indent=2)
    print("saved to", args.out)


if __name__ == "__main__":
    main()
