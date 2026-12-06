"""Step B: a two-term search objective that penalizes points where noise is likely.

For a query T_theta(x) of a range built from source image x:

    d(theta)     = phi_target - mean phi over reference models that are OUT for x
    sigma(theta) = std of phi over those OUT reference models
    J(theta)     = c * (d - lambda * sigma)

phi = log(p_y / (1 - p_y)) is the signal picked in step A (no ceiling at 1.0, robust
under max). The second term is a lower-confidence-bound penalty: where models that
never saw x disagree, a high d is more likely noise. It uses only reference models,
so every strategy still spends exactly B target queries per range. lambda = 0 is
plain phi search. c rescales d to the spread of the RMIA score so the search
hyperparameters tuned for RMIA (tune_*_best.json) keep their meaning.

lambda and the top-k / trim readouts are chosen on the pseudo-target only. The
paper's method (random sampling + trimmed RMIA) is rerun on the same ranges as B1.

Usage:
    python e6_objective.py --log_dir demo_cifar10 --rot 15 --bri 0.2 --con 0.2 \
        --hparams ../../demo_cifar10/heuristic/tune_large_best.json --out ../../demo_cifar10/heuristic/e6_large
"""

import argparse
import json
import os
import time

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from common import (
    RangeObjective, RangeSpec, RMIAScorer, ROOT, apply_transform, load_cifar, load_models, true_class_probs,
)
from e5_signals import metrics, model_logits, per_model_stats
from run_search import apply_k, make_ranges, run_strategy, tune_k

METHODS = ("random", "hill_climb", "sim_anneal", "genetic")
LAMBDAS = (0.0, 0.5, 1.0, 2.0)


class PhiLCBObjective:
    """Same interface as RangeObjective: u [n, 4] -> J [n]; counts target queries."""

    def __init__(self, models, scored, refs, memberships, spec, images, labels, src, low, high,
                 device, lam=0.0, scale=1.0):
        self.models = [models[scored]] + [models[r] for r in refs]
        self.out_mask = ~memberships[refs][:, src].T  # [n, len(refs)]
        self.spec, self.images, self.labels, self.src = spec, images, labels, src
        self.low, self.high, self.device = low, high, device
        self.lam, self.scale = lam, scale
        self.target_queries = 0

    def theta(self, u):
        theta = self.low + u * (self.high - self.low)
        theta[:, 1] = np.round(theta[:, 1])
        return theta

    def terms(self, u):
        theta = torch.tensor(self.theta(u), dtype=torch.float32, device=self.device)
        logits = model_logits(self.models, apply_transform(self.images, theta))
        self.target_queries += len(u)
        phi = per_model_stats(logits, self.labels.cpu().numpy())["phi"]
        refs = np.where(self.out_mask, phi[:, 1:], np.nan)
        return phi[:, 0] - np.nanmean(refs, 1), np.nanstd(refs, 1, ddof=1)

    def __call__(self, u):
        d, sigma = self.terms(u)
        return self.scale * (d - self.lam * sigma)


def readout_metrics(ev_hist, tu_hist, ev_in, tu_in):
    k_dir, k = tune_k(tu_hist, tu_in)
    t_dir, t_k = tune_k(tu_hist, tu_in, ("top", "bottom"))
    readouts = {"max": ev_hist.max(1), "topk": apply_k(ev_hist, k_dir, k),
                "trimmed": apply_k(ev_hist, t_dir, t_k)}
    res = {r: metrics(v, ev_in) for r, v in readouts.items()}
    res["k"], res["trim"] = int(k), [t_dir, int(t_k)]
    res["max_mean_in"] = float(ev_hist[ev_in].max(1).mean())
    res["max_mean_out"] = float(ev_hist[~ev_in].max(1).mean())
    return res


def tune_score(hist, is_in):
    """Pseudo-target selection score: k picked on one half, AUC (max or top-k) on the other."""
    half = np.arange(len(is_in)) % 2 == 0
    k_dir, k = tune_k(hist[half], is_in[half])
    return max(roc_auc_score(is_in[~half], hist[~half].max(1)),
               roc_auc_score(is_in[~half], apply_k(hist[~half], k_dir, k)))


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
    parser.add_argument("--lambdas", type=float, nargs="+", default=list(LAMBDAS))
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

        # ---- scale c: match the spread of d to the RMIA score (pseudo-target, random points)
        probe = PhiLCBObjective(models, paired, refs, memberships, spec, dev(images, tu_src),
                                dev(labels, tu_src), tu_src, tu_low, tu_high, device)
        d, _ = probe.terms(np.random.default_rng(seed).uniform(size=(len(tu_src), 4)))
        scale = float(b1_tu.std() / d.std())
        results["scale"] = scale

        def objective(lam, scored, src, lo, hi):
            return PhiLCBObjective(models, scored, refs, memberships, spec, dev(images, src),
                                   dev(labels, src), src, lo, hi, device, lam, scale)

        for name in args.methods:
            per_lam, tune_scores = {}, {}
            for lam in args.lambdas:
                tu_obj = objective(lam, paired, tu_src, tu_low, tu_high)
                tu_hist = run_strategy(name, tu_obj, len(tu_src), budget, seed * 7919 + budget + 1, hparams)
                ev_obj = objective(lam, target, ev_src, ev_low, ev_high)
                ev_hist = run_strategy(name, ev_obj, len(ev_src), budget, seed * 7919 + budget, hparams)
                assert ev_obj.target_queries == budget * len(ev_src), (name, lam)
                tune_scores[lam] = float(tune_score(tu_hist, tu_in))
                per_lam[str(lam)] = readout_metrics(ev_hist, tu_hist, ev_in, tu_in)
            best_lam = max(tune_scores, key=tune_scores.get)
            results[name] = {"lambda_tuned": best_lam, "tune_scores": tune_scores,
                             "selected": per_lam[str(best_lam)], "per_lambda": per_lam}
            sel = per_lam[str(best_lam)]
            print(f"[seed {seed}] {name:10s} lambda={best_lam:g}  "
                  + "  ".join(f"{r}={sel[r]['auc']:.4f}/{sel[r]['tpr@1%fpr']:.3f}" for r in ("max", "topk", "trimmed"))
                  + "   per-lambda max AUC: "
                  + " ".join(f"{l}:{v['max']['auc']:.3f}" for l, v in per_lam.items()), flush=True)

        b1 = results["B1_random_rmia"]["trimmed"]
        print(f"[seed {seed}] B1 trimmed={b1['auc']:.4f}/{b1['tpr@1%fpr']:.3f}  ({time.time() - start:.0f}s)", flush=True)
        with open(os.path.join(args.out, f"results_seed{seed}.json"), "w") as f:
            json.dump(results, f, indent=2)
    print("saved to", args.out)


if __name__ == "__main__":
    main()
