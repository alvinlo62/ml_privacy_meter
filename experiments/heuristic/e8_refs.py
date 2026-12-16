"""Step D: does more reference models help? (3 -> 4 -> 6 OUT references per image)

Steps B and C suggested that the bottleneck is single-query noise, which the 3 OUT
reference models per image cannot estimate well. This script reruns the paper's
method (B1) and the phi objective of step B with more reference models.

Models 2k and 2k + 1 are trained on complementary halves, so every reference pair
contributes exactly one OUT model per image. With k reference pairs:

    k = 3   models 2-7    (the setting of all earlier experiments; sanity check against e6_*)
    k = 4   models 2-9
    k = 6   models 2-13   (needs demo_cifar10*_r14, made by train_r14.sh)

For each k this reports
  * point AUC: one query at the original image (RMIA and the phi difference d)
  * B1: random sampling + trimmed RMIA
  * phi objective J = c * (d - lambda * sigma) with random / sim_anneal / genetic search,
    lambda chosen on the pseudo-target only (as in step B)

Ranges are made exactly as in every earlier experiment, so k = 3 here equals e6_*.

Usage:
    python e8_refs.py --log_dir demo_cifar10_r14 --rot 15 --bri 0.2 --con 0.2 \
        --hparams ../../demo_cifar10/heuristic/tune_large_best.json --out ../../demo_cifar10_r14/heuristic/e8_large
"""

import argparse
import json
import os
import time

import numpy as np
import torch

from common import (
    RangeObjective, RangeSpec, RMIAScorer, ROOT, apply_transform, load_cifar, load_models, true_class_probs,
)
from e5_signals import metrics, model_logits, per_model_stats
from e6_objective import PhiLCBObjective, readout_metrics, tune_score
from run_search import make_ranges, run_strategy

LEVELS = (3, 4, 6)
FULL_METHODS = ("random", "sim_anneal", "genetic")
LAMBDAS = (0.0, 0.5, 1.0)


def out_ref_stats(ref_models, out_mask, x, y):
    """Run each reference model only on the queries it is OUT for (the IN ones are never used).

    ref_models [R], out_mask [n, R] bool, x [n, 3, 32, 32] on device, y [n] numpy.
    Returns p [n, R] (0 where IN) and phi [n, R] (NaN where IN). Halves the reference compute,
    since each model of a complementary pair is OUT for half of the images.
    """
    n, r = out_mask.shape
    p, phi = np.zeros((n, r)), np.full((n, r), np.nan)
    for j, model in enumerate(ref_models):
        idx = np.flatnonzero(out_mask[:, j])
        if len(idx):
            st = per_model_stats(model_logits([model], x[idx]), y[idx])
            p[idx, j], phi[idx, j] = st["p"][:, 0], st["phi"][:, 0]
    return p, phi


class FastPhiObjective(PhiLCBObjective):
    """PhiLCBObjective that queries reference models only where they are OUT (same values)."""

    def terms(self, u):
        theta = torch.tensor(self.theta(u), dtype=torch.float32, device=self.device)
        x = apply_transform(self.images, theta)
        y = self.labels.cpu().numpy()
        self.target_queries += len(u)
        phi_t = per_model_stats(model_logits(self.models[:1], x), y)["phi"][:, 0]
        _, phi = out_ref_stats(self.models[1:], self.out_mask, x, y)
        return phi_t - np.nanmean(phi, 1), np.nanstd(phi, 1, ddof=1)


class FastRMIAScorer(RMIAScorer):
    """RMIAScorer that queries reference models only where they are OUT (same scores)."""

    def score(self, images, labels, src_idx):
        self.target_queries += len(images)
        p_t = true_class_probs([self.models[self.target]], images, labels)[:, 0]
        p, _ = out_ref_stats([self.models[r] for r in self.refs], self.ref_mask(src_idx), images,
                             labels.cpu().numpy())
        return self.score_probs(np.column_stack([p_t, p]), src_idx)


def point_metrics(models, scored, refs, memberships, rmia, images, labels, src, is_in, device):
    """One query at the original image: RMIA score and phi difference d."""
    x, y = images[src].to(device), labels[src].to(device)
    out = {"rmia": metrics(rmia.score(x, y, src), is_in)}
    phi = per_model_stats(model_logits([models[scored]] + [models[r] for r in refs], x), y.cpu().numpy())["phi"]
    out_mask = ~memberships[refs][:, src].T
    d = phi[:, 0] - np.nanmean(np.where(out_mask, phi[:, 1:], np.nan), 1)
    out["phi"] = metrics(d, is_in)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--log_dir", default="demo_cifar10_r14")
    parser.add_argument("--target", type=int, default=0)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--n_per_class", type=int, default=1000)
    parser.add_argument("--budget", type=int, default=50)
    parser.add_argument("--rot", type=float, default=15.0)
    parser.add_argument("--bri", type=float, default=0.2)
    parser.add_argument("--con", type=float, default=0.2)
    parser.add_argument("--hparams", required=True)
    parser.add_argument("--levels", type=int, nargs="+", default=list(LEVELS),
                        help="Numbers of reference pairs (= OUT references per image).")
    parser.add_argument("--full_levels", type=int, nargs="+", default=[6],
                        help="Levels that run every search method; the others run random search only.")
    parser.add_argument("--lambdas", type=float, nargs="+", default=list(LAMBDAS))
    parser.add_argument("--fast", action="store_true",
                        help="Query reference models only where they are OUT (same results, about 2x faster).")
    parser.add_argument("--save_hist", action="store_true",
                        help="Also save every [n, B] score history to histories_seed{seed}.npz (for readout studies).")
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
    pairs = [(i, i + 1) for i in range(0, len(models), 2) if target not in (i, i + 1)]
    assert max(args.levels) <= len(pairs), f"only {len(pairs)} reference pairs in {args.log_dir}"
    for a, b in pairs:
        assert not (memberships[a] & memberships[b]).any(), f"models {a}, {b} are not complementary"
    pop_probs = true_class_probs(models, pop_images.to(device), pop_labels.to(device))
    budget = args.budget

    for seed in args.seeds:
        path = os.path.join(args.out, f"results_seed{seed}.json")
        if os.path.exists(path):
            print(f"[seed {seed}] already done, skipped", flush=True)
            continue
        start = time.time()
        rng = np.random.default_rng(seed)
        ev_src, ev_in, ev_low, ev_high = make_ranges(memberships[target], [], args.n_per_class, spec, rng)
        tu_src, tu_in, tu_low, tu_high = make_ranges(memberships[paired], ev_src, args.n_per_class, spec, rng)
        dev = lambda t, s: t[s].to(device)
        results = {}
        hist = {"ev_in": ev_in, "tu_in": tu_in, "ev_src": ev_src, "tu_src": tu_src}

        for level in args.levels:
            refs = [m for pair in pairs[:level] for m in pair]
            res = {"refs": refs}
            Scorer, Objective = (FastRMIAScorer, FastPhiObjective) if args.fast else (RMIAScorer, PhiLCBObjective)
            tgt = Scorer(models, memberships, target, refs, pop_probs)
            pseudo = Scorer(models, memberships, paired, refs, pop_probs)
            res["offline_a"] = pseudo.tune_offline_a(dev(images, tu_src), dev(labels, tu_src), tu_src, tu_in)
            tgt.set_offline_a(res["offline_a"])
            res["point"] = point_metrics(models, target, refs, memberships, tgt, images, labels, ev_src, ev_in, device)

            # ---- B1: the paper's method
            rmia_obj = lambda sc, src, lo, hi: RangeObjective(sc, spec, dev(images, src), dev(labels, src),
                                                              src, lo, hi, device)
            b1_ev = run_strategy("random", rmia_obj(tgt, ev_src, ev_low, ev_high), len(ev_src), budget,
                                 seed * 7919, {})
            b1_tu = run_strategy("random", rmia_obj(pseudo, tu_src, tu_low, tu_high), len(tu_src), budget,
                                 seed * 7919 + 1, {})
            res["B1_random_rmia"] = readout_metrics(b1_ev, b1_tu, ev_in, tu_in)
            hist[f"k{level}_B1_ev"], hist[f"k{level}_B1_tu"] = b1_ev, b1_tu

            # ---- phi objective, scale c as in step B
            probe = Objective(models, paired, refs, memberships, spec, dev(images, tu_src),
                                    dev(labels, tu_src), tu_src, tu_low, tu_high, device)
            d, _ = probe.terms(np.random.default_rng(seed).uniform(size=(len(tu_src), 4)))
            scale = float(b1_tu.std() / d.std())
            res["scale"] = scale

            def objective(lam, scored, src, lo, hi):
                return Objective(models, scored, refs, memberships, spec, dev(images, src),
                                       dev(labels, src), src, lo, hi, device, lam, scale)

            methods = FULL_METHODS if level in args.full_levels else ("random",)
            for name in methods:
                per_lam, tune_scores = {}, {}
                for lam in args.lambdas:
                    tu_obj = objective(lam, paired, tu_src, tu_low, tu_high)
                    tu_hist = run_strategy(name, tu_obj, len(tu_src), budget, seed * 7919 + budget + 1, hparams)
                    ev_obj = objective(lam, target, ev_src, ev_low, ev_high)
                    ev_hist = run_strategy(name, ev_obj, len(ev_src), budget, seed * 7919 + budget, hparams)
                    assert ev_obj.target_queries == budget * len(ev_src), (name, lam)
                    tune_scores[lam] = float(tune_score(tu_hist, tu_in))
                    per_lam[str(lam)] = readout_metrics(ev_hist, tu_hist, ev_in, tu_in)
                    hist[f"k{level}_{name}_l{lam:g}_ev"], hist[f"k{level}_{name}_l{lam:g}_tu"] = ev_hist, tu_hist
                best_lam = max(tune_scores, key=tune_scores.get)
                res[name] = {"lambda_tuned": best_lam, "tune_scores": tune_scores,
                             "selected": per_lam[str(best_lam)], "per_lambda": per_lam}

            b1 = res["B1_random_rmia"]["trimmed"]
            line = (f"[seed {seed}] k={level} point rmia={res['point']['rmia']['auc']:.4f} "
                    f"phi={res['point']['phi']['auc']:.4f} | B1 trimmed={b1['auc']:.4f}/{b1['tpr@1%fpr']:.3f}")
            for name in methods:
                sel = res[name]["selected"]
                best = max(("max", "topk", "trimmed"), key=lambda r: sel[r]["auc"])
                line += f" | {name} l={res[name]['lambda_tuned']:g} {best}={sel[best]['auc']:.4f}"
            print(line + f"  ({time.time() - start:.0f}s)", flush=True)
            results[str(level)] = res

        if args.save_hist:
            np.savez_compressed(os.path.join(args.out, f"histories_seed{seed}.npz"),
                                **{k: v.astype(np.float32) if v.dtype.kind == "f" else v for k, v in hist.items()})
        with open(path, "w") as f:
            json.dump(results, f, indent=2)
    print("saved to", args.out)


if __name__ == "__main__":
    main()
