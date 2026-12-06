"""Step A: which per-query membership signal should the search objective use?

The current objective is the offline RMIA score, built from one number per model:
the softmax probability of the true class. This script keeps the queries fixed
and swaps the signal, using more of each model's output vector:

    rmia      offline RMIA on p_y, ranked against the population (current objective)
    ratio     p_y(target) / mean p_y(OUT refs), no population ranking
    logp      log p_y                              (= minus the cross-entropy loss)
    phi       log(p_y / (1 - p_y))                 (LiRA's logit-scaled confidence)
    margin    logit_y - max_{k != y} logit_k
    mentr     minus the modified entropy (Song & Mittal, 2021), uses the full vector
    negent    minus the entropy of the full vector (label-free)
    phi_z     (phi_target - mean phi_OUT) / std phi_OUT, per query (offline LiRA)
    combo     mean of the standardized phi, margin and mentr differences

Every signal except rmia/ratio/phi_z is turned into a relative score
s_target - mean(s over reference models that are OUT for the source image).

Two evaluations:
  1. landscape  single-query AUC vs rotation / brightness distance from the source image
  2. ranges     the same IN/OUT ranges as run_search.py (same seeds); B random points
                per range, readouts one / mean / max / trimmed (trim tuned on the
                pseudo-target, as the paper). max vs one shows the maximization bias.

No search is run here, so every signal sees exactly the same target queries.

Usage:
    python e5_signals.py --log_dir demo_cifar10 --rot 15 --bri 0.2 --con 0.2 --out ../../demo_cifar10/heuristic/e5_large
"""

import argparse
import json
import os
import time

import numpy as np
import torch
from sklearn.metrics import roc_auc_score, roc_curve

from common import RangeSpec, RMIAScorer, ROOT, apply_transform, load_cifar, load_models, normalize
from run_search import apply_k, make_ranges, tune_k

SIGNALS = ("rmia", "ratio", "logp", "phi", "margin", "mentr", "negent", "phi_z", "combo")
COMBO = ("phi", "margin", "mentr")
EPS = 1e-12


@torch.no_grad()
def model_logits(models, images, batch_size=4096):
    """images [n, 3, 32, 32] in [0, 1] on device. Returns float32 logits [n, M, C] on CPU."""
    out = []
    for start in range(0, len(images), batch_size):
        x = normalize(images[start : start + batch_size])
        with torch.autocast("cuda", dtype=torch.float16):
            out.append(torch.stack([m(x).float() for m in models], 1).cpu())
    return torch.cat(out).numpy().astype(np.float64)


def per_model_stats(logits, y):
    """logits [n, M, C], y [n]. Returns {name: [n, M]} per-model statistics."""
    n, m, c = logits.shape
    onehot = np.zeros((n, 1, c), dtype=bool)
    onehot[np.arange(n), 0, y] = True
    onehot = np.broadcast_to(onehot, logits.shape)
    lse = np.logaddexp.reduce(logits, axis=2)
    z_y = logits[onehot].reshape(n, m)
    others = np.where(onehot, -np.inf, logits)
    lse_others = np.logaddexp.reduce(others, axis=2)
    p = np.exp(logits - lse[..., None])
    p_y = np.exp(z_y - lse)
    mentr = -(1 - p_y) * np.log(np.maximum(p_y, EPS)) - np.where(
        onehot, 0.0, p * np.log(np.maximum(1 - p, EPS))).sum(2)
    return {
        "p": p_y,
        "logp": z_y - lse,
        "phi": z_y - lse_others,
        "margin": z_y - others.max(2),
        "mentr": -mentr,
        "negent": (p * np.log(np.maximum(p, EPS))).sum(2),
    }


class SignalScorer:
    """Turns per-model statistics into relative scores for one scored model (column 0)."""

    def __init__(self, rmia: RMIAScorer):
        self.rmia = rmia
        self.combo_norm = None  # (mean, std) per COMBO signal, set on the pseudo-target

    def scores(self, stats, src_idx):
        """stats: {name: [n, 1 + len(refs)]}, model order (scored, *refs). Returns {signal: [n]}."""
        mask = self.rmia.ref_mask(src_idx)
        k = np.maximum(mask.sum(1), 1)

        def out_mean(a):
            return (a[:, 1:] * mask).sum(1) / k

        res = {"rmia": self.rmia.score_probs(stats["p"], src_idx),
               "ratio": stats["p"][:, 0] / np.maximum(out_mean(stats["p"]), EPS)}
        for name in ("logp", "phi", "margin", "mentr", "negent"):
            res[name] = stats[name][:, 0] - out_mean(stats[name])
        phi_refs = np.where(mask, stats["phi"][:, 1:], np.nan)
        std = np.nanstd(phi_refs, 1, ddof=1)
        floor = np.nanmedian(std)
        res["phi_z"] = res["phi"] / np.maximum(np.nan_to_num(std, nan=floor), 0.1 * floor)
        if self.combo_norm is None:
            self.combo_norm = {s: (res[s].mean(), res[s].std()) for s in COMBO}
        res["combo"] = np.mean([(res[s] - mu) / sd for s, (mu, sd) in self.combo_norm.items()], 0)
        return res


def metrics(scores, is_in):
    fpr, tpr, _ = roc_curve(is_in, scores)
    return {"auc": float(roc_auc_score(is_in, scores)),
            "tpr@1%fpr": float(tpr[fpr <= 0.01].max()),
            "tpr@0.1%fpr": float(tpr[fpr <= 0.001].max())}


def query_stats(models, order, images, labels, theta, device, chunk=20000):
    """Transform images by theta (both [N, ...]) and return per-model stats for `order`."""
    sub = [models[i] for i in order]
    parts = []
    for s in range(0, len(images), chunk):
        x = apply_transform(images[s : s + chunk], torch.tensor(theta[s : s + chunk], device=device))
        parts.append(model_logits(sub, x))
    return per_model_stats(np.concatenate(parts), labels.cpu().numpy())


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
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    device = "cuda:0"
    log_dir = os.path.join(ROOT, args.log_dir)
    out_dir = args.out or os.path.join(log_dir, "heuristic", "e5")
    os.makedirs(out_dir, exist_ok=True)
    spec = RangeSpec(rot=args.rot, bri=args.bri, con=args.con, flip=True)

    images, labels, pop_images, pop_labels = load_cifar()
    models, memberships = load_models(log_dir, device)
    memberships = memberships.astype(bool)
    target = args.target
    paired = target + 1 if target % 2 == 0 else target - 1
    refs = [i for i in range(len(models)) if i not in (target, paired)]
    print(f"target {target}, pseudo-target {paired}, refs {refs}", flush=True)
    pop_stats = per_model_stats(model_logits(models, pop_images.to(device)), pop_labels.numpy())
    pop_probs = pop_stats["p"]

    results = {"args": vars(args), "landscape": {}, "ranges": {}}
    for seed in args.seeds:
        start = time.time()
        rng = np.random.default_rng(seed)
        ev_src, ev_in, ev_low, ev_high = make_ranges(memberships[target], [], args.n_per_class, spec, rng)
        tu_src, tu_in, tu_low, tu_high = make_ranges(memberships[paired], ev_src, args.n_per_class, spec, rng)

        tgt = RMIAScorer(models, memberships, target, refs, pop_probs)
        pseudo = RMIAScorer(models, memberships, paired, refs, pop_probs)
        offline_a = pseudo.tune_offline_a(images[tu_src].to(device), labels[tu_src].to(device), tu_src, tu_in)
        tgt.set_offline_a(offline_a)
        tgt_sig, pseudo_sig = SignalScorer(tgt), SignalScorer(pseudo)

        # ---- ranges: B uniform random points per range (same points for every signal)
        hist = {}
        for tag, scorer, sig, src, low, high in (
            ("tune", pseudo, pseudo_sig, tu_src, tu_low, tu_high),
            ("eval", tgt, tgt_sig, ev_src, ev_low, ev_high),
        ):
            theta = spec.sample_uniform(low, high, rng, args.budget).reshape(-1, 4)
            rep = np.repeat(np.arange(len(src)), args.budget)
            stats = query_stats(models, [scorer.target] + refs, images[src[rep]].to(device),
                                labels[src[rep]].to(device), theta, device)
            sc = sig.scores(stats, src[rep])
            if tag == "tune":  # combo standardization comes from the pseudo-target only
                tgt_sig.combo_norm = pseudo_sig.combo_norm
            hist[tag] = {s: v.reshape(len(src), args.budget) for s, v in sc.items()}

        seed_res = {"offline_a": float(offline_a)}
        for s in SIGNALS:
            ev, tu = hist["eval"][s], hist["tune"][s]
            t_dir, t_k = tune_k(tu, tu_in, ("top", "bottom"))
            readouts = {"one": ev[:, 0], "mean": ev.mean(1), "max": ev.max(1),
                        "trimmed": apply_k(ev, t_dir, t_k)}
            seed_res[s] = {"trim": [t_dir, int(t_k)],
                           **{r: metrics(v, ev_in) for r, v in readouts.items()}}
        results["ranges"][str(seed)] = seed_res
        print(f"[seed {seed}] ranges ({time.time() - start:.0f}s)  "
              + "  ".join(f"{s}={seed_res[s]['trimmed']['auc']:.3f}/{seed_res[s]['max']['auc']:.3f}"
                          for s in SIGNALS), flush=True)

        # ---- landscape (first seed only): identity on all but one parameter
        if seed == args.seeds[0]:
            for name, j, values in (("rot", 0, np.arange(-15, 15.1, 3)),
                                    ("bri", 2, np.round(np.arange(0.8, 1.201, 0.05), 2))):
                rows = []
                for v in values:
                    theta = np.tile(np.array([0, 0, 1, 1], np.float32), (len(ev_src), 1))
                    theta[:, j] = v
                    stats = query_stats(models, [target] + refs, images[ev_src].to(device),
                                        labels[ev_src].to(device), theta, device)
                    sc = tgt_sig.scores(stats, ev_src)
                    rows.append({"value": float(v), **{s: metrics(sc[s], ev_in) for s in SIGNALS}})
                results["landscape"][name] = rows
            ident = next(r for r in results["landscape"]["rot"] if r["value"] == 0)
            print("identity AUC  " + "  ".join(f"{s}={ident[s]['auc']:.3f}" for s in SIGNALS), flush=True)

    with open(os.path.join(out_dir, "e5_signals.json"), "w") as f:
        json.dump(results, f, indent=2)
    print("saved to", out_dir)


if __name__ == "__main__":
    main()
