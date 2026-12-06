"""E0: how does the RMIA score change with the transformation distance from the source image?

For members / non-members of the target model, sweep one parameter at a time
(the others at identity) and record the mean RMIA score and the point-level AUC.
A slowly decaying member curve means a smooth high-score region that search can
climb; a spike only at identity means the landscape is sharp.

Usage:
    python experiments/heuristic/e0_landscape.py --log_dir demo_cifar10 --target 0 --refs 2 3
"""

import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from common import RMIAScorer, apply_transform, load_cifar, load_models, true_class_probs

SWEEPS = {
    "rot": np.arange(-30, 31, 3, dtype=np.float32),
    "flip": np.array([0, 1], dtype=np.float32),
    "bri": np.round(np.arange(0.6, 1.41, 0.05), 2).astype(np.float32),
    "con": np.round(np.arange(0.6, 1.41, 0.05), 2).astype(np.float32),
}
IDENTITY = np.array([0, 0, 1, 1], dtype=np.float32)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--log_dir", default="demo_cifar10")
    parser.add_argument("--target", type=int, default=0)
    parser.add_argument("--refs", type=int, nargs="+", default=[2, 3])
    parser.add_argument("--n", type=int, default=1000, help="members + non-members")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    out_dir = args.out or os.path.join(args.log_dir, "heuristic", "e0")
    os.makedirs(out_dir, exist_ok=True)

    device = "cuda:0"
    rng = np.random.default_rng(args.seed)
    images, labels, pop_images, pop_labels = load_cifar()
    models, memberships = load_models(args.log_dir, device)
    pop_probs = true_class_probs(models, pop_images.to(device), pop_labels.to(device))
    scorer = RMIAScorer(models, memberships, args.target, args.refs, pop_probs)

    member = memberships[args.target].astype(bool)
    idx = np.concatenate([
        rng.choice(np.where(member)[0], args.n // 2, replace=False),
        rng.choice(np.where(~member)[0], args.n // 2, replace=False),
    ])
    is_in = member[idx]
    x = images[idx].to(device)
    y = labels[idx].to(device)

    results = {}
    for j, name in enumerate(["rot", "flip", "bri", "con"]):
        rows = []
        for v in SWEEPS[name]:
            theta = np.tile(IDENTITY, (len(idx), 1))
            theta[:, j] = v
            s = scorer.score(apply_transform(x, torch.tensor(theta, device=device)), y, idx)
            rows.append({
                "value": float(v),
                "mean_in": float(s[is_in].mean()),
                "mean_out": float(s[~is_in].mean()),
                "auc": float(roc_auc_score(is_in, s)),
            })
        results[name] = rows
        print(name, " ".join(f"{r['value']:g}:{r['auc']:.3f}" for r in rows), flush=True)

    with open(os.path.join(out_dir, "e0_landscape.json"), "w") as f:
        json.dump({"args": vars(args), "results": results}, f, indent=2)

    fig, axes = plt.subplots(2, 4, figsize=(16, 7))
    for j, (name, rows) in enumerate(results.items()):
        v = [r["value"] for r in rows]
        axes[0, j].plot(v, [r["mean_in"] for r in rows], "o-", label="IN (member)")
        axes[0, j].plot(v, [r["mean_out"] for r in rows], "s-", label="OUT")
        axes[0, j].set_title(f"mean RMIA score vs {name}")
        axes[1, j].plot(v, [r["auc"] for r in rows], "o-", color="C2")
        axes[1, j].axhline(0.5, color="gray", ls=":")
        axes[1, j].set_title(f"point-level AUC vs {name}")
        axes[1, j].set_xlabel(name)
    axes[0, 0].legend()
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "e0_landscape.png"), dpi=120)
    print("saved to", out_dir)


if __name__ == "__main__":
    main()
