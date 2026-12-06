"""Compare RaMIA aggregation methods on the same trained models.

Reuses the Privacy Meter pipeline (dataset, models, range sampling, signals) and
evaluates several ways of aggregating the per-sample RMIA scores of a range into
one range score. Variance comes from (1) using every trained model as the target
and (2) re-sampling the ranges / auditing subset with different seeds.

Usage:
    python experiments/ramia_aggregation.py --cf configs/ramia/purchase_missingvalues.yaml --seeds 0 1 2
"""

import argparse
import copy
import json
import logging
import math
import os
import sys
import time

import numpy as np
import yaml
from sklearn.metrics import auc, roc_curve
from torch.utils.data import Subset

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from attacks import run_rmia, tune_offline_a  # noqa: E402
from audit import compute_attack_results, sample_auditing_dataset  # noqa: E402
from dataset.range_dataset import RangeDataset, RangeSampler  # noqa: E402
from get_signals import get_model_signals  # noqa: E402
from models.utils import load_models  # noqa: E402
from modules.ramia.ramia_scores import get_bottomk, get_topk  # noqa: E402
from util import initialize_seeds, load_dataset  # noqa: E402


def range_auc(scores, memberships):
    fpr, tpr, _ = roc_curve(memberships, scores)
    return auc(fpr, tpr)


def tune_trim(ref_scores, ref_memberships):
    """Pick how many samples to keep (top-k or bottom-k mean) on the paired model."""
    best = (0.0, "bottom", ref_scores.shape[1])
    for k in range(1, ref_scores.shape[1] + 1):
        for direction, fn in (("bottom", get_topk), ("top", get_bottomk)):
            # "bottom" trims the lowest scores, i.e. keeps the top-k
            score = range_auc(fn(ref_scores, k).mean(1), ref_memberships)
            if score > best[0]:
                best = (score, direction, k)
    return best[1], best[2]


def apply_trim(scores, direction, k):
    return (get_topk if direction == "bottom" else get_bottomk)(scores, k).mean(1)


# Each aggregator maps (target range scores [N, n], paired-model range scores, paired memberships)
# to one score per range. Tuned aggregators may only look at the paired model.
AGGREGATORS = {
    "mean": lambda s, rs, rm: s.mean(1),
    "median": lambda s, rs, rm: np.median(s, 1),
    "max": lambda s, rs, rm: s.max(1),
    "trimmed_mean (paper, tuned)": lambda s, rs, rm: apply_trim(s, *tune_trim(rs, rm)),
}


def evaluate_target(target_idx, signals, pop_signals, memberships, sample_size, logger):
    offline_a, ref_scores, ref_memberships = tune_offline_a(
        target_idx, signals, pop_signals, memberships, logger
    )
    scores = run_rmia(target_idx, signals, pop_signals, memberships, 1, offline_a)

    range_membership = memberships[:, target_idx].reshape(-1, sample_size)[:, 0]
    ref_range_scores = ref_scores.reshape(-1, sample_size)
    ref_range_membership = ref_memberships.reshape(-1, sample_size)[:, 0]
    range_scores = scores.reshape(-1, sample_size)

    results = {
        "point-level": compute_attack_results(scores, memberships[:, target_idx])
    }
    for name, fn in AGGREGATORS.items():
        results[name] = compute_attack_results(
            fn(range_scores, ref_range_scores, ref_range_membership), range_membership
        )
    return {
        name: {k: float(r[k]) for k in ("auc", "one_fpr", "one_tenth_fpr")}
        for name, r in results.items()
    } | {"_offline_a": float(offline_a)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cf", default="configs/ramia/purchase_missingvalues.yaml")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--out", default=None, help="Where to save the JSON results.")
    args = parser.parse_args()

    with open(args.cf, "rb") as f:
        base_configs = yaml.load(f, Loader=yaml.Loader)

    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(message)s")
    logger = logging.getLogger("ramia_aggregation")
    log_dir = base_configs["run"]["log_dir"]
    sample_size = base_configs["ramia"]["sample_size"]
    out_path = args.out or f"{log_dir}/aggregation_results.json"

    all_results = {}
    for seed in args.seeds:
        start = time.time()
        configs = copy.deepcopy(base_configs)
        configs["run"]["random_seed"] = seed
        initialize_seeds(seed)

        dataset, population = load_dataset(configs, configs["data"]["data_dir"], logger)
        num_model_pairs = max(
            math.ceil(configs["run"]["num_experiments"] / 2.0),
            configs["audit"]["num_ref_models"] + 1,
        )
        models_list, memberships = load_models(
            log_dir, dataset, num_model_pairs * 2, configs, logger
        )
        if models_list is None:
            raise RuntimeError(f"No trained models in {log_dir}; run run_range_mia.py first.")

        range_dataset = RangeDataset(
            dataset,
            RangeSampler(
                range_fn=configs["ramia"]["range_function"],
                sample_size=sample_size,
                config=configs,
            ),
            configs,
        )
        auditing_dataset, auditing_membership = sample_auditing_dataset(
            configs, range_dataset, logger, memberships
        )
        population = Subset(
            population,
            np.random.choice(
                len(population),
                configs["audit"].get("population_size", len(population)),
                replace=False,
            ),
        )

        # Cache signals per seed so different range samples never share a cache file
        signal_configs = copy.deepcopy(configs)
        signal_configs["run"]["log_dir"] = f"{log_dir}/aggregation_seed_{seed}"
        signals = get_model_signals(models_list, auditing_dataset, signal_configs, logger)
        pop_signals = get_model_signals(
            models_list, population, signal_configs, logger, is_population=True
        )
        all_memberships = np.transpose(
            np.repeat(auditing_membership, sample_size, axis=1)
        )

        for target_idx in range(len(models_list)):
            key = f"seed{seed}_target{target_idx}"
            all_results[key] = evaluate_target(
                target_idx, signals, pop_signals, all_memberships, sample_size, logger
            )
            print(
                f"[{key}] offline_a={all_results[key]['_offline_a']:.1f}  "
                + "  ".join(
                    f"{name}={r['auc']:.4f}"
                    for name, r in all_results[key].items()
                    if not name.startswith("_")
                ),
                flush=True,
            )
        print(f"seed {seed} took {time.time() - start:.0f}s", flush=True)

        with open(out_path, "w") as f:
            json.dump(all_results, f, indent=2)

    methods = [m for m in next(iter(all_results.values())) if not m.startswith("_")]
    print(f"\n{len(all_results)} runs ({len(args.seeds)} seeds x {len(models_list)} targets)")
    print(f"{'method':30s} {'AUC':>17s} {'TPR@1%FPR':>17s} {'TPR@0.1%FPR':>17s}")
    for m in methods:
        cols = []
        for metric in ("auc", "one_fpr", "one_tenth_fpr"):
            v = np.array([r[m][metric] for r in all_results.values()])
            cols.append(f"{v.mean():.4f} ± {v.std(ddof=1):.4f}")
        print(f"{m:30s} " + " ".join(f"{c:>17s}" for c in cols))
    print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    main()
