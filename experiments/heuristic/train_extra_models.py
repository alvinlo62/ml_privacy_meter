"""Append extra model pairs to an existing log_dir (models 0..m-1 are kept as-is).

Each new pair is trained on complementary random halves, as in
models.utils.split_dataset_for_training, with the same training config.

Usage:
    python experiments/heuristic/train_extra_models.py --cf configs/ramia/cifar10.yaml --num_pairs 2

Data-augmentation control (new log_dir, same member splits as the no-augmentation models):
    python experiments/heuristic/train_extra_models.py --log_dir demo_cifar10_aug --augment \
        --splits_from demo_cifar10/models/memberships.npy
"""

import argparse
import copy
import json
import logging
import os
import pickle
import shutil
import sys
import time

import numpy as np
import torch
import yaml
from torchvision import transforms

from common import ROOT

sys.path.insert(0, ROOT)
os.chdir(ROOT)

from dataset.utils import get_dataloader  # noqa: E402
from models.utils import get_model  # noqa: E402
from trainers.default_trainer import inference, train  # noqa: E402
from util import initialize_seeds, load_dataset  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cf", default="configs/ramia/cifar10.yaml")
    parser.add_argument("--num_pairs", type=int, default=2)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--log_dir", default=None, help="Default: run.log_dir of the config.")
    parser.add_argument("--augment", action="store_true",
                        help="Train with random crop (pad 4, reflect) + horizontal flip.")
    parser.add_argument("--splits_from", default=None,
                        help="memberships.npy whose rows are reused as training splits (ignores --num_pairs).")
    args = parser.parse_args()

    with open(args.cf, "rb") as f:
        configs = yaml.load(f, Loader=yaml.Loader)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    logger = logging.getLogger("train_extra")
    initialize_seeds(args.seed)

    model_dir = os.path.join(args.log_dir or configs["run"]["log_dir"], "models")
    os.makedirs(model_dir, exist_ok=True)
    meta_path = os.path.join(model_dir, "models_metadata.json")
    mem_path = os.path.join(model_dir, "memberships.npy")
    if os.path.exists(meta_path):
        for p in (meta_path, mem_path):
            backup = p + ".bak"
            if not os.path.exists(backup):
                shutil.copy(p, backup)
        with open(meta_path) as f:
            meta = json.load(f)
        memberships = np.load(mem_path)
    else:
        meta = {}
        memberships = None

    dataset, _ = load_dataset(configs, configs["data"]["data_dir"], logger)
    train_dataset = dataset
    if args.augment:
        train_dataset = copy.deepcopy(dataset)
        train_dataset.transform = transforms.Compose([
            transforms.RandomCrop(32, padding=4, padding_mode="reflect"),
            transforms.RandomHorizontalFlip(),
            dataset.transform,
        ])
    tc = configs["train"]
    n = len(dataset)
    if args.splits_from:
        splits = np.load(args.splits_from).astype(bool)[len(meta):]
    else:
        splits = []
        for _ in range(args.num_pairs):
            keep = np.zeros(n, dtype=bool)
            keep[np.random.permutation(n)[: n // 2]] = True
            splits += [keep, ~keep]
    # Resume: skip splits that are already trained (same command after an interruption, same seed)
    if memberships is not None and not args.splits_from:
        done = {m.astype(bool).tobytes() for m in memberships}
        kept = [s for s in splits if s.tobytes() not in done]
        if len(kept) < len(splits):
            logger.info(f"resume: {len(splits) - len(kept)} splits already trained, skipped")
        splits = kept
    for in_mask in splits:
        idx = len(meta)
        start = time.time()
        train_idx, test_idx = np.where(in_mask)[0], np.where(~in_mask)[0]
        train_loader = get_dataloader(
            torch.utils.data.Subset(train_dataset, train_idx), batch_size=tc["batch_size"], shuffle=True
        )
        test_loader = get_dataloader(
            torch.utils.data.Subset(dataset, test_idx), batch_size=tc["batch_size"]
        )
        model = train(
            get_model(tc["model_name"], configs["data"]["dataset"], configs),
            train_loader, tc, test_loader,
        )
        test_loss, test_acc = inference(model, test_loader, tc["device"])
        # Accuracy on the un-augmented training images
        train_loss, train_acc = inference(model, get_dataloader(
            torch.utils.data.Subset(dataset, train_idx), batch_size=tc["batch_size"]), tc["device"])
        logger.info(f"model {idx}: train acc {train_acc:.4f}, test acc {test_acc:.4f}, "
                    f"took {time.time() - start:.0f}s")

        path = f"{model_dir}/model_{idx}.pkl"
        with open(path, "wb") as f:
            pickle.dump(model.state_dict(), f)
        meta[str(idx)] = {
            "num_train": len(train_idx), "optimizer": tc["optimizer"],
            "batch_size": tc["batch_size"], "epochs": tc["epochs"],
            "model_name": tc["model_name"], "learning_rate": tc["learning_rate"],
            "weight_decay": tc["weight_decay"], "model_path": path,
            "train_acc": train_acc, "test_acc": test_acc,
            "train_loss": train_loss, "test_loss": test_loss,
            "dataset": configs["data"]["dataset"], "augment": args.augment,
        }
        memberships = in_mask[None] if memberships is None else np.vstack([memberships, in_mask[None]])
        # Save after every model so an interrupted run keeps finished models
        np.save(mem_path, memberships)
        with open(meta_path, "w") as f:
            json.dump(meta, f, indent=4)


if __name__ == "__main__":
    main()
