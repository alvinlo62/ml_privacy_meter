#!/bin/sh
# Append 6 more model pairs (models 14-25) to copies of the 14-model sets, for up to 12 OUT references
# per image. The augmented set reuses the same new splits. Seed 2028 (2026 and 2027 are already used).
# Before running: copy models_metadata.json and memberships.npy from demo_cifar10{,_aug}_r14/models/
# into demo_cifar10{,_aug}_r26/models/. Rerunning after an interruption skips splits already trained.
set -e
cd "$(dirname "$0")"
PY=../../.venv/Scripts/python.exe
$PY train_extra_models.py --log_dir demo_cifar10_r26 --num_pairs 6 --seed 2028
$PY train_extra_models.py --log_dir demo_cifar10_aug_r26 --augment --splits_from demo_cifar10_r26/models/memberships.npy
echo TRAINING_DONE
