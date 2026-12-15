#!/bin/sh
# Append 3 model pairs (models 8-13) to copies of the 8-model sets; the augmented set reuses the same new splits.
set -e
cd "$(dirname "$0")"
PY=../../.venv/Scripts/python.exe
$PY train_extra_models.py --log_dir demo_cifar10_r14 --num_pairs 3 --seed 2027
$PY train_extra_models.py --log_dir demo_cifar10_aug_r14 --augment --splits_from demo_cifar10_r14/models/memberships.npy
echo TRAINING_DONE
