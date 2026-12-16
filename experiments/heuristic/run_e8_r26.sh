#!/bin/sh
# 9 and 12 OUT references per image (models 0-25 in demo_cifar10*_r26); k = 3, 4, 6 are in demo_cifar10*_r14.
# Finished seeds are skipped.
set -e
cd "$(dirname "$0")"
PY=../../.venv/Scripts/python.exe
for aug in "" "_aug"; do
  $PY e8_refs.py --fast --levels 9 12 --full_levels 9 12 --log_dir demo_cifar10${aug}_r26 --rot 15 --bri 0.2 --con 0.2 \
      --hparams ../../demo_cifar10${aug}/heuristic/tune_large_best.json --out ../../demo_cifar10${aug}_r26/heuristic/e8_large
  $PY e8_refs.py --fast --levels 9 12 --full_levels 9 12 --log_dir demo_cifar10${aug}_r26 --rot 5 --bri 0.1 --con 0.1 \
      --hparams ../../demo_cifar10${aug}/heuristic/tune_small_best.json --out ../../demo_cifar10${aug}_r26/heuristic/e8_small
done
echo E8_R26_DONE
