#!/bin/sh
# More seeds at k = 12 OUT references (B1 and random + phi only), so the k = 12 gap can be tested
# across seeds. Seeds 0-2 are already in demo_cifar10*_r26/heuristic/e8_*; this adds seeds 3-9.
# Finished seeds are skipped.
set -e
cd "$(dirname "$0")"
PY=../../.venv/Scripts/python.exe
SEEDS="3 4 5 6 7 8 9"
for aug in "" "_aug"; do
  $PY e8_refs.py --fast --levels 12 --full_levels 0 --save_hist --seeds $SEEDS --log_dir demo_cifar10${aug}_r26 \
      --rot 15 --bri 0.2 --con 0.2 --hparams ../../demo_cifar10${aug}/heuristic/tune_large_best.json \
      --out ../../demo_cifar10${aug}_r26/heuristic/e9_seeds_large
  $PY e8_refs.py --fast --levels 12 --full_levels 0 --save_hist --seeds $SEEDS --log_dir demo_cifar10${aug}_r26 \
      --rot 5 --bri 0.1 --con 0.1 --hparams ../../demo_cifar10${aug}/heuristic/tune_small_best.json \
      --out ../../demo_cifar10${aug}_r26/heuristic/e9_seeds_small
done
echo E9_SEEDS_DONE
