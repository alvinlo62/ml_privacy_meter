#!/bin/sh
# Step D over the four conditions (3 seeds each); finished seeds are skipped.
set -e
cd "$(dirname "$0")"
PY=../../.venv/Scripts/python.exe
for aug in "" "_aug"; do
  $PY e8_refs.py --log_dir demo_cifar10${aug}_r14 --rot 15 --bri 0.2 --con 0.2 \
      --hparams ../../demo_cifar10${aug}/heuristic/tune_large_best.json --out ../../demo_cifar10${aug}_r14/heuristic/e8_large
  $PY e8_refs.py --log_dir demo_cifar10${aug}_r14 --rot 5 --bri 0.1 --con 0.1 \
      --hparams ../../demo_cifar10${aug}/heuristic/tune_small_best.json --out ../../demo_cifar10${aug}_r14/heuristic/e8_small
done
echo E8_DONE
