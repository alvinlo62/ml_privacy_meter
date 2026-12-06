# Heuristic search inside RaMIA ranges (CIFAR-10)

Tests whether black-box heuristic search for high-scoring points inside a range
separates IN and OUT ranges better than the paper's random sampling + trimmed
mean, at an equal number of target-model queries.

## Setup

- Models: 8 × WRN-28-2 in `demo_cifar10/models`, 100 epochs, no data augmentation,
  4 complementary pairs (models 0–3 from `run_range_mia.py --cf configs/ramia/cifar10.yaml`,
  models 4–7 from `train_extra_models.py`). Target 0, pseudo-target 1 (its paired model,
  used for all tuning), reference models 2–7.
- Range (`common.py`): parameters rotation, horizontal flip, brightness, contrast.
  A range is `{T_theta(x_src) : theta in box}` with the box centered at a random offset
  theta0, so the center `T_theta0(x_src)` is not the source image but the source
  image (`theta = identity`) is always inside. IN iff `x_src` is a target member.
  Range points are generated from `x_src` directly so the ground truth is exact
  (rotation is not exactly invertible because the corners are lost).
- Score: offline RMIA (`attacks.run_rmia` formula), reference signal = mean over
  reference models that did not train on `x_src`, population = CIFAR-10 test set.
  `offline_a` is tuned on the pseudo-target.
- Every strategy spends exactly B target queries per range (asserted).

## Scripts

| script | purpose |
|---|---|
| `e0_landscape.py` | E0: RMIA score vs distance from the source image, one parameter at a time |
| `tune_hparams.py` | search hyperparameter grid on the pseudo-target (also E4 ablation) |
| `run_search.py` | E1–E3: strategies × budgets × seeds on the target model |
| `summarize.py` | tables (`summary.md`) and figures from a `run_search.py` output folder |
| `train_extra_models.py` | adds model pairs to an existing `log_dir` |

## Reproduce

```bash
python experiments/heuristic/train_extra_models.py --cf configs/ramia/cifar10.yaml --num_pairs 2
cd experiments/heuristic
python e0_landscape.py --log_dir demo_cifar10 --refs 2 3 4 5 6 7
python tune_hparams.py --rot 15 --bri 0.2 --con 0.2 --budget 20 --out ../../demo_cifar10/heuristic/tune_large.json
python run_search.py --hparams ../../demo_cifar10/heuristic/tune_large_best.json \
    --rot 15 --bri 0.2 --con 0.2 --methods random hill_climb sim_anneal genetic \
    --out ../../demo_cifar10/heuristic/main_large
python summarize.py ../../demo_cifar10/heuristic/main_large
```
