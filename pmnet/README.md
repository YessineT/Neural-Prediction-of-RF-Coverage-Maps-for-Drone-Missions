# PMNet for RF coverage maps of drone missions

Final training code of the PMNet architecture (Sami). PMNet predicts the path gain map (128 x 128 cells of 1 m) on the
plane where the drone flies, from the height map of the city, the ground station position and the drone altitude.
It is trained and measured exactly like the RMTransformer and UNet of the architecture comparison (same data, inputs,
augmentation, losses, optimiser, schedule and metrics), so the numbers can be put in the same tables.

## Files

| File | Content |
|---|---|
| `configs.py` | **every setting**, as dicts: `BASE_CFG`, `MODEL_SIZES` (2 M / 3.5 M / 7.7 M), `EXPERIMENTS`, `GROUPS` |
| `train.py` | command line: train, evaluate, list experiments, results table |
| `model.py` | PMNet with a channel-width multiplier (adapted from the official PMNet, MIT license) |
| `channels.py` | input channels: 7 base channels, line of sight, continuous LoS, height edges, diffraction, reflection |
| `data.py` | dataset loading (Hugging Face or local `.npz`), batches, augmentation |
| `engine.py` | losses, no-signal treatments, training loop, evaluation metrics |
| `visualize.py` | figures: input channels, predictions and error maps of several runs |
| `results/study_summary.csv` | results of the loss and input-channel study (20 epochs, 1.6 M parameters) |

## Setup

```
python -m venv .venv
.venv\Scripts\activate          (Linux: source .venv/bin/activate)
pip install -r requirements.txt   (install the CUDA build of torch for your cluster first)
hf auth login                   (the dataset TYessine/airwise-rf-coverage-maps is private)
```

Or download `train.npz`, `val.npz`, `test.npz`, `ood.npz` once and pass `--data-dir <folder>`.

## Running

```
python train.py --list                                  # experiments, groups and model sizes
python train.py --exp pmnet_small --quick-test          # 2 epochs on 64 maps: checks the setup in a few minutes
python train.py --group final --seeds 0 1 2             # the final runs: 3 sizes x 3 seeds, 60 epochs each
python train.py --exp pmnet_large --seeds 0 --set batch_size=32 lr=2e-4   # any setting can be overridden
python train.py --summary runs                          # results/summary.csv, mean and std over the seeds
python visualize.py --runs runs/pmnet_small_s0 runs/pmnet_medium_s0 runs/pmnet_large_s0 --split test
```

Each run writes `runs/<experiment>_s<seed>/`: `config.json` (all settings), `history.json` (one line per epoch),
`last.pt` (to resume), `best.pt` (best validation RMSE) and `results.json` (validation, test and out-of-distribution
metrics, also per altitude and per city family). A finished run is skipped and an interrupted run resumes, so the same
command can simply be started again on the cluster.

To add a run, add one line to `EXPERIMENTS` in `configs.py`, for example
`"pmnet_xlarge": dict(size="xlarge")` after uncommenting the 10 M size in `MODEL_SIZES`.

## Final setup

* **Inputs (8 channels):** height, relative height, valid mask, station marker, free-space path gain, station height,
  drone altitude, and **line of sight**. The line-of-sight channel is the most useful single change of the study: the
  test RMSE drops from 7.45 dB to 5.97 dB (about 20 % lower) with the same network and loss.
* **Model sizes:** width 0.24 / 0.33 / 0.48 of the original PMNet, that is 1.9 M / 3.6 M / 7.7 M parameters (the
  2 M / 3 M / 8 M classes of the architecture comparison).
* **Training:** 60 epochs, batch 16, AdamW without weight decay, learning rate 1e-4 with 500 warm-up steps then cosine
  decay to 1e-5, gradient clipping at 1, mixed precision, random 90 degree rotations and mirroring, MSE loss on the
  valid cells, best checkpoint chosen on the validation RMSE.

## Study (20 epochs, width 0.22, 1.6 M parameters)

Test RMSE in dB, mean over the seeds that were run (`results/study_summary.csv` has validation, test and OOD, RMSE and
MAE, with the standard deviation over the seeds).

| Experiment | Inputs | Loss | Seeds | Test RMSE | OOD RMSE |
|---|---|---|---|---|---|
| `pm_mse_nolos` | 7 base | MSE | 3 | 7.45 | 8.44 |
| `pm_l1_nolos` | 7 base | L1 | 1 | 7.30 | 8.12 |
| `pm_huber_nolos` | 7 base | Huber | 1 | 7.16 | 7.90 |
| `pm_combo_nolos` | 7 base | combo | 3 | 7.12 | 7.96 |
| `pm_mse_los` | + LoS | MSE | 1 | 5.97 | 6.66 |
| `pm_combo_los` | + LoS | combo | 3 | 6.02 | 6.81 |
| `pm_combo_los_asym` | + LoS | combo, asymmetric floor | 3 | 6.38 | 6.64 |
| `pm_mse_los_hedge` | + LoS + height edges | MSE | 1 | 5.94 | 6.56 |
| `pm_mse_los_lcont` | + LoS + continuous LoS | MSE | 1 | 5.88 | 6.60 |
| `pm_mse_los_hedge_lcont` | + LoS + both | MSE | 1 | 5.92 | 6.59 |

The reflection and diffraction channels are implemented (`pm_mse_los_refl`, `pm_mse_los_diff`, ...) but were not
trained yet; they make every batch slower because they are computed on the fly.

## Origin

`model.py` is adapted from PMNet (Ju-Hyung Lee et al., https://github.com/abman23/PMNet, MIT license, see `LICENSE`).
The data handling, inputs, losses, training loop and metrics follow Yessine's
`rmtransformer_loss_and_size_study.ipynb` (branch `yessine`) line by line; the earlier PMNet versions of this branch
(`pmnet/`, `pmnet_v2/`, `Pmnet_v3/`) are replaced by this folder and remain in the git history.
