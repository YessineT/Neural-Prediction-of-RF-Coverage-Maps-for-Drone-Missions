# Kara package: larger coverage-map models

Trains U-Net, PMNet and RMTransformer coverage-map models with exactly the protocol of
`training/architecture_comparison.ipynb`. The runs to train are listed in a dictionary.

**What to run is set in one file, `kara_config.py`, list `RUNS`.** It holds the 7 runs below, all with seed 0. To leave a run out, put a `#` in front of its line.

| runs | why |
|---|---|
| xlarge (≈ 10 M), 3 architectures, 30 epochs (3 runs) | does the gain from medium to large (≈ 8 M, done locally) continue above 8 M? |
| xxlarge (≈ 15 M), 3 architectures, 30 epochs (3 runs) | same, at 15 M |
| RMTransformer large (≈ 8 M), **60 epochs** (1 run) | the best model so far: how much do 60 epochs add to its 30-epoch result? |

**Where the results go:**
- **30-epoch runs:** `training/runs/architecture_comparison/`, next to the local runs (small and medium with seeds 0, 1, 2; large with seed 0).
- **60-epoch run:** `training/runs/architecture_comparison_60ep/`, so it's never compared with the 30-epoch runs as if it had the same training.

**About the 60-epoch run:** it's trained from scratch, with its learning-rate schedule spread over the 60 epochs. The local 60-epoch runs in that folder were instead continued from their 30-epoch checkpoint.

## Models

The sizes grow by widening the channels only (same depth).

| | large | xlarge | xxlarge |
|---|---|---|---|
| U-Net | base 64 channels: 7.71 M | base 73: 10.02 M | base 89: 14.90 M |
| PMNet (`PMNetSlim`) | width 0.48: 7.70 M | width 0.55: 10.04 M | width 0.67: 15.09 M |
| RMTransformer | channels 48–384: 8.24 M | 52–416: 9.66 M | 64–512: 14.62 M |

## Protocol (the same for every run)

The settings are in the `CFG` dictionary; the learning rate is set per architecture in `ARCH_SETTINGS`.

- **Data:** the public AIRWISE dataset on Hugging Face (`TYessine/airwise-rf-coverage-maps`): 19,440 maps, 2.4 GHz, drone at 15/30/45/60 m.
- **Inputs:** 10 channels. These are the 7 base inputs, plus line of sight, plus the reflection and diffraction maps (method of M. Ben Mefteh).
- **Loss:** 0.4 L1 + 0.1 MSE + 0.2 (1 − SSIM) + 0.3 gradient.
- **Training:** 30 epochs (except the 60-epoch run), batch 16, bf16, rotations and mirrors.
- **Learning rate:** warm-up, then cosine decay. U-Net 1e-3; PMNet and RMTransformer 1e-4.
- **Checkpoint:** the epoch with the lowest validation MAE.
- **Scoring:** test and OOD MAE, RMSE, edge RMSE, no-signal cells and coverage error.

`airwise_pipeline.py` is the notebook's code (sections 1–9), copied without any change.

## How to run

```bash
cd training/kara
pip install -r requirements_kara.txt        # PyTorch: the CUDA build of the cluster
python run_kara.py --list                   # the runs and their state
python run_kara.py --download-only          # dataset (≈ 1 GB), e.g. on the login node
python run_kara.py --prepare                # once: computes the reflection / diffraction maps if missing (≈ 15–30 min)
python run_kara.py --quick-test             # optional: 2 epochs on 64 maps per run, in a separate folder (≈ 1 min per run)
python run_kara.py                          # trains every run of RUNS, one after the other
```

**One job per run:** use `python run_kara.py --index N`, where N is the run's number from `--list`. For SLURM there's an example array script, `job_example_slurm.sh`; its partition, GPU and environment lines must be adapted to Kara.

**Interrupted jobs:** a finished run is skipped, and an interrupted run resumes from its last finished epoch. So a job that hits the time limit can just be submitted again.

**Reflection and diffraction maps:** they're computed by `--prepare` and saved in `../../dataset/geometry_mahdi/` (≈ 640 MB). Copying the 4 `geometry_*.npz` files there beforehand skips that step.