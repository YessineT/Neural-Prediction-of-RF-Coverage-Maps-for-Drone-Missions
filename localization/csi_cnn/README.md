# CNN on the angle-delay power profile (Level 1 localization)

Supervised regression of the ground source position (x, y) from the CSI one drone receives, on the same data and
the same area split as `../knn_baseline.py`.

**Input.** The angle-delay power (ADP): the CSI `(32 ports, taps)` is reshaped to `(2 polarisations, 4, 4, taps)`,
FFT over the two array axes gives 4 x 4 beams per tap, the power is taken and expressed in dB relative to the
sample's strongest bin, clipped 40 dB below it and scaled to [0, 1]. The received power level itself is removed
(like the kNN ADP feature), only the shape of the profile is used. Two timings, as for kNN:

* `abs` (absolute delays, taps 9..34 chosen on the training spots): the tap index carries the time of flight, so
  this assumes the source and the drone share a clock.
* `rel` (first arrival moved to tap 3, 20 taps kept): no clock sync needed.

**Network** (`model.py`). Three 3D conv blocks (32, 64, 128 channels, kernel 3 x 3 beams x 5 taps, batch norm, GELU)
with circular padding on the beam axes (DFT beams wrap) and max pooling on the delay axis, then flatten (keeps
which beam and which delay) -> 256 -> 2. About 2.0 M parameters for `abs` (1.5 M for `rel`), most of them in the first dense layer.

**Training** (`train.py`). Loss = mean Euclidean distance. AdamW (lr 1e-3, weight decay 1e-2), one-cycle schedule,
batch 64, 120 epochs. Half of each batch gets white noise at an SNR drawn in [10, 40] dB, added to the complex CSI
before the FFT. Two 32 m training blocks (ids 10, 13) are held out with a 4 m gap as a validation area, used only
to pick the epoch; the test blocks (0, 2, 11) are touched once, at the end. Three seeds per config; the reported
model is the mean of the three seeds' predictions.

## Usage

From this folder, with a CUDA PyTorch environment (the repo .venv has the CPU build only). The CSI datasets come
from `../make_csi_dataset.py` (see `../README.md`).

```
python train.py configs/adp_abs.yaml                 # one map (data.file in the config), 3 seeds
python train.py configs/adp_rel.yaml
python analyse.py                                    # CNN vs kNN on that map: table and figures in results/
python visualise.py                                  # more comparison figures in results/compare/

# Level 1 repeated on other maps: one dataset, one kNN and one CNN per map (~30 min per map on an MX450)
bash run_maps.sh blocks_0001 grid_0000 downtown_0000 downtown_0001 canyon_0000 courtyard_0001 hilly_0000
python maps_summary.py blocks_0000 blocks_0001 grid_0000 downtown_0000 downtown_0001 canyon_0000 courtyard_0001 hilly_0000
```

| Script | What it does |
|---|---|
| `data.py` | loads a CSI dataset, tap window, validation area, ADP images (torch) |
| `model.py` | the 3D CNN |
| `train.py` | trains the seeds of a config; writes `runs/<name>/` (checkpoints, history, test predictions, metrics) |
| `analyse.py` | CNN vs kNN (recomputed with `../knn_baseline.py`) on the same test spots, LOS / blocked |
| `visualise.py` | error maps, true -> predicted lines, box plots, improvement map, error vs distance, CDFs |
| `run_maps.sh` | dataset + kNN + CNN for each named map |
| `maps_summary.py` | per-map table, mean ± std across maps, figures in `results/maps/` |
| `run_1m.sh` | denser training grid test: a 1 m dataset of a map, trained with `adp_rel_power_reg.yaml` and scored on the 2 m dataset's test spots |

`runs/` and `results/` are outputs and are not in git.

Config variants (relative timing): `adp_rel_power.yaml` adds the received power (dB, standardised on the training
spots) as an input to the head; `adp_rel_reg.yaml` adds a 16-channel 1x1x1 bottleneck before the head, dropout 0.5,
weight decay 5e-2 and noise on 80 % of each batch; `adp_rel_power_reg.yaml` has both. Compare a variant with the
original runs with `python maps_summary.py <maps> --variant adp_rel_power_reg --out maps_improved`.

Two `train.py` options:

* `--eval-file <npz>` scores the model on another dataset's test spots (same scene, checked), using the training
  set's tap window. `run_1m.sh` uses it so that a model trained on the 1 m grid is scored on exactly the same test
  spots as the 2 m models (both grids use the same test blocks).
* `--resume` keeps the seeds that already finished (`pred.npz`, `model.pt` and `history.csv` present) and trains
  only the missing ones, so an interrupted run can be restarted with the same command.

```
bash run_1m.sh grid_0000      # 1 m dataset in ../csi_dataset/1m/, then 3 seeds; log in runs/run_1m_log.txt
```

The 1 m grid has 4 times more spots, so ray tracing takes much longer than at 2 m (hours rather than minutes per
map on a laptop CPU).
