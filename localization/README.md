# Localization from CSI (Level 1: fixed map, fixed drone, any ground source)

Two scripts:

| Script | What it does |
|---|---|
| `make_csi_dataset.py` | Ray traces multi-antenna CSI (delay taps) on the city scenes of `dataset-generation/1st batch` with Sionna RT's `PathSolver`. |
| `channel_charting.py` | PyTorch port of the DICHASUS [dissimilarity-metric channel charting tutorial](https://dichasus.inue.uni-stuttgart.de/tutorials/tutorial/dissimilarity-metric-channelcharting/) on that CSI, with the tutorial's metrics. |

Extra packages on top of `requirements.txt`: `torch`, `scikit-learn`.

## 1. CSI dataset

```
cd "dataset-generation/1st batch" && python generate_city_scenes.py     # scenes, if not there yet
cd ../../localization
python make_csi_dataset.py --names blocks_0000                                        # one drone at (0, 0, 45), 4 x 4 array
python make_csi_dataset.py --names blocks_0000 --rows 2 --cols 4 \
    --drones -40 -40 45  40 -40 45  40 40 45  -40 40 45                              # 4 drones x 8 antennas, like DICHASUS
```

The drone is the Sionna transmitter and every ground position is a receiver (reciprocity), so one trace gives the
CSI of the whole ground grid (2 m spacing, free ground only, 1.5 m above ground, about 3,300 positions on a
128 m scene). Settings: 2.4 GHz, 50 MHz bandwidth (6 m per tap), taps -4..59 with absolute delays (the tap index
keeps the time of flight), max depth 5, specular reflections and diffraction, no diffuse scattering
(`--diffuse` turns it on, much slower). Each drone array lies flat under the drone, half wavelength spacing,
isotropic dual-polarised (VH) elements, so 2 ports per element.

Output `csi_dataset/<scene>.npz`: `csi (N, B, M, T)` complex, `positions (N, 3)`, `drone_pos (B, 3)`,
`los (N, B)`, `path_gain_db (N, B)`, `num_paths (N, B)`, `heights (128, 128)`, `scene_name`, `scene_hash`, `config`.
Time on a 4-core CPU: about 80 s per scene for 1 drone x 16 antennas, about 210 s for 4 drones x 8 antennas.

## 2. Channel charting

```
python channel_charting.py csi_dataset/blocks_0000.npz                     # tutorial settings (8 sessions x 150k pairs)
python channel_charting.py csi_dataset/blocks_0000.npz --tx-dbm 20         # with physical receiver noise
python channel_charting.py csi_dataset/blocks_0000.npz --samples-per-session 20000   # quick run
```

Steps as in the tutorial: common tap window, ADP dissimilarity, 20-NN graph + Dijkstra (geodesic),
Isomap baseline, Siamese network (antenna pair correlation features, dense 1024..64 with batch norm, normalised
stress loss, same learning rate / batch size schedule), then CT / TW / KS on a random fifth and the mean error
after the best affine fit, split into LOS and non-LOS. Differences from the tutorial:

* no timestamp dissimilarity (a static grid of positions has no time); ADP + geodesic only
* positions with path gain below `--min-gain-db` (-120 dB) are dropped: the ray tracer finds a few very weak
  diffracted paths in deep shadow that no receiver could detect
* each sample's CSI is scaled to unit norm before the network (simulated powers span ~60 dB)
* optional noise: `--snr` (same SNR for every sample) or `--tx-dbm` (thermal noise at 50 MHz, 7 dB noise figure)

Results go to `results/<scene>/`: `channel_chart.png`, `metrics.json`, `chart.npz`, `forward_charting_function.pt`.

## First results (blocks_0000, no noise, quick run with 20k pairs per session)

| Setup | Chart | CT | TW | KS | MAE after affine fit |
|---|---|---|---|---|---|
| 1 drone (0, 0, 45), 4 x 4 | Isomap | 0.972 | 0.960 | 0.335 | 20.8 m |
| | Siamese | 0.974 | 0.965 | 0.359 | 23.1 m |
| 4 drones (+/-40, +/-40, 45), 2 x 4 each | Isomap | 0.976 | 0.983 | 0.357 | 18.1 m |
| | Siamese | 0.963 | 0.965 | 0.368 | 27.1 m |

(DICHASUS tutorial on real data: CT and TW about 0.996, KS about 0.085.) Local neighbourhoods are kept
(the ADP 20 nearest neighbours of a point are a median 4.5 to 5.7 m away), but the global shape is folded:
ADP changes much faster per metre close to a drone than far from it, so the geodesic distances are not
proportional to the real ones. This is what the tutorial's time fusion corrects on real data; here the next
things to try are a delay (time of flight) aware dissimilarity, random-walk trajectories with time stamps, or a few
labelled anchor points (semi-supervised).

## 3. kNN fingerprinting baseline (Level 1)

```
python knn_baseline.py csi_dataset/blocks_0000.npz
python knn_baseline.py csi_dataset/blocks_0000.npz --snr 20 --k 1 3 5 10
```

Train / test split by area (stored as `split` in the npz, `make_csi_dataset.spatial_split`): 32 m blocks, 3 held-out
test blocks (ids 0, 2, 11, seed 2026), training spots within 4 m of the test area are "gap" (used for neither).
blocks_0000: 2557 train / 113 gap / 625 test. Results in `results/knn_blocks_0000/` (results.json, results.csv, cdf.png).

| Feature | Timing | Median error | Mean error |
|---|---|---|---|
| angle-delay power (ADP) | absolute delays | 12 m | 25 m |
| angle-delay power (ADP) | relative (first arrival aligned) | 16 m | 18.6 m |
| magnitude only | either | ~65-70 m | worse than guessing the centre (60 m) |

20 dB SNR changes almost nothing. Floor (nearest training spot) is 11 m mean; a random split would give an
inflated 7.8 m mean.

## Data

Current dataset (regenerated 14 Dec 2026): dual-polarised VH 4 x 4 drone array (32 ports) at (0, 0, 45),
1e7 rays, path buffer 4e6 with batches of 250 receivers (Sionna silently drops paths when the buffer overflows),
absolute arrival times kept, area split. `blocks_0000.npz`: csi (3295, 1, 32, 64), 89% LOS, about 5 min on a 2 GB GPU.

The `.npz` files are not in git (51 MB per scene). To rebuild: download the scene `blocks_0000` from the HF dataset
`TYessine/airwise-rf-coverage-maps` (`scenes/blocks_0000/`) into `dataset-generation/1st batch/scenes_city/`, then
`python make_csi_dataset.py --names blocks_0000`.
