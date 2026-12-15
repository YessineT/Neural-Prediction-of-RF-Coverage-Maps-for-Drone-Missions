# predict_radio_map: radio map from buildings, transmitter and altitude

One function for the planning team: give it the building height map, the transmitter position and the drone altitude,
and it returns the radio map (path gain in dB). It builds all 10 model inputs itself (including line of sight and the
reflection and diffraction maps), then runs our frozen best model.

```python
import sys; sys.path.insert(0, "radio_map")
from radio_map import load_model, predict_radio_map

model = load_model()                                     # GPU if there is one, otherwise CPU
gain_db = predict_radio_map(heights, (x, y, z), 15.0, model=model)          # (128, 128), dB
maps = predict_radio_map(heights, tx_list, 15.0, model=model)               # tx_list (N, 3) -> (N, 128, 128)
```

Full example (also draws a figure): `python radio_map/example.py`, or `python radio_map/example.py --npz test.npz --map 0`
to compare with ray tracing on a dataset tile.

## Only the reflection and diffraction maps

If you build the other inputs and run the model yourself, this gives just the two maps:

```python
from radio_map import reflection_diffraction_maps

refl, diff = reflection_diffraction_maps(heights, (x, y, z), 15.0)          # (128, 128) each, float32 in [0, 1]
refl, diff = reflection_diffraction_maps(heights, tx_list, 15.0)            # tx_list (N, 3) -> (N, 128, 128) each
```

They are already normalised as the model expects: channel 9 (reflection = number of walls giving a one-bounce path,
0..3, divided by 3) and channel 10 (diffraction = 1 − bend / 90° of the straightest path around a building corner,
stored as 0..255 and divided by 255). `normalized=False` returns the raw uint8 values. Same frame and units as below.
The full channel order and normalisation of all 10 inputs is in `make_inputs` in `radio_map.py`. They need no GPU.

## Inputs and output

| | |
|---|---|
| `heights` | 128 x 128 array, surface height in m (ground or roof), 1 m cells. Cell `[i, j]` is centred at x = j − 63.5 m, y = i − 63.5 m (origin at the tile centre; rows are y, columns are x). Flat ground = 0. This is exactly the `heights` of the AIRWISE dataset. |
| `tx_position` | (x, y, z) in m in that frame, or an (N, 3) array for N transmitters (one map each, computed in batches). z is in the same vertical frame as the heights. Training stations stand 1 to 10 m above the ground, inside the tile. |
| `altitude` | drone altitude in m (one number, or one per transmitter). Trained at 15, 30, 45 and 60 m. |
| `mask_buildings=True` | cells where the drone can't be (surface less than 0.5 m below it) become NaN. Without it they hold meaningless values: the model was never scored there. |
| output | path gain in dB at the drone altitude, from −150 dB (no signal) to −50 dB. Received power (dBm) = transmit power (dBm) + antenna gains (dBi) + path gain (dB). 2.4 GHz. |

## Model

RMTransformer, 8.24 M parameters, trained 60 epochs on the Kara cluster
(`training/runs/architecture_comparison_60ep/rmt_large_s0/best.pt`). Test MAE 2.62 dB, OOD MAE 2.83 dB.

The 10 inputs are, in this order: height, height below the drone, valid mask, transmitter spot, free space gain,
transmitter height, drone altitude, line of sight, reflection count (one wall bounce, 0..3), diffraction value
(bending around a building corner). The code that builds them is copied from `training/kara/airwise_pipeline.py`
(sections 3 and 4, M. Ben Mefteh's reflection / diffraction method), the code the model was trained with, with the
same normalisation; `load_model` checks the checkpoint's settings against it.

## Check against ray tracing

`python radio_map/verify.py --data-dir <folder with test.npz, ood.npz> --max-maps 400` runs the function on dataset
tiles and compares with the stored ray traced maps (same MAE as in training: cells below the drone, target clamped at
−150 dB). Result on every map of both splits, on a CPU (15 Dec 2026):

| | this function | training run (results.json) |
|---|---|---|
| test, 1,620 maps | 2.618 dB | 2.619 dB |
| OOD, 3,240 maps | 2.834 dB | 2.827 dB |

Per town family (test: blocks 2.33, downtown 3.46, grid 2.07; OOD: canyon 3.54, courtyard 2.41, hilly 2.59 dB) and per
altitude it also matches the training run, so the inputs are built exactly as in training. The small OOD difference
comes from running in float32 on a CPU instead of bf16 on a GPU.

## Speed

About 0.13 s per map on a 4-core CPU when the transmitters of a tile are passed in one call (walls and corners are
extracted once per call), about 0.8 s for a single map. Most of the time goes to the reflection and diffraction maps;
the model itself takes a few ms per map on a GPU.

## Limits

- Only 128 m x 128 m tiles with 1 m cells, like the training data. A larger area (a campus, a district) is not
  supported as is: cutting it into tiles only works for cells whose transmitter is inside the same tile, because the
  model never saw a transmitter outside its tile.
- 2.4 GHz, isotropic antennas, the materials of the AIRWISE scenes.
- Errors are largest right at shadow edges (about 6 dB RMSE there vs 2.4 dB elsewhere).

Requirements: `torch`, `numpy`, `scipy`, `scikit-image` (and `matplotlib` for the example).
