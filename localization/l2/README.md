# Level 2 localization: same map, the drone anywhere

Find a ground user (x, y) from the CSI one drone receives, when the drone can be at any (known) position over a
known map. Level 1 (`../csi_cnn/`) had one fixed drone position.

| Script | What it does | Python |
|---|---|---|
| `train.py`, `core.py` | the training (configs in `train.py`; data, model and scores in `core.py`) | CUDA PyTorch |
| `train_map.py`, `ground_map.py` | the improved training: places the signal on the ground map before the CNN | CUDA PyTorch |
| `straight_path.py` | reference without learning: assumes the signal came straight from the user | repo `.venv` |
| `make_dataset.py` | ray traces the CSI for many drone positions on one map, one file per position, resumable | repo `.venv` (sionna-rt) |

```
python make_dataset.py canyon_0000            # 20 drone positions
python train_map.py canyon_0000               # improved network
python train.py canyon_0000                   # grid head
python train.py canyon_0000 --config l1_style
```

Every step continues where it stopped when the same command is repeated. Do not use the GPU for anything else while
ray tracing on a small card: the memory spills over and it becomes several times slower.

## Data

Ray tracing settings are those of Level 1 (`../make_csi_dataset.py`). The drone positions are spread over the map, at
30, 45 or 60 m. Two things are held out: whole drone positions (4 for the test, 3 for picking the epoch) and the same
32 m areas as in Level 1. Scores are given for new drone positions on known areas and on new areas.

The dataset is not in git. The city scenes come from the project's Hugging Face dataset (see `../README.md`).

## Model

The CSI goes through the Level 1 CNN (angle-delay power image), together with the received power and the drone
position. The network then scores candidate positions on the free ground, one per 4 m square, and returns their average
weighted by the scores. Candidates are described by where they lie *as seen from the drone*, so that what is learnt at
one drone position can be used at another.

`--config l1_style` is the Level 1 network with the drone position added, which directly outputs the offset from the
drone, without candidates.

### Improved network (`train_map.py`)

The delay and the direction of a direct path are known for every spot once the drone position is known, so they do not
have to be learnt. For every 3 m square of the ground, `ground_map.py` collects the power that arrives with the delay
and direction expected from that square. This gives an image of the ground: with line of sight the user is the bright
square, and when the direct path is blocked the reflections appear as bright squares elsewhere. A small U-Net reads the
image together with the building heights and the drone position, and scores the squares of free ground. It needs
absolute timing (drone and user clocks synchronised).
