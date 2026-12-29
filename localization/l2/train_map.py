"""
Improved Level 2 training: the signal is first placed on the ground map, then read by a CNN (see ground_map.py).

    python train_map.py canyon_0000

Same data, same held-out drones and areas, same scores as train.py. Finished seeds are reused.
"""

from core import cli
from ground_map import MapTrainer

CONFIGS = {
    "map": dict(model=dict(dropout=0.1), train=dict(epochs=20, batch=64)),
}

if __name__ == "__main__":
    cli(__doc__, CONFIGS, trainer=MapTrainer)
