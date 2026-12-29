"""
Level 2 training: CNN on the CSI plus the drone position, tested on drone positions it never saw.

    python train.py canyon_0000                      # grid head: scores candidate spots on the ground
    python train.py canyon_0000 --config l1_style    # the Level 1 network plus the drone position

Finished seeds are reused, so an interrupted run continues when the command is repeated.
"""

from core import cli

CONFIGS = {
    "grid": dict(),
    "l1_style": dict(model=dict(head="reg", dropout=0.5)),
    "grid_rel": dict(data=dict(timing="rel")),
}

if __name__ == "__main__":
    cli(__doc__, CONFIGS)
