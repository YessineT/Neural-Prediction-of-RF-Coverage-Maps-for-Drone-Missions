"""
Usage example of predict_radio_map: one tile, 24 candidate transmitters, drone at 15 m.

    python radio_map/example.py                       # a made-up tile with two buildings
    python radio_map/example.py --npz test.npz --map 0  # a tile of the AIRWISE dataset, compared with ray tracing
"""

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from radio_map import load_model, predict_radio_map  # noqa: E402


def toy_tile():
    """128 x 128 m, flat ground at 0 m, two buildings (20 m and 35 m high)."""
    h = np.zeros((128, 128), np.float32)
    h[30:60, 20:70] = 20.0              # rows = y, columns = x
    h[75:110, 60:95] = 35.0
    return h


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", help="AIRWISE split file (e.g. test.npz); default: a made-up tile")
    ap.add_argument("--map", type=int, default=0)
    args = ap.parse_args()

    model = load_model()                # GPU if there is one, otherwise CPU; load once, reuse for every call

    # ------------------------------------------------------------ 1. one transmitter, one altitude
    if args.npz:
        d = np.load(args.npz)
        k = args.map
        heights = d["heights"][d["scene_idx"][k]]
        tx, altitude = d["station_pos"][k], float(d["altitude"][k])
    else:
        heights, tx, altitude = toy_tile(), np.array([-40.0, 10.0, 2.0]), 15.0
    radio_map = predict_radio_map(heights, tx, altitude, model=model, mask_buildings=True)   # (128, 128), dB
    print(f"path gain: min {np.nanmin(radio_map):.1f} dB, max {np.nanmax(radio_map):.1f} dB (NaN = inside buildings)")
    if args.npz:
        valid = heights < altitude - 0.5
        truth = np.maximum(d["target_db"][k], -150.0)
        print(f"MAE vs ray tracing: {np.abs(radio_map - truth)[valid].mean():.2f} dB")

    # ------------------------------------------------------------ 2. many transmitters on the same tile (batched)
    rng = np.random.default_rng(0)
    free = np.argwhere(heights < 1.0)                                            # ground cells (row i, column j)
    cells = free[rng.choice(len(free), 24, replace=False)]
    txs = np.column_stack([cells[:, 1] - 63.5, cells[:, 0] - 63.5, np.full(24, 2.0)])   # x, y, z = 2 m
    maps = predict_radio_map(heights, txs, 15.0, model=model, mask_buildings=True)      # (24, 128, 128)

    # e.g. "how many transmitters can the drone hear from each cell" with a -84 dB threshold
    heard = (maps >= -84.0).sum(axis=0)
    print(f"{len(txs)} maps, cells hearing at least one transmitter: {(heard > 0).mean():.0%}")

    try:
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 3, figsize=(15, 4.5))
        ext = (-64, 64, -64, 64)
        ax[0].imshow(heights, origin="lower", extent=ext, cmap="gray_r")
        ax[0].set_title("heights (m)")
        im = ax[1].imshow(radio_map, origin="lower", extent=ext, cmap="viridis", vmin=-150, vmax=-50)
        ax[1].plot(tx[0], tx[1], "r^")
        ax[1].set_title(f"path gain (dB), drone at {altitude:g} m")
        fig.colorbar(im, ax=ax[1])
        im = ax[2].imshow(heard, origin="lower", extent=ext, cmap="Blues")
        ax[2].plot(txs[:, 0], txs[:, 1], "k^", ms=4)
        ax[2].set_title("transmitters heard (>= -84 dB), 15 m")
        fig.colorbar(im, ax=ax[2])
        for a in ax:
            a.set_xlabel("x (m)"); a.set_ylabel("y (m)")
        fig.tight_layout()
        out = Path(__file__).resolve().parent / "example.png"
        fig.savefig(out, dpi=110)
        print("figure:", out)
    except ImportError:
        pass


if __name__ == "__main__":
    main()
