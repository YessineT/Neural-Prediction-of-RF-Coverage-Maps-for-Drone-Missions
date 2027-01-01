"""Sanity check of the 20 new maps, with the straight-path reference on every position: python check_new_maps.py"""
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from maps_level3 import maps
from straight_path import HERE, locate

CONV = (1, 1, -1)


def one(m):
    name, use, _ = m
    root = HERE / "data" / name
    lay = np.load(root / "layout.npz")
    grid, drones = lay["grid_positions"], lay["drone_pos"]
    cand = grid + np.array([1.0, 1.0, 0.0], np.float32)
    P, D, G, L, bad, short = [], [], [], [], 0, 0
    for i in range(5):
        z = np.load(root / f"drone_{i:02d}.npz")
        h = z["csi"]
        bad += int((~np.isfinite(h)).any((1, 2)).sum() + (np.abs(h).sum((1, 2)) == 0).sum())
        bad += int(not np.allclose(z["drone_pos"], drones[i])) + len(h) - len(np.unique(z["index"]))
        P.append(locate(h, drones[i], cand, CONV)); D.append(np.full(len(h), i)); G.append(z["index"]); L.append(z["los"])
    P, D, G, L = map(np.concatenate, (P, D, G, L))
    np.savez(HERE / "runs" / "level3" / f"geometry_{name}.npz", pred=P, d=D, g=G, los=L)
    e = np.linalg.norm(P - grid[G, :2], axis=1)
    return (f"{name:15s} {use:5s} samples {len(e):6d} ({len(e) / 5 / len(grid):4.0%} of spots)  bad {bad}  sees {L.mean():4.0%}  "
            f"geometry median: sees {np.median(e[L]):4.1f} m, blocked {np.median(e[~L]):5.1f} m  altitudes {drones[:, 2].astype(int).tolist()}")


if __name__ == "__main__":
    t = time.time()
    with ProcessPoolExecutor(4) as ex:
        for r in ex.map(one, maps()):
            print(r, flush=True)
    print(f"{time.time() - t:.0f} s")
