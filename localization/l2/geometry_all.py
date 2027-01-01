"""Straight-path reference (straight_path.py) on the first 20 drone positions of a map: python geometry_all.py canyon_0000"""
import sys

import numpy as np

from ground_map import CONV
from straight_path import HERE, locate

scene = sys.argv[1]
root = HERE / "data" / scene
lay = np.load(root / "layout.npz")
grid = lay["grid_positions"]
cand = grid + np.array([1.0, 1.0, 0.0], np.float32)
P, D, G = [], [], []
for i in range(20):
    z = np.load(root / f"drone_{i:02d}.npz")
    P.append(locate(z["csi"], lay["drone_pos"][i], cand, CONV)); D.append(np.full(len(P[-1]), i)); G.append(z["index"])
    print(scene, i, flush=True)
P, D, G = map(np.concatenate, (P, D, G))
old = np.load(HERE / "runs" / scene / "straight_path" / "pred.npz")
key = {k: p for k, p in zip(zip(D.tolist(), G.tolist()), P)}
same = np.mean([np.allclose(key[k], p) for k, p in zip(zip(old["d"].tolist(), old["g"].tolist()), old["pred"])])
print(f"{scene}: agrees with the Level 2 reference on {same:.2%} of its samples", flush=True)
np.savez(HERE / "runs" / "level3" / f"geometry_{scene}.npz", pred=P, d=D, g=G)
