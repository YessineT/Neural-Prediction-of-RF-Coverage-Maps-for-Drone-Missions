"""
Reference without any learning: assume the signal came straight from the user to the drone.

For every candidate ground spot, the direct path would arrive with a known delay and direction. The estimate is the spot
whose expected delay and direction collect the most received power (matched filter over delay and array). It is
accurate with line of sight and wrong when the direct path is blocked, which shows what the CNN has to add.

The candidates are shifted by 1 m from the spots of the dataset, so that no user stands exactly on one.

    python straight_path.py canyon_0000      # writes runs/<scene>/straight_path/pred.npz (validation and test drones)
"""

import itertools
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from knn_baseline import add_noise  # noqa: E402

C, FC, BW, L_MIN = 299792458.0, 2.4e9, 50e6, -4


def steering(u, conv):
    """(S, 16) phases of a 4 x 4 half-wavelength array for unit directions u (drone -> spot), convention conv."""
    swap, s0, s1 = conv
    a, b = (u[:, 1], u[:, 0]) if swap else (u[:, 0], u[:, 1])
    k = np.arange(4)
    ph = s0 * a[:, None, None] * k[None, :, None] + s1 * b[:, None, None] * k[None, None, :]
    return np.exp(1j * np.pi * ph).reshape(len(u), 16)


def locate(csi, drone, grid, conv, bs=256):
    rel = grid - drone
    r = np.linalg.norm(rel, axis=1)
    a = steering(rel / r[:, None], conv).astype(np.complex64)
    t = r / C * BW - L_MIN
    taps = np.arange(csi.shape[-1])
    w = np.sinc(taps[None] - t[:, None]).astype(np.float32)                 # delay response of each spot
    w /= np.linalg.norm(w, axis=1, keepdims=True)
    out = []
    for s in range(0, len(csi), bs):
        h = csi[s:s + bs].reshape(-1, 16, csi.shape[-1])                    # polarisations as separate looks
        z = np.einsum("nst,st->ns", np.einsum("nmt,sm->nst", h, a.conj(), optimize=True), w, optimize=True)
        p = (np.abs(z) ** 2).reshape(-1, 2, len(grid)).sum(1)
        out.append(p.argmax(1))
    return grid[np.concatenate(out), :2]


def main():
    scene = sys.argv[1]
    root = HERE / "data" / scene
    lay = np.load(root / "layout.npz")
    grid, drones = lay["grid_positions"], lay["drone_pos"]
    cand = grid + np.array([1.0, 1.0, 0.0], np.float32)
    # antenna numbering and sign convention: the one of 8 that fits line of sight samples of a training drone
    i = int(np.where(lay["drone_split"] == "train")[0][0])
    z = np.load(root / f"drone_{i:02d}.npz")
    k = np.where(z["los"])[0][::15]
    med = {}
    for conv in itertools.product((0, 1), (1, -1), (1, -1)):
        p = locate(z["csi"][k], drones[i], cand, conv)
        med[conv] = np.median(np.linalg.norm(p - grid[z["index"][k], :2], axis=1))
    conv = min(med, key=med.get)
    print("median error per convention:", {c: round(float(m), 1) for c, m in med.items()}, flush=True)
    pred, noisy, d, g = [], [], [], []
    rng = np.random.default_rng(0)
    t0 = time.time()
    for i in np.where(np.isin(lay["drone_split"], ("test", "val")))[0]:
        z = np.load(root / f"drone_{i:02d}.npz")
        p = locate(z["csi"], drones[i], cand, conv)
        noisy.append(locate(add_noise(z["csi"], 20.0, rng).astype(np.complex64), drones[i], cand, conv))
        e = np.linalg.norm(p - grid[z["index"], :2], axis=1)
        print(f"drone {i:02d}: line of sight median {np.median(e[z['los']]):.1f} m, blocked "
              f"{np.median(e[~z['los']]):.1f} m ({time.time() - t0:.0f} s)", flush=True)
        pred.append(p); d.append(np.full(len(p), i)); g.append(z["index"])
    out = HERE / "runs" / scene / "straight_path"
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / "pred.npz", pred=np.concatenate(pred), snr_20=np.concatenate(noisy), d=np.concatenate(d), g=np.concatenate(g))


if __name__ == "__main__":
    main()
