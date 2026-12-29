"""
CSI dataset for Level 2 localization: same map, the drone can be anywhere.

Same ray tracing as Level 1 (../make_csi_dataset.py: grid of ground spots, 4 x 4 dual polarised array, 2.4 GHz,
50 MHz), repeated for many drone positions. Drone positions are spread over the map (one per tile of a coarse
layout, random inside its tile), with altitudes 30, 45 and 60 m, at least --clearance m above whatever is below.

Two things are held out, so that the test shows what Level 2 is about:
    drones   --test-drones positions are only used for testing, --val-drones only to pick the training epoch
    areas    the same 32 m blocks as in Level 1 (spatial_split, same seed)

Resumable: every drone is its own file, written when it is finished. Running the same command again continues
with the missing drones.

Output, <out>/<scene>/:
    layout.npz     drone_pos (D, 3), drone_split (D,) train / val / test, grid_positions (G, 3), split (G,) area
                   split of every grid spot, test_blocks, heights (128, 128), config
    drone_XX.npz   csi (N, M, T), index (N,) row of each sample in grid_positions, los, path_gain_db, num_paths,
                   drone_pos, trace_time

Usage (repo .venv, which has sionna-rt):
    python make_dataset.py canyon_0000                       # 20 drone positions
    python make_dataset.py canyon_0000 --num-drones 40       # adds positions 20..39, all of them for training
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import make_csi_dataset as l1  # noqa: E402


def drone_positions(surface, n, altitudes, margin, clearance, rng):
    """n positions, one per tile of a near-square layout (random inside the tile), altitudes balanced."""
    half = surface.shape[0] / 2
    cols = int(np.ceil(np.sqrt(n)))
    rows = int(np.ceil(n / cols))
    tiles = rng.permutation(rows * cols)[:n]
    alts = rng.permutation(np.resize(altitudes, n))
    w, h = 2 * (half - margin) / cols, 2 * (half - margin) / rows
    out = []
    for t, z in zip(tiles, alts):
        for _ in range(1000):
            x = -half + margin + (t % cols + rng.random()) * w
            y = -half + margin + (t // cols + rng.random()) * h
            i, j = int(y + half), int(x + half)
            around = surface[max(0, i - 2):i + 3, max(0, j - 2):j + 3].max()
            if around + clearance <= z:
                break
        else:
            z = float(max(altitudes))          # tile full of tall buildings: fly higher
        out.append((x, y, z))
    return np.array(out, np.float32)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("scene")
    ap.add_argument("--scenes", default=str(HERE.parents[1] / "dataset-generation" / "1st batch" / "scenes_city"))
    ap.add_argument("--out", default=str(HERE / "data"))
    ap.add_argument("--num-drones", type=int, default=20)
    ap.add_argument("--base-drones", type=int, default=20,
                    help="size of the first set; test and validation drones come from it, later ones are training")
    ap.add_argument("--test-drones", type=int, default=4)
    ap.add_argument("--val-drones", type=int, default=3)
    ap.add_argument("--altitudes", type=float, nargs="+", default=[30.0, 45.0, 60.0])
    ap.add_argument("--margin", type=float, default=6.0, help="min distance of a drone to the map border, m")
    ap.add_argument("--clearance", type=float, default=5.0, help="min height above the surface below, m")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--batch", type=int, default=250,
                    help="receivers per PathSolver call, as in Level 1. Keep it the same for a whole dataset: with a "
                         "smaller batch Sionna keeps a few more weak paths (some spots change by up to 1 dB)")
    a = ap.parse_args()

    # Level 1 defaults for everything about the ray tracing
    argv, sys.argv = sys.argv, ["make_csi_dataset.py"]
    l1_args = l1_parser_defaults()
    sys.argv = argv
    l1_args.batch, l1_args.seed = a.batch, 2026

    scene_dir = Path(a.scenes) / a.scene
    out = Path(a.out) / a.scene
    out.mkdir(parents=True, exist_ok=True)
    grid, surface = l1.free_grid(scene_dir, l1_args.spacing, l1_args.wall_margin, l1_args.edge_margin,
                                 l1_args.height_agl, 0.0, np.random.default_rng(2026))
    half = surface.shape[0] / 2
    split, blocks = l1.spatial_split(grid[:, :2], half, l1_args.split_block, l1_args.split_test_blocks,
                                     l1_args.split_gap, 2026)

    # positions: a first set, then further sets of the same size with their own random stream
    parts = [drone_positions(surface, a.base_drones, a.altitudes, a.margin, a.clearance,
                             np.random.default_rng([a.seed, k]))
             for k in range(int(np.ceil(a.num_drones / a.base_drones)))]
    drones = np.concatenate(parts)[:a.num_drones]
    dsplit = np.full(len(drones), "train", dtype="<U5")
    # held-out drones: random, but taking the altitudes in turn, so that every altitude is tested
    perm = np.random.default_rng([a.seed, 999]).permutation(a.base_drones)
    by_alt = [[i for i in perm if drones[i, 2] == z] for z in a.altitudes]
    held = [g[k] for k in range(a.base_drones) for g in by_alt if k < len(g)]
    dsplit[held[:a.test_drones]] = "test"
    dsplit[held[a.test_drones:a.test_drones + a.val_drones]] = "val"

    f = out / "layout.npz"
    if f.exists():
        old = np.load(f)
        k = min(len(old["drone_pos"]), len(drones))
        assert np.allclose(old["drone_pos"][:k], drones[:k]) and (old["drone_split"][:k] == dsplit[:k]).all(), \
            "settings differ from the existing layout.npz: use another --out"
    np.savez(f, drone_pos=drones, drone_split=dsplit, grid_positions=grid, split=split, test_blocks=blocks,
             heights=surface.astype(np.float32), scene_name=np.array(a.scene),
             config=np.array(json.dumps({**vars(l1_args), **{f"l2_{k}": v for k, v in vars(a).items()}},
                                        sort_keys=True, default=str)))
    for i, (p, s) in enumerate(zip(drones, dsplit)):
        print(f"drone {i:02d} {s:5s} x {p[0]:6.1f} y {p[1]:6.1f} z {p[2]:4.0f}")

    row = {tuple(np.round(g, 3)): i for i, g in enumerate(grid[:, :2])}
    t_all, done = time.time(), 0
    for i, p in enumerate(drones):
        f = out / f"drone_{i:02d}.npz"
        if f.exists():
            continue
        l1_args.drones = [float(c) for c in p]
        r = l1.trace_scene(scene_dir, l1_args)
        index = np.array([row[tuple(np.round(q, 3))] for q in r["positions"][:, :2]])
        tmp = out / f"drone_{i:02d}.tmp.npz"
        np.savez_compressed(tmp, csi=r["csi"][:, 0], index=index, los=r["los"][:, 0], num_paths=r["num_paths"][:, 0],
                            path_gain_db=r["path_gain_db"][:, 0], drone_pos=p, trace_time=r["trace_time"])
        tmp.replace(f)
        done += 1
        left = sum(not (out / f"drone_{k:02d}.npz").exists() for k in range(len(drones)))
        per = (time.time() - t_all) / done
        print(f"DRONE {i:02d} done: {len(index)}/{len(grid)} spots, LOS {r['los'].mean():.0%}, "
              f"{float(r['trace_time']):.0f} s; {left} left, about {left * per / 60:.0f} min", flush=True)
    print("DATASET COMPLETE", flush=True)


def l1_parser_defaults():
    """The default settings of ../make_csi_dataset.py, without running it."""
    captured = {}
    real = argparse.ArgumentParser.parse_args

    def grab(self, *args, **kw):
        captured["args"] = real(self, [])
        raise SystemExit
    argparse.ArgumentParser.parse_args = grab
    try:
        l1.main()
    except SystemExit:
        pass
    finally:
        argparse.ArgumentParser.parse_args = real
    return captured["args"]


if __name__ == "__main__":
    main()
