"""
Computes the reflection and diffraction maps (geometry_maps.py) of every map of the AIRWISE coverage dataset.

The files follow the coverage dataset exactly: map k of geometry_<split>.npz belongs to the same scene, station and
altitude as target_db[k] of <split>.npz, on the same grid.

Output (default folder: dataset/geometry/), one file per split, geometry_<split>.npz:
    reflection    (N, 128, 128) uint8   number of walls giving a one-bounce path, 0..3 (3 = 3 or more)
    diffraction   (N, 128, 128) uint8   diffraction value x 255 (0 = no corner path, 255 = straight corner path)
    scene_names   (S,)                  scene name
    scene_idx     (N,) int32            scene of every map
    station_pos   (N, 3) float32        ground station x, y, z, m
    altitude      (N,) float32          drone altitude, m
    params        ()                    the parameters used (JSON text)

Usage (from the repository root):
    python dataset-generation/make_geometry_maps.py                  # all splits, from Hugging Face
    python dataset-generation/make_geometry_maps.py --splits val     # one split
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np

import geometry_maps as gm

REPO_ID = "TYessine/airwise-rf-coverage-maps"


def load_split(split, data_dir):
    if data_dir is not None:
        path = Path(data_dir) / f"{split}.npz"
    else:
        from huggingface_hub import hf_hub_download            # public repository: no login needed to download
        path = Path(hf_hub_download(REPO_ID, f"{split}.npz", repo_type="dataset"))
    return np.load(path)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--splits", nargs="+", default=["train", "val", "test", "ood"])
    ap.add_argument("--data-dir", default=None, help="folder with <split>.npz (default: download from Hugging Face)")
    ap.add_argument("--out", default="dataset/geometry")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    print("parameters:", json.dumps(gm.PARAMS))
    for split in args.splits:
        t0 = time.perf_counter()
        d = load_split(split, args.data_dir)
        heights, scene_idx = d["heights"], d["scene_idx"].astype(np.int32)
        station, altitude = d["station_pos"].astype(np.float32), d["altitude"].astype(np.float32)
        n = len(altitude)
        reflection = np.zeros((n, gm.N_CELLS, gm.N_CELLS), np.uint8)
        diffraction = np.zeros((n, gm.N_CELLS, gm.N_CELLS), np.uint8)
        geometry = {}
        for k in range(n):
            s = int(scene_idx[k])
            if s not in geometry:
                geometry[s] = gm.scene_geometry(heights[s])
            r, df = gm.reflection_diffraction(heights[s], geometry[s], station[k], altitude[k], device=args.device)
            reflection[k] = r
            diffraction[k] = np.round(df * 255).astype(np.uint8)
            if (k + 1) % 500 == 0 or k + 1 == n:
                el = time.perf_counter() - t0
                print(f"[{split}] {k + 1}/{n} maps, {el / 60:.1f} min, eta {el / (k + 1) * (n - k - 1) / 60:.1f} min",
                      flush=True)
        out = out_dir / f"geometry_{split}.npz"
        np.savez_compressed(out, reflection=reflection, diffraction=diffraction, scene_names=d["scene_names"],
                            scene_idx=scene_idx, station_pos=station, altitude=altitude,
                            params=np.array(json.dumps(gm.PARAMS)))
        print(f"{split}: {n} maps -> {out} ({out.stat().st_size / 1e6:.1f} MB), {(time.perf_counter() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
