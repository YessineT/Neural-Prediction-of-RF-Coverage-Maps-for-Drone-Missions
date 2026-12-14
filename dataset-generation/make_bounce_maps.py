"""
Computes the multi-bounce reflection maps (bounce_maps.py) of every map of the AIRWISE coverage dataset.

For every cell of the drone plane, the map stores the smallest number of reflections a ray launched from the ground
station needs to reach it (0 = line of sight, ..., 8, 255 = not reached with 8 reflections). One launch with 8
reflections gives every smaller limit too: the "2-bounce map" is the same map with every order above 2 counted as
not reached.

The files follow the coverage dataset exactly: map k of bounce_<split>.npz belongs to the same scene, station and
altitude as target_db[k] of <split>.npz, on the same grid. The 4 maps of a station (4 drone altitudes) are computed
from one launch, and several stations are traced together on the GPU (--batch).

Output (default folder: dataset/bounce/), one file per split, bounce_<split>.npz:
    order         (N, 128, 128) uint8   minimum number of reflections, 0..8, 255 = not reached
    scene_names   (S,)                  scene name
    scene_idx     (N,) int32            scene of every map
    station_pos   (N, 3) float32        ground station x, y, z, m
    altitude      (N,) float32          drone altitude, m
    ms_per_map    ()  float32           generation time per map (GPU, including scene preparation)
    params        ()                    the parameters used (JSON text)

Usage (from the repository root):
    python dataset-generation/make_bounce_maps.py                  # all splits, from Hugging Face
    python dataset-generation/make_bounce_maps.py --splits val     # one split
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

import bounce_maps as bm

REPO_ID = "TYessine/airwise-rf-coverage-maps"


def load_split(split, data_dir):
    if data_dir is not None:
        path = Path(data_dir) / f"{split}.npz"
    else:
        from huggingface_hub import hf_hub_download            # public repository: no login needed to download
        path = Path(hf_hub_download(REPO_ID, f"{split}.npz", repo_type="dataset"))
    return np.load(path)


def station_groups(scene_idx, station):
    """Lists the maps of every station (same scene and same station position, one map per altitude)."""
    groups, where = [], {}
    for k in range(len(scene_idx)):
        key = (int(scene_idx[k]), *np.round(station[k], 3).tolist())
        if key not in where:
            where[key] = len(groups)
            groups.append([])
        groups[where[key]].append(k)
    return groups


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--splits", nargs="+", default=["train", "val", "test", "ood"])
    ap.add_argument("--data-dir", default=None, help="folder with <split>.npz (default: download from Hugging Face)")
    ap.add_argument("--out", default="dataset/bounce")
    ap.add_argument("--batch", type=int, default=8, help="stations traced together on the GPU")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    print("parameters:", json.dumps(bm.PARAMS))
    for split in args.splits:
        d = load_split(split, args.data_dir)
        heights, scene_idx = d["heights"], d["scene_idx"].astype(np.int32)
        station, altitude = d["station_pos"].astype(np.float32), d["altitude"].astype(np.float32)
        n = len(altitude)
        groups = station_groups(scene_idx, station)
        assert len({len(g) for g in groups}) == 1, "every station must have the same number of altitudes"
        order = np.full((n, bm.N_CELLS, bm.N_CELLS), bm.NOT_REACHED, np.uint8)
        scenes = {}
        t0 = time.perf_counter()
        for b in range(0, len(groups), args.batch):
            gs = groups[b:b + args.batch]
            for g in gs:
                s = int(scene_idx[g[0]])
                if s not in scenes:
                    scenes[s] = bm.scene_surfaces(heights[s])
            maps = bm.bounce_orders_batch([scenes[int(scene_idx[g[0]])] for g in gs], [station[g[0]] for g in gs],
                                          [altitude[g] for g in gs], device=args.device)
            for g, m in zip(gs, maps):
                order[g] = np.stack(m)
            done = sum(len(g) for g in groups[:b + len(gs)])
            if (b // args.batch) % 25 == 24 or done == n:
                el = time.perf_counter() - t0
                print(f"[{split}] {done}/{n} maps, {el / 60:.1f} min, eta {el / done * (n - done) / 60:.1f} min",
                      flush=True)
        if args.device.startswith("cuda"):
            torch.cuda.synchronize()
        ms_per_map = 1000 * (time.perf_counter() - t0) / n
        out = out_dir / f"bounce_{split}.npz"
        np.savez_compressed(out, order=order, scene_names=d["scene_names"], scene_idx=scene_idx, station_pos=station,
                            altitude=altitude, ms_per_map=np.float32(ms_per_map),
                            params=np.array(json.dumps(bm.PARAMS)))
        print(f"{split}: {n} maps -> {out} ({out.stat().st_size / 1e6:.1f} MB), {ms_per_map:.0f} ms per map")


if __name__ == "__main__":
    main()
