"""
Checks predict_radio_map against the ray traced ground truth of the AIRWISE test / OOD splits.

The MAE is computed like in training (summarize() of airwise_pipeline.py: absolute error summed over the cells below
the drone of all maps, divided by their number; target clamped at -150 dB), so the result should be close to the run's
results.json: test 2.62 dB, OOD 2.83 dB.

    python radio_map/verify.py --data-dir path/to/npz --splits test ood --max-maps 300
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import radio_map as rm  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True, help="folder with <split>.npz of the AIRWISE dataset")
    ap.add_argument("--splits", nargs="+", default=["test", "ood"])
    ap.add_argument("--max-maps", type=int, default=None, help="random subset of maps per split (default: all)")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    model = rm.load_model(device=args.device)
    print("device:", next(model.parameters()).device)
    for split in args.splits:
        d = np.load(Path(args.data_dir) / f"{split}.npz")
        heights, scene_idx = d["heights"], d["scene_idx"]
        station, altitude, target = d["station_pos"], d["altitude"], d["target_db"]
        names = d["scene_names"].astype(str)
        n = len(altitude)
        idx = np.arange(n)
        if args.max_maps and args.max_maps < n:
            idx = np.sort(np.random.default_rng(0).choice(n, args.max_maps, replace=False))
        sae, cnt, fams, alts, t0 = [], [], [], [], time.time()
        # one call per scene: walls and corners are extracted once and the maps go through the model in batches
        for s in np.unique(scene_idx[idx]):
            ks = idx[scene_idx[idx] == s]
            pred = rm.predict_radio_map(heights[s], station[ks], altitude[ks], model=model)
            for p, k in zip(pred, ks):
                valid = heights[s] < altitude[k] - 0.5
                sae.append(np.abs(p - np.maximum(target[k], -150.0))[valid].sum())
                cnt.append(valid.sum())
                fams.append(names[s].rsplit("_", 1)[0])
                alts.append(altitude[k])
        sae, cnt, fams, alts = np.array(sae), np.array(cnt), np.array(fams), np.array(alts)

        def mae(m):
            return sae[m].sum() / cnt[m].sum()
        print(f"\n{split}: {len(sae)} maps, MAE {mae(slice(None)):.3f} dB, {(time.time() - t0) / len(sae):.2f} s per map")
        for f in np.unique(fams):
            print(f"  {f:10s} {mae(fams == f):.3f} dB ({(fams == f).sum()} maps)")
        for a in np.unique(alts):
            print(f"  {a:4.0f} m     {mae(alts == a):.3f} dB")


if __name__ == "__main__":
    main()
