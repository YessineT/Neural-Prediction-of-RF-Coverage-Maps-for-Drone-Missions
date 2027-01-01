"""
The 20 new maps of Level 3: 4 per flat city type (hilly maps are left out, the network input assumes flat ground),
drawn at random, not chosen by looking at them. The use of each map is fixed here, before any result.

    python maps_level3.py       # downloads the city scenes (Hugging Face) that are missing, and prints the list
"""
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SCENES = HERE.parents[1] / "dataset-generation" / "1st batch" / "scenes_city"
FAMILIES = ["blocks", "canyon", "courtyard", "downtown", "grid"]


def maps():
    """[(name, use, seed of its drone positions)], city types taken in turn; test and val maps come first."""
    rng = np.random.default_rng(2026)
    ids = {f: 2 + rng.permutation(88)[:4] for f in FAMILIES}                    # 0 and 1 were used before
    fam = [FAMILIES[i] for i in rng.permutation(5)]
    names = [f"{f}_{ids[f][k]:04d}" for k in range(4) for f in fam]
    use = ["test"] * 2 + ["val"] * 2 + ["train"] * 16
    return [(n, u, 3000 + i) for i, (n, u) in enumerate(zip(names, use))]


if __name__ == "__main__":
    from huggingface_hub import snapshot_download
    m = maps()
    missing = [n for n, _, _ in m if not (SCENES / n / "meta.json").exists()]
    if missing:
        snapshot_download("TYessine/airwise-rf-coverage-maps", repo_type="dataset", local_dir=SCENES.parent / "_hf",
                          allow_patterns=[f"scenes/{n}/*" for n in missing])
        for n in missing:
            (SCENES.parent / "_hf" / "scenes" / n).rename(SCENES / n)
    for n, u, s in m:
        with np.load(SCENES / n / "height_map.npz") as f:
            built, terrain = f["surface"] - f["terrain"], f["terrain"]
        print(f"{n:16s} {u:5s} seed {s}  built {(built > .5).mean():.0%}  max height {built.max():.0f} m  "
              f"terrain range {np.ptp(terrain):.1f} m")
