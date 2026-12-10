"""
Figures of finished runs: the input channels of a few maps, the prediction of every run and its error map.

    python visualize.py --runs runs/pmnet_small_s0 runs/pmnet_medium_s0 runs/pmnet_large_s0 --split test
    python visualize.py --runs runs/pm_mse_nolos_s0 runs/pm_mse_los_s0 --split ood --altitudes 15 60 --families canyon

For every drawn map it writes into --out:
    inputs_<split>_<family>_<alt>m.png   every input channel of the first run, and the ground truth
    pred_<split>_<family>_<alt>m.png     ground truth and the prediction of every run, with its RMSE
    err_<split>_<family>_<alt>m.png      prediction - truth (red = too strong, blue = too weak)
    rmse_per_map_<split>.csv             RMSE of every run on every drawn map
"""
import argparse
import csv
import textwrap
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from channels import make_inputs
from data import load_split
from engine import DEVICE, model_predictor
from model import build_model
from train import load_run_cfg

DESCRIPTIONS = dict(
    height="building height (m)", rel_height="drone altitude minus building height (m)",
    valid="1 where the drone can be (building lower than the drone)", tx="marker at the transmitter (star)",
    fspl="free-space path gain, ignores the buildings (dB)", tx_z="transmitter height (m)",
    altitude="drone altitude (m)", los="1 if the straight ray from the transmitter is not blocked",
    los_cont="ray clearance squashed to 0-1; 0.5 = grazing a roof", height_edge="outlines of the buildings",
    reflection="strongest single wall reflection (0-1 scale)", diffraction="knife-edge diffraction gain (0-1 scale)",
)


def load_run(run_dir):
    """(cfg, predict) of a finished run, rebuilt from its config.json and best.pt."""
    cfg = load_run_cfg(run_dir)
    model = build_model(cfg).to(DEVICE)
    model.load_state_dict(torch.load(run_dir / "best.pt", map_location=DEVICE, weights_only=False)["model"])
    model.eval()
    return cfg, model_predictor(model, cfg)


def pick_maps(family, altitude, altitudes, families, max_maps):
    """First map of every (family, altitude) pair, sorted by family then altitude, at most max_maps of them."""
    seen, idx = set(), []
    for i in range(len(altitude)):
        f, a = str(family[i]), int(round(float(altitude[i])))
        if a in altitudes and (not families or f in families) and (f, a) not in seen:
            seen.add((f, a))
            idx.append(i)
    idx.sort(key=lambda i: (str(family[i]), float(altitude[i])))
    return idx[:max_maps]


def draw(panels, ncols, title, out, station, shared_cbar=False, size=3.2):
    """panels: list of (title, explanation, image, cmap, vmin, vmax, colour bar label)."""
    nrows = int(np.ceil(len(panels) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(size * ncols, (size + (0.5 if shared_cbar else 1.0)) * nrows),
                             squeeze=False, layout="constrained" if shared_cbar else None)
    im = None
    for ax, (name, desc, img, cmap, vmin, vmax, label) in zip(axes.flat, panels):
        cm = plt.get_cmap(cmap).copy()
        cm.set_bad("#bfbfbf")                                  # cells inside buildings taller than the drone
        im = ax.imshow(img, cmap=cm, vmin=vmin, vmax=vmax, origin="lower")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(name, fontsize=9, fontweight="bold")
        if desc:
            ax.set_xlabel(textwrap.fill(desc, 36), fontsize=7)
        ax.plot(*station, marker="*", color="cyan", ms=9, mec="k", mew=0.6, ls="none")
        if not shared_cbar:
            cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
            cb.ax.tick_params(labelsize=7)
            cb.ax.set_title(label, fontsize=7)
    for ax in list(axes.flat)[len(panels):]:
        ax.axis("off")
    if shared_cbar:
        fig.colorbar(im, ax=axes, shrink=0.6, label=panels[-1][6])
    else:
        fig.subplots_adjust(top=0.90, hspace=0.45, wspace=0.3)
    fig.suptitle(title, fontsize=11)
    fig.savefig(out, dpi=130, bbox_inches="tight")
    plt.close(fig)


def input_panels(x, truth, valid, cfg):
    """One panel per input channel (in physical units where there are any), plus the ground truth."""
    hs, lo, hi = cfg["height_scale"], cfg["floor_db"], cfg["max_db"]
    mask = lambda a: np.ma.masked_where(~valid, a)
    panels = [("Ground truth", "ray traced path gain; grey = inside buildings taller than the drone", mask(truth),
               "inferno", -140, -60, "dB")]
    for i, name in enumerate(cfg["in_channels"]):
        img, unit, vmin, vmax, cmap = x[i], "", 0, 1, "viridis"
        if name in ("height", "rel_height", "tx_z", "altitude"):
            img, unit = img * hs, "m"
            vmin, vmax = (min(0.0, float(img.min())), max(1.0, float(img.max())))
        elif name in ("fspl", "diffraction", "reflection"):
            img, unit, vmin, vmax, cmap = img * (hi - lo) + lo, "dB", -140, -60, "inferno"
        panels.append((name, DESCRIPTIONS.get(name, ""), img, cmap, vmin, vmax, unit))
    return panels


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", required=True, help="run folders with config.json and best.pt")
    ap.add_argument("--labels", nargs="*", default=None, help="one label per run (default: folder names)")
    ap.add_argument("--data-dir", default=None, help="folder with <split>.npz (default: Hugging Face)")
    ap.add_argument("--split", default="test", choices=["val", "test", "ood"])
    ap.add_argument("--altitudes", type=int, nargs="+", default=[15, 60])
    ap.add_argument("--families", nargs="*", default=None, help="only these map families (default: all)")
    ap.add_argument("--max-maps", type=int, default=6)
    ap.add_argument("--err-range", type=float, default=30, help="error maps go from -x to +x dB")
    ap.add_argument("--out", default="figures")
    a = ap.parse_args()

    runs = [Path(r) for r in a.runs]
    labels = a.labels or [r.name for r in runs]
    loaded = [load_run(r) for r in runs]
    cfg0 = {**loaded[0][0], **({"data_dir": a.data_dir} if a.data_dir else {})}
    ds = load_split(a.split, cfg0)
    idx = pick_maps(ds.family, ds.altitude.numpy(), set(a.altitudes), a.families, a.max_maps)
    if not idx:
        raise SystemExit("no map matches --altitudes / --families")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for i in idx:
        h, st, alt, tgt = ds.batch([i], DEVICE)
        valid = (h < alt.view(-1, 1, 1) - 0.5)[0].cpu().numpy()
        truth = tgt[0].clamp_min(cfg0["floor_db"]).cpu().numpy()
        W = h.shape[-1]
        station = (float(st[0, 0]) + (W - 1) / 2, float(st[0, 1]) + (W - 1) / 2)      # (column, row)
        fam, a_m = str(ds.family[i]), int(round(float(alt[0])))
        tag, sub = f"{a.split}_{fam}_{a_m}m", f"{a.split} split, {fam}, drone at {a_m} m (map #{i}); star = transmitter"
        x, _ = make_inputs(h, st, alt, cfg0)
        draw(input_panels(x[0].cpu().numpy(), truth, valid, cfg0), 4, f"Inputs of {labels[0]}: {sub}",
             out / f"inputs_{tag}.png", station)
        mask = lambda arr: np.ma.masked_where(~valid, arr)
        preds = {lb: predict(h, st, alt)[0].cpu().numpy() for lb, (_, predict) in zip(labels, loaded)}
        rmse = {lb: float(np.sqrt(((p - truth)[valid] ** 2).mean())) for lb, p in preds.items()}
        gt = ("Ground truth", "", mask(truth), "inferno", -140, -60, "path gain (dB)")
        draw([gt] + [(f"{lb}\nRMSE {rmse[lb]:.2f} dB", "", mask(p), "inferno", -140, -60, "path gain (dB)")
                     for lb, p in preds.items()], 4, f"Predictions: {sub}", out / f"pred_{tag}.png", station, True)
        draw([gt] + [(f"{lb}\nRMSE {rmse[lb]:.2f} dB", "", mask(p - truth), "RdBu_r", -a.err_range, a.err_range,
                      "prediction - truth (dB)") for lb, p in preds.items()],
             4, f"Errors: {sub}", out / f"err_{tag}.png", station, True)
        rows.append({"map": i, "family": fam, "altitude_m": a_m, **{lb: round(v, 3) for lb, v in rmse.items()}})
        print(f"{tag}: " + ", ".join(f"{lb} {v:.2f}" for lb, v in rmse.items()))
    with open(out / f"rmse_per_map_{a.split}.csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    print("figures written to", out)


if __name__ == "__main__":
    main()
