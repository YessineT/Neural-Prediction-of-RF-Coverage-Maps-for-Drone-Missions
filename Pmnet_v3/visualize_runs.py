"""
Qualitative figures for the runs: what the model gets as input, and what every run predicts.

For a few maps of one split it writes, into --out:
    inputs_<split>_<family>_<alt>m.png   every input channel (and the ground truth), with a one-line explanation each
    pred_<split>_<family>_<alt>m.png     ground truth and the prediction of every run found, with its RMSE
    err_<split>_<family>_<alt>m.png      the same, as error maps (prediction - truth: red = too strong, blue = too weak)
    rmse_per_map_<split>.csv             RMSE of every run on every drawn map

Needs next to it: train_pmnet.py, pmnet_slim.py, yessine_port.py, extra_channels.py. Every run folder needs
results.json and best.pt (runs whose best.pt is missing are skipped). Run folders are expected to be named
pm_<configuration>_s<seed>, as in run_matrix.ps1.

    python visualize_runs.py --data ./npz --runs-dir runs --split test --out figures
    python visualize_runs.py --data ./npz --split ood --altitudes 15 30 60 --families canyon hilly --seed 1
"""
import argparse
import csv
import json
import textwrap
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

import train_pmnet as T
import yessine_port as Y
import extra_channels as X      # noqa: F401  (makes Y.make_inputs know "los_cont" and "height_edge")

RUNS = [("pm_mse_nolos", "MSE"), ("pm_l1_nolos", "L1"), ("pm_huber_nolos", "Huber"), ("pm_combo_nolos", "Combo"),
        ("pm_mse_los", "MSE + LoS"), ("pm_combo_los", "Combo + LoS"),
        ("pm_combo_los_asym", "Combo + LoS + asym. floor"),
        ("pm_mse_los_hedge", "MSE + LoS + height edges"), ("pm_mse_los_lcont", "MSE + LoS + continuous LoS"),
        ("pm_mse_los_hedge_lcont", "MSE + LoS + both")]


class Squeezed(nn.Module):
    """PMNet returns (B, 1, H, W); the evaluation code expects (B, H, W). Same wrapper as in train_yessine_setup.py."""

    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x):
        return self.net(x).squeeze(1)


def load_run(run_dir, pmnet_dir):
    """predict(heights, station, altitude) -> dB, rebuilt from the run's own results.json and best.pt."""
    res = json.loads((run_dir / "results.json").read_text())
    cfg, mk = res["cfg"], res["model_kwargs"]
    net = T.build_model(pmnet_dir, mk["variant"], mk["in_channels"], 0.1, mk["n_blocks"], mk["width"])
    model = Squeezed(net).to(Y.DEVICE)
    ck = torch.load(run_dir / "best.pt", map_location=Y.DEVICE, weights_only=False)
    model.load_state_dict(ck["model"])
    model.eval()
    return Y.model_predictor(model, cfg)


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


def draw(panels, ncols, suptitle, out, station=None, shared_cbar=False, size=3.2):
    """panels: list of (title, explanation, image, cmap, vmin, vmax, colourbar label)."""
    n = len(panels)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(size * ncols, (size + (0.5 if shared_cbar else 1.0)) * nrows),
                             squeeze=False, layout="constrained" if shared_cbar else None)
    im = None
    for ax, (title, desc, img, cmap, vmin, vmax, cl) in zip(axes.flat, panels):
        cm = plt.get_cmap(cmap).copy()
        cm.set_bad("#bfbfbf")                                  # cells inside buildings taller than the drone
        im = ax.imshow(img, cmap=cm, vmin=vmin, vmax=vmax, origin="lower")
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(title, fontsize=9, fontweight="bold")
        if desc:
            ax.set_xlabel(textwrap.fill(desc, 36), fontsize=7)
        if station is not None:
            ax.plot(station[0], station[1], marker="*", color="cyan", ms=9, mec="k", mew=0.6, ls="none")
        if not shared_cbar:
            cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
            cb.ax.tick_params(labelsize=7)
            if cl:
                cb.ax.set_title(cl, fontsize=7)
    for ax in list(axes.flat)[n:]:
        ax.axis("off")
    if shared_cbar and im is not None:
        fig.colorbar(im, ax=axes, shrink=0.6, label=panels[-1][6])
    if not shared_cbar:
        fig.subplots_adjust(top=0.90, hspace=0.45, wspace=0.3)
    fig.suptitle(suptitle, fontsize=11)
    fig.savefig(out, dpi=130, bbox_inches="tight")
    plt.close(fig)


def input_panels(x, truth, valid, cfg):
    """One panel per input channel of x (C, H, W) in physical units where there are any, plus the ground truth."""
    hs, lo, hi = cfg["height_scale"], cfg["floor_db"], cfg["max_db"]
    c = {n: x[i] for i, n in enumerate(cfg["in_channels"])}
    mask = lambda a: np.ma.masked_where(~valid, a)
    return [
        ("Ground truth (target)", "path gain the network must predict; grey = cells inside buildings taller than the "
                                  "drone", mask(truth), "inferno", -140, -60, "dB"),
        ("height", "building height, in metres", c["height"] * hs, "viridis", 0, float(c["height"].max() * hs) + 1e-6, "m"),
        ("rel_height", "drone altitude minus building height; negative = building taller than the drone",
         c["rel_height"] * hs, "RdBu", -float(abs(c["rel_height"]).max() * hs) - 1e-6,
         float(abs(c["rel_height"]).max() * hs) + 1e-6, "m"),
        ("valid", "1 where the drone can be: the building is lower than the drone altitude", c["valid"], "gray", 0, 1, ""),
        ("tx", "Gaussian blob marking the transmitter position (star)", c["tx"], "magma", 0, 1, ""),
        ("fspl", "free-space path gain from the transmitter, which ignores all buildings",
         c["fspl"] * (hi - lo) + lo, "inferno", -140, -60, "dB"),
        (f"tx_z = {float(c['tx_z'].mean()) * hs:.0f} m", "transmitter height, the same value in every cell",
         c["tx_z"] * hs, "viridis", 0, 60, "m"),
        (f"altitude = {float(c['altitude'].mean()) * hs:.0f} m", "drone height, the same value in every cell",
         c["altitude"] * hs, "viridis", 0, 60, "m"),
        ("los", "1 if the straight ray from the transmitter to this cell is not blocked", c["los"], "gray", 0, 1, ""),
        ("los_cont", "continuous LoS: ray clearance squashed to 0-1; 0.5 = grazing a roof, above = clear",
         c["los_cont"], "RdYlGn", 0, 1, ""),
        ("height_edge", "edge strength of the height map (outlines of the buildings)", c["height_edge"], "inferno", 0, 1,
         ""),
    ]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="", help="local folder with train/val/test/ood .npz (default: Hugging Face)")
    ap.add_argument("--hf-repo", default=T.HF_REPO)
    ap.add_argument("--cache-dir", default="")
    ap.add_argument("--pmnet-dir", default="", help="empty = pmnet_slim.py")
    ap.add_argument("--runs-dir", default="runs")
    ap.add_argument("--seed", type=int, default=0, help="which seed of every configuration to draw")
    ap.add_argument("--split", default="test", choices=["val", "test", "ood"])
    ap.add_argument("--altitudes", type=int, nargs="+", default=[15, 60])
    ap.add_argument("--families", nargs="*", default=None, help="only these map families (default: all)")
    ap.add_argument("--max-maps", type=int, default=6, help="at most this many maps are drawn")
    ap.add_argument("--vmin", type=float, default=-140)
    ap.add_argument("--vmax", type=float, default=-60)
    ap.add_argument("--err-range", type=float, default=30, help="error maps go from -x to +x dB")
    ap.add_argument("--out", default="figures")
    a = ap.parse_args()

    src = dict(data=a.data, repo=a.hf_repo, cache=a.cache_dir)
    f = T.get_split_file(a.split, src)
    if f is None:
        raise SystemExit(f"{a.split}.npz not found in {a.data}")
    ds = Y.CoverageSplit(f, a.split)
    print(ds)
    idx = pick_maps(ds.family, ds.altitude.numpy(), set(a.altitudes), a.families, a.max_maps)
    if not idx:
        raise SystemExit("no map matches --altitudes / --families")
    print("maps:", [(i, str(ds.family[i]), int(ds.altitude[i])) for i in idx])

    predictors = []
    for stem, label in RUNS:
        d = Path(a.runs_dir) / f"{stem}_s{a.seed}"
        if (d / "results.json").exists() and (d / "best.pt").exists():
            predictors.append((label, load_run(d, a.pmnet_dir)))
        else:
            print(f"skipped {d.name}: results.json or best.pt missing")
    if not predictors:
        raise SystemExit(f"no run found in {a.runs_dir}")
    print("runs:", [lb for lb, _ in predictors])

    cfg_all = {**Y.CFG, "in_channels": list(Y.CFG["in_channels"]) + ["los", "los_cont", "height_edge"],
               "los_cont_scale": 10.0, "height_edge_scale": 5.0}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for i in idx:
        h, st, alt, tgt = ds.batch([i], Y.DEVICE)
        valid = (h < alt.view(-1, 1, 1) - 0.5)[0].cpu().numpy()
        truth = tgt[0].cpu().numpy()
        W = h.shape[-1]
        station = (float(st[0, 0]) + (W - 1) / 2, float(st[0, 1]) + (W - 1) / 2)       # (column, row) of the transmitter
        fam, a_m = str(ds.family[i]), int(round(float(alt[0])))
        tag = f"{a.split}_{fam}_{a_m}m"
        sub = f"{a.split} split, {fam}, drone at {a_m} m (map #{i}); star = transmitter"

        x, _ = Y.make_inputs(h, st, alt, cfg_all)
        draw(input_panels(x[0].cpu().numpy(), truth, valid, cfg_all), 4, f"Inputs of the network: {sub}",
             out / f"inputs_{tag}.png", station)

        preds, rmse = {}, {}
        for label, predict in predictors:
            p = predict(h, st, alt)[0].cpu().numpy()
            preds[label] = p
            rmse[label] = float(np.sqrt(((p - np.maximum(truth, cfg_all["floor_db"]))[valid] ** 2).mean()))
        mask = lambda arr: np.ma.masked_where(~valid, arr)
        gt = ("Ground truth", "", mask(truth), "inferno", a.vmin, a.vmax, "path gain (dB)")
        draw([gt] + [(f"{lb}\nRMSE {rmse[lb]:.2f} dB", "", mask(preds[lb]), "inferno", a.vmin, a.vmax, "path gain (dB)")
                     for lb in preds], 4, f"Predictions: {sub}", out / f"pred_{tag}.png", station, shared_cbar=True)
        er = lambda lb: mask(preds[lb] - truth)
        draw([gt] + [(f"{lb}\nRMSE {rmse[lb]:.2f} dB", "", er(lb), "RdBu_r", -a.err_range, a.err_range,
                      "prediction - truth (dB): red = too strong, blue = too weak") for lb in preds],
             4, f"Errors: {sub}", out / f"err_{tag}.png", station, shared_cbar=True)
        rows.append({"map": i, "family": fam, "altitude_m": a_m, **{lb: round(v, 3) for lb, v in rmse.items()}})
        print(f"{tag}: " + ", ".join(f"{lb} {v:.2f}" for lb, v in rmse.items()))

    with open(out / f"rmse_per_map_{a.split}.csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    print("figures written to", out)


if __name__ == "__main__":
    main()