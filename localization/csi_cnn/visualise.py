"""
Visual comparison of the ADP CNN and the kNN baseline on the test area (run after train.py; analyse.py not needed).

    python visualise.py

Writes to results/compare/:
    1_error_maps.png        error of every test spot over the scene, the four methods on one colour scale
    2_arrows_by_block.png   true -> predicted position, zoomed on each test block, CNN vs kNN
    3_los_vs_blocked.png    error distribution per method, LOS and blocked spots side by side
    4_improvement_map.png   per spot: kNN error minus CNN error (blue = CNN better, orange = kNN better)
    5_error_vs_distance.png median error against the ground distance to the drone
    6_cdf.png               error CDFs, all / LOS / blocked
"""

import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

from analyse import KNN_K, knn_errors
from data import LOC, block_ids

HERE = Path(__file__).resolve().parent
OUT = HERE / "results" / "compare"

# validated categorical slots 1-4 (dataviz default palette); line style is the second encoding (CNN solid, kNN dashed)
COL = {"CNN abs": "#257de0", "CNN rel": "#f47230", "kNN abs": "#00b894", "kNN rel": "#f2a600"}
LS = {"CNN abs": "-", "CNN rel": "-", "kNN abs": "--", "kNN rel": "--"}
NAME = {"CNN abs": "CNN, absolute timing", "CNN rel": "CNN, relative timing",
        "kNN abs": f"kNN (k={KNN_K['abs']}), absolute timing", "kNN rel": f"kNN (k={KNN_K['rel']}), relative timing"}
SEQ = LinearSegmentedColormap.from_list("blue_seq", ["#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
DIV = LinearSegmentedColormap.from_list("div", ["#f47230", "#efefef", "#257de0"])   # kNN better | CNN better
INK, INK2 = "#191919", "#666666"
plt.rcParams.update({"axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.titlesize": 10, "axes.labelsize": 9, "legend.fontsize": 8, "grid.color": "#e5e5e5",
                     "axes.spines.top": False, "axes.spines.right": False})


def scene(ax, d, lim=64):
    ax.imshow(np.where(d["heights"] > 0, d["heights"], np.nan), origin="lower", extent=[-64, 64, -64, 64],
              cmap=LinearSegmentedColormap.from_list("b", ["#d0d0d0", "#606060"]), vmin=0)
    ax.scatter([0], [0], marker="*", s=220, c="gold", edgecolors=INK, lw=0.8, zorder=6)
    ax.set_aspect("equal"); ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim)
    ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    d = np.load(LOC / "csi_dataset" / "blocks_0000.npz")
    pos = d["positions"][:, :2].astype(np.float64)
    tr, te = d["split"] == "train", d["split"] == "test"
    test = np.where(te)[0]
    P = pos[test]
    los = d["los"][:, 0][test]
    pred = {}
    for run, key in [("adp_abs", "CNN abs"), ("adp_rel", "CNN rel")]:
        z = np.load(HERE / "runs" / run / "pred_ensemble.npz")
        assert (z["idx"] == test).all()
        pred[key] = z["snr_none"]
    pred["kNN abs"] = knn_errors(d, None, "abs")
    pred["kNN rel"] = knn_errors(d, None, "rel")
    err = {k: np.linalg.norm(v - P, axis=1) for k, v in pred.items()}
    centre_err = np.linalg.norm(pos[tr].mean(0) - P, axis=1)

    # 1. error maps, one colour scale
    vmax = 40
    fig, axs = plt.subplots(2, 2, figsize=(12, 11.5), dpi=150, layout="constrained")
    for ax, k in zip(axs.flat, ["CNN abs", "CNN rel", "kNN abs", "kNN rel"]):
        scene(ax, d)
        ax.scatter(pos[tr, 0], pos[tr, 1], s=1.5, c="#c9d3df")
        sc = ax.scatter(P[:, 0], P[:, 1], c=np.minimum(err[k], vmax), s=14, cmap=SEQ, vmin=0, vmax=vmax,
                        edgecolors="none")
        ax.scatter(P[~los, 0], P[~los, 1], s=26, facecolors="none", edgecolors="#ec4647", lw=0.7)
        ax.set_title(f"{NAME[k]}\nmedian {np.median(err[k]):.1f} m, mean {err[k].mean():.1f} m, "
                     f"{(err[k] > vmax).sum()} spots above {vmax} m")
    cb = fig.colorbar(sc, ax=axs, shrink=0.6, extend="max", label="position error (m)")
    fig.suptitle("Error of every test spot (blocks_0000). Small grey dots: training spots. Red rings: blocked "
                 "(no line of sight) test spots. Star: drone.", fontsize=10, color=INK)
    fig.savefig(OUT / "1_error_maps.png", bbox_inches="tight"); plt.close(fig)

    # 2. arrows true -> predicted, zoomed per test block, best CNN (rel) vs best kNN (abs)
    bid = block_ids(P)
    blocks = sorted(set(bid.tolist()))
    pair = ["CNN rel", "kNN abs"]
    fig, axs = plt.subplots(len(blocks), 2, figsize=(11, 5.3 * len(blocks)), dpi=150)
    for i, b in enumerate(blocks):
        m = bid == b
        cx, cy = P[m].mean(0)
        for j, k in enumerate(pair):
            ax = axs[i, j]
            scene(ax, d)
            pr = pred[k][m]
            far = np.linalg.norm(pr - P[m], axis=1)
            for mm, c in [(los[m], "#257de0"), (~los[m], "#ec4647")]:
                ax.plot(np.stack([P[m][mm, 0], pr[mm, 0]]), np.stack([P[m][mm, 1], pr[mm, 1]]), color=c, lw=0.6, alpha=0.6)
            ax.scatter(P[m][:, 0], P[m][:, 1], s=9, c=INK, zorder=4)
            ax.scatter(pr[:, 0], pr[:, 1], s=9, facecolors="white", edgecolors=INK2, lw=0.6, zorder=5)
            x0, y0 = np.clip(cx - 42, -64, 64 - 84), np.clip(cy - 42, -64, 64 - 84)
            ax.set_xlim(x0, x0 + 84); ax.set_ylim(y0, y0 + 84)
            ax.set_title(f"{NAME[k]}, test block {b}\nmedian {np.median(far):.1f} m, "
                         f"{(far > 30).sum()} of {m.sum()} spots off by more than 30 m")
            if i == 0 and j == 0:
                ax.plot([], [], "o", color=INK, ms=3, label="true position")
                ax.plot([], [], "o", mfc="white", mec=INK2, ms=3, label="predicted position")
                ax.plot([], [], color="#257de0", label="line of sight")
                ax.plot([], [], color="#ec4647", label="blocked")
                ax.legend(loc="upper left", framealpha=0.9)
    fig.suptitle("True -> predicted position, zoomed on each held-out test block (lines leaving the frame are "
                 "predictions far away)", fontsize=10, color=INK, y=1.0)
    fig.tight_layout(); fig.savefig(OUT / "2_arrows_by_block.png", bbox_inches="tight"); plt.close(fig)

    # 3. LOS vs blocked distributions
    keys = ["CNN abs", "CNN rel", "kNN abs", "kNN rel"]
    fig, ax = plt.subplots(figsize=(11, 5), dpi=150)
    for gi, (gname, gm) in enumerate([("line of sight", los), ("blocked", ~los)]):
        for ki, k in enumerate(keys):
            x = gi * 5.5 + ki
            e = err[k][gm]
            bp = ax.boxplot([e], positions=[x], widths=0.7, whis=(10, 90), showfliers=False, patch_artist=True,
                            medianprops=dict(color=INK, lw=1.5))
            for p in bp["boxes"]:
                p.set_facecolor(COL[k]); p.set_alpha(0.85); p.set_edgecolor("white")
                if k.startswith("kNN"):
                    p.set_hatch("///")
            ax.text(x + 0.4, np.median(e), f" {np.median(e):.1f}", ha="left", va="center", fontsize=8, color=INK)
        ax.text(gi * 5.5 + 1.5, -9, f"{gname} ({gm.sum()} spots)", ha="center", fontsize=10, color=INK)
    ax.set_xticks([]); ax.set_ylim(-12, 95); ax.axhline(0, color=INK2, lw=0.6)
    ax.set_ylabel("position error (m)"); ax.grid(axis="y", alpha=0.6)
    for k in keys:
        ax.bar(0, 0, color=COL[k], hatch="///" if k.startswith("kNN") else None, edgecolor="white", label=NAME[k])
    ax.legend(loc="upper right", ncols=2)
    ax.set_title("Error by method, LOS vs blocked test spots. Box: 25-75 %, whiskers: 10-90 %, line and number: median (m)")
    fig.tight_layout(); fig.savefig(OUT / "3_los_vs_blocked.png", bbox_inches="tight"); plt.close(fig)

    # 4. improvement map: kNN error - CNN error, per timing
    fig, axs = plt.subplots(1, 2, figsize=(13, 6.6), dpi=150, layout="constrained")
    for ax, t in zip(axs, ["abs", "rel"]):
        diff = err[f"kNN {t}"] - err[f"CNN {t}"]
        scene(ax, d)
        ax.scatter(pos[tr, 0], pos[tr, 1], s=1.5, c="#e2e2e2")
        sc = ax.scatter(P[:, 0], P[:, 1], c=np.clip(diff, -40, 40), s=14, cmap=DIV, norm=TwoSlopeNorm(0, -40, 40),
                        edgecolors="none")
        ax.set_title(f"{'Absolute' if t == 'abs' else 'Relative'} timing\nCNN better on {(diff > 0).mean():.0%} of "
                     f"spots, by a median {np.median(diff):.1f} m")
    fig.colorbar(sc, ax=axs, shrink=0.8, extend="both", label="kNN error - CNN error (m): blue = CNN better, orange = kNN better")
    fig.savefig(OUT / "4_improvement_map.png", bbox_inches="tight"); plt.close(fig)

    # 5. error vs ground distance to the drone
    dist = np.linalg.norm(P, axis=1)
    edges = np.arange(0, 95, 10)
    mid = (edges[:-1] + edges[1:]) / 2
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.8), dpi=150, sharey=True)
    for ax, (gname, gm) in zip(axs, [("line of sight", los), ("blocked", ~los)]):
        cnt = [(gm & (dist >= a) & (dist < b)).sum() for a, b in zip(edges[:-1], edges[1:])]
        for k in keys:
            med = [np.median(err[k][gm & (dist >= a) & (dist < b)]) if (gm & (dist >= a) & (dist < b)).sum() >= 5 else np.nan
                   for a, b in zip(edges[:-1], edges[1:])]
            ax.plot(mid, med, LS[k], marker="o", ms=4, lw=2, color=COL[k], label=NAME[k])
        ax.set_title(f"{gname}: median error per 10 m ring around the drone")
        ax.set_xticks(mid, [f"{a}-{b} m\nn={c}" for a, b, c in zip(edges[:-1], edges[1:], cnt)], fontsize=7)
        ax.set_xlabel("ground distance from the drone (n = test spots in the ring; rings with under 5 spots not drawn)"); ax.grid(alpha=0.6)
    axs[0].set_ylabel("median position error (m)"); axs[0].legend(loc="upper left")
    fig.tight_layout(); fig.savefig(OUT / "5_error_vs_distance.png", bbox_inches="tight"); plt.close(fig)

    # 6. CDFs
    fig, axs = plt.subplots(1, 3, figsize=(16, 4.8), dpi=150, sharey=True)
    for ax, (gname, gm) in zip(axs, [("all test spots", np.ones_like(los)), ("line of sight", los), ("blocked", ~los)]):
        for k in keys:
            e = np.sort(err[k][gm])
            ax.plot(e, np.arange(1, len(e) + 1) / len(e), LS[k], lw=2, color=COL[k], label=f"{NAME[k]}: median {np.median(e):.1f} m")
        e = np.sort(centre_err[gm])
        ax.plot(e, np.arange(1, len(e) + 1) / len(e), ":", lw=1.5, color=INK2, label=f"guess the map centre: {np.median(e):.0f} m")
        ax.axhline(0.5, color=INK2, lw=0.5)
        ax.set_title(f"{gname} ({gm.sum()} spots)"); ax.set_xlabel("position error (m)")
        ax.set_xlim(0, 80); ax.grid(alpha=0.6); ax.legend(loc="lower right", fontsize=7)
    axs[0].set_ylabel("share of test spots with a smaller error")
    fig.tight_layout(); fig.savefig(OUT / "6_cdf.png", bbox_inches="tight"); plt.close(fig)
    print(f"figures in {OUT}")


if __name__ == "__main__":
    main()
