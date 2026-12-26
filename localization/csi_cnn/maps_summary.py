"""
Level 1 repeated on several maps (one dataset, one kNN, one CNN per map): per-map table and mean +/- std across maps.

    python maps_summary.py blocks_0000 blocks_0001 grid_0000 downtown_0000 downtown_0001

Needs csi_dataset/<scene>.npz and the CNN runs (runs/<scene>_adp_abs, runs/<scene>_adp_rel; for blocks_0000 also
runs/adp_abs, runs/adp_rel). kNN is recomputed with the settings tuned on blocks_0000 (ADP; k=3 absolute, k=1
relative timing), not re-tuned on each map's test area. Writes results/maps/: summary.md, summary.json,
per_map.png, cdf_pooled.png, error_maps.png.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from analyse import knn_errors
from data import LOC
from visualise import COL, LS, NAME, SEQ, INK, INK2, scene

HERE = Path(__file__).resolve().parent
KEYS = ["CNN abs", "CNN rel", "kNN abs", "kNN rel"]


def run_dir(s, t):
    p = HERE / "runs" / f"{s}_adp_{t}"
    return p if p.exists() else HERE / "runs" / f"adp_{t}"


def stats(e):
    return dict(median=float(np.median(e)), mean=float(e.mean()), p90=float(np.percentile(e, 90)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("scenes", nargs="+")
    ap.add_argument("--variant", help="also show the CNN runs runs/<scene>_<variant> (e.g. adp_rel_power_reg)")
    ap.add_argument("--out", default="maps", help="folder under results/")
    args = ap.parse_args()
    global KEYS
    if args.variant:
        k = "CNN var"
        KEYS = [k] + KEYS
        COL[k], LS[k], NAME[k] = "#6a4ce2", "-", f"CNN {args.variant.replace('adp_', '')}"
    out = HERE / "results" / args.out
    out.mkdir(parents=True, exist_ok=True)

    maps = {}
    for s in args.scenes:
        d = np.load(LOC / "csi_dataset" / f"{s}.npz")
        pos = d["positions"][:, :2].astype(np.float64)
        te = d["split"] == "test"
        test = np.where(te)[0]
        pred = {}
        for t in ["abs", "rel"]:
            z = np.load(run_dir(s, t) / "pred_ensemble.npz")
            assert (z["idx"] == test).all(), s
            pred[f"CNN {t}"] = z["snr_none"]
            pred[f"kNN {t}"] = knn_errors(d, None, t)
        if args.variant:
            z = np.load(HERE / "runs" / f"{s}_{args.variant}" / "pred_ensemble.npz")
            assert (z["idx"] == test).all(), s
            pred["CNN var"] = z["snr_none"]
        P = pos[test]
        los = d["los"][:, 0][test]
        maps[s] = dict(d=d, pos=pos, tr=d["split"] == "train", P=P, los=los, pred=pred,
                       err={k: np.linalg.norm(v - P, axis=1) for k, v in pred.items()},
                       centre=np.linalg.norm(pos[d["split"] == "train"].mean(0) - P, axis=1))
        print(f"{s}: {len(test)} test spots, {los.mean():.0%} LOS", flush=True)

    # table
    res = {s: {k: dict(all=stats(m["err"][k]), los=stats(m["err"][k][m["los"]]),
                       blocked=stats(m["err"][k][~m["los"]]) if (~m["los"]).sum() >= 5 else None)
               for k in KEYS} for s, m in maps.items()}
    lines = ["Level 1 repeated on each map (own dataset, own split, own models). Test spots, no noise, errors in metres.",
             "", "| Map | test spots | LOS | " + " | ".join(f"{NAME[k]} median / mean" for k in KEYS) + " |",
             "|---|---|---|" + "---|" * len(KEYS)]
    for s, m in maps.items():
        lines.append(f"| {s} | {len(m['P'])} | {m['los'].mean():.0%} | " +
                     " | ".join(f"{res[s][k]['all']['median']:.1f} / {res[s][k]['all']['mean']:.1f}" for k in KEYS) + " |")
    agg = {}
    for k in KEYS:
        agg[k] = {}
        for part in ["all", "los", "blocked"]:
            for q in ["median", "mean", "p90"]:
                v = [res[s][k][part][q] for s in maps if res[s][k][part] is not None]
                agg[k][f"{part}_{q}"] = (float(np.mean(v)), float(np.std(v)), len(v))
    lines += ["", f"Across the {len(maps)} maps: mean ± std of the per-map numbers.", "",
              "| Method | median | mean | p90 | LOS median | blocked median |", "|---|---|---|---|---|---|"]
    for k in KEYS:
        a = agg[k]
        f = lambda key: f"{a[key][0]:.1f} ± {a[key][1]:.1f}"
        lines.append(f"| {NAME[k]} | {f('all_median')} | {f('all_mean')} | {f('all_p90')} | {f('los_median')} | "
                     f"{f('blocked_median')} (n={a['blocked_median'][2]} maps) |")
    wins = {t: sum(res[s][f'CNN {t}']['all']['median'] < res[s][f'kNN {t}']['all']['median'] for s in maps) for t in ["abs", "rel"]}
    lines += ["", f"CNN median below kNN median on {wins['abs']}/{len(maps)} maps (absolute timing) and "
              f"{wins['rel']}/{len(maps)} maps (relative timing)."]
    if args.variant:
        vw = sum(res[s]["CNN var"]["all"]["median"] < res[s]["CNN rel"]["all"]["median"] for s in maps)
        lines.append(f"{NAME['CNN var']} median below the original CNN (relative timing) on {vw}/{len(maps)} maps.")
    (out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out / "summary.json").write_text(json.dumps(dict(per_map=res, across_maps=agg, wins=wins), indent=1))
    print("\n".join(lines))

    # per-map grouped medians, all / LOS / blocked
    names = list(maps)
    fig, axs = plt.subplots(1, 3, figsize=(17, 5), dpi=150, sharey=True)
    w = 0.8 / len(KEYS)
    for ax, part in zip(axs, ["all", "los", "blocked"]):
        for i, k in enumerate(KEYS):
            vals = [res[s][k][part]["median"] if res[s][k][part] else np.nan for s in names]
            x = np.arange(len(names)) + (i - (len(KEYS) - 1) / 2) * w
            ax.bar(x, vals, w * 0.9, color=COL[k], hatch="///" if k.startswith("kNN") else None, edgecolor="white",
                   label=NAME[k])
        ax.set_xticks(np.arange(len(names)), [f"{s}\n{maps[s]['los'].mean():.0%} LOS" for s in names], fontsize=7,
                      rotation=35, ha="right", rotation_mode="anchor")
        nb = {s: int((~maps[s]["los"]).sum()) for s in names}
        ax.set_title({"all": "all test spots", "los": "line of sight",
                      "blocked": "blocked (maps with 5+ blocked test spots)"}[part])
        ax.grid(axis="y", alpha=0.6)
    axs[0].set_ylabel("median position error (m)"); axs[0].legend(loc="upper left", fontsize=7)
    fig.tight_layout(); fig.savefig(out / "per_map.png", bbox_inches="tight"); plt.close(fig)

    # pooled CDF (every test spot of every map)
    fig, axs = plt.subplots(1, 3, figsize=(16, 4.8), dpi=150, sharey=True)
    for ax, part in zip(axs, ["all", "los", "blocked"]):
        for k in KEYS:
            e = np.concatenate([m["err"][k][{"all": np.ones_like(m["los"]), "los": m["los"], "blocked": ~m["los"]}[part]]
                                for m in maps.values()])
            e = np.sort(e)
            ax.plot(e, np.arange(1, len(e) + 1) / len(e), LS[k], lw=2, color=COL[k], label=f"{NAME[k]}: median {np.median(e):.1f} m")
        ax.set_title(f"{part if part != 'los' else 'line of sight'}: {len(e)} test spots pooled over {len(maps)} maps")
        ax.set_xlabel("position error (m)"); ax.set_xlim(0, 80); ax.grid(alpha=0.6); ax.legend(loc="lower right", fontsize=7)
    axs[0].set_ylabel("share of test spots with a smaller error")
    fig.tight_layout(); fig.savefig(out / "cdf_pooled.png", bbox_inches="tight"); plt.close(fig)

    # error maps: one row per map, CNN rel | CNN abs | kNN abs
    cols = (["CNN var"] if args.variant else []) + ["CNN rel", "kNN abs"] if args.variant else ["CNN rel", "CNN abs", "kNN abs"]
    fig, axs = plt.subplots(len(names), 3, figsize=(15, 5 * len(names)), dpi=110, layout="constrained", squeeze=False)
    for r, s in enumerate(names):
        m = maps[s]
        for c, k in enumerate(cols):
            ax = axs[r, c]
            scene(ax, m["d"])
            ax.scatter(m["pos"][m["tr"], 0], m["pos"][m["tr"], 1], s=1, c="#c9d3df")
            sc = ax.scatter(m["P"][:, 0], m["P"][:, 1], c=np.minimum(m["err"][k], 40), s=9, cmap=SEQ, vmin=0, vmax=40)
            ax.scatter(m["P"][~m["los"], 0], m["P"][~m["los"], 1], s=18, facecolors="none", edgecolors="#ec4647", lw=0.6)
            e = m["err"][k]
            ax.set_title(f"{s}, {NAME[k]}\nmedian {np.median(e):.1f} m, mean {e.mean():.1f} m, {(e > 40).sum()} spots > 40 m", fontsize=9)
    fig.colorbar(sc, ax=axs, shrink=0.3, extend="max", label="position error (m); red rings: blocked test spots")
    fig.savefig(out / "error_maps.png", bbox_inches="tight"); plt.close(fig)
    print(f"figures in {out}")


if __name__ == "__main__":
    main()
