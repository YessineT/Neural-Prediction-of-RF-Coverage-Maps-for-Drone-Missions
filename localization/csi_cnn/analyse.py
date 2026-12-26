"""
Compare the ADP CNN runs with the kNN baseline on the same test area, split into LOS and blocked spots.

    python analyse.py                       # runs/adp_abs and runs/adp_rel
    python analyse.py --runs adp_abs adp_rel --out results

The kNN numbers are recomputed here with knn_baseline.py's own functions and its best settings
(ADP feature; k=3 with absolute timing, k=1 with relative timing), so both methods see identical test spots and
identical noise. Writes to <out>/: summary.json, summary.md, cdf.png, error_maps.png, predictions.png, training.png.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from data import LOC
from knn_baseline import add_noise, align, features, first_arrival, knn_predict

HERE = Path(__file__).resolve().parent
KNN_K = {"abs": 3, "rel": 1}


def knn_errors(d, snr, timing, seed=0):
    csi_all = d["csi"][:, 0]
    pos = d["positions"][:, :2].astype(np.float64)
    tr, te = d["split"] == "train", d["split"] == "test"
    cfg = json.loads(str(d["config"]))
    csi = add_noise(csi_all, snr, np.random.default_rng(seed))
    if timing == "rel":
        c = align(csi, first_arrival(csi))[..., 0:20]
    else:
        peak = (np.abs(csi[tr]) ** 2).sum(1).argmax(1)
        c = csi[..., max(0, int(np.quantile(peak, 0.01)) - 3):min(csi.shape[-1], int(np.quantile(peak, 0.99)) + 10)]
    f = features(c, "adp", cfg["rows"], cfg["cols"])
    k = KNN_K[timing]
    pred = knn_predict(f[tr], pos[tr], f[te], [k])[k]
    return pred


def stats(e):
    return dict(n=int(len(e)), median=float(np.median(e)), mean=float(e.mean()), p90=float(np.percentile(e, 90)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", default=["adp_abs", "adp_rel"])
    ap.add_argument("--file", default="csi_dataset/blocks_0000.npz")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    out = HERE / args.out
    out.mkdir(parents=True, exist_ok=True)

    d = np.load(LOC / args.file)
    pos = d["positions"][:, :2].astype(np.float64)
    los_all = d["los"][:, 0]
    split = d["split"]
    tr, te = split == "train", split == "test"
    test = np.where(te)[0]
    los = los_all[test]
    scene = str(d["scene_name"])

    methods = {}   # label -> {snr -> predictions (n_test, 2)}
    labels = {}
    for r in args.runs:
        m = json.loads((HERE / "runs" / r / "metrics.json").read_text())
        p = np.load(HERE / "runs" / r / "pred_ensemble.npz")
        assert (p["idx"] == test).all()
        t = m["config"]["data"]["timing"]
        lab = f"CNN, {'absolute' if t == 'abs' else 'relative'} timing"
        methods[lab] = {k[4:]: p[k] for k in p.files if k.startswith("snr_")}
        labels[lab] = (r, t, m)
    for t in ["abs", "rel"]:
        lab = f"kNN (ADP, k={KNN_K[t]}), {'absolute' if t == 'abs' else 'relative'} timing"
        methods[lab] = {"none": knn_errors(d, None, t), "20": knn_errors(d, 20.0, t)}
    centre = np.repeat(pos[tr].mean(0)[None], len(test), 0)
    methods["guess the map centre"] = {"none": centre, "20": centre}

    err = {lab: {s: np.linalg.norm(p - pos[test], axis=1) for s, p in v.items()} for lab, v in methods.items()}
    summary = dict(scene=scene, n_test=int(len(test)), n_los=int(los.sum()), n_blocked=int((~los).sum()), methods={})
    lines = [f"Test area of {scene}: {len(test)} spots ({los.sum()} LOS, {(~los).sum()} blocked). Errors in metres.", "",
             "| Method | SNR | median | mean | p90 | LOS median | LOS mean | blocked median | blocked mean |",
             "|---|---|---|---|---|---|---|---|---|"]
    for lab, es in err.items():
        summary["methods"][lab] = {}
        for s, e in es.items():
            a, l, b = stats(e), stats(e[los]), stats(e[~los])
            summary["methods"][lab][s] = dict(all=a, los=l, blocked=b)
            lines.append(f"| {lab} | {'none' if s == 'none' else s + ' dB'} | {a['median']:.1f} | {a['mean']:.1f} | "
                         f"{a['p90']:.1f} | {l['median']:.1f} | {l['mean']:.1f} | {b['median']:.1f} | {b['mean']:.1f} |")
    lines += ["", "Per seed (CNN, no noise):", "", "| Run | seed | best epoch | val mean | test median | test mean |", "|---|---|---|---|---|---|"]
    for lab, (r, t, m) in labels.items():
        for s, v in m["seeds"].items():
            tt = v["test"]["none"]["all"]
            lines.append(f"| {r} | {s} | {v['best_epoch']} | {v['val_mean']:.1f} | {tt['median']:.1f} | {tt['mean']:.1f} |")
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    col = {}
    palette = ["tab:blue", "tab:orange", "tab:green", "tab:red"]
    for i, lab in enumerate(err):
        col[lab] = "gray" if lab.startswith("guess") else palette[i % 4]

    # 1. CDFs: all / LOS / blocked, noise free
    fig, axs = plt.subplots(1, 3, figsize=(17, 5), dpi=150, sharey=True)
    for ax, (name, mask) in zip(axs, [("all test spots", np.ones_like(los)), ("line of sight", los), ("blocked (no line of sight)", ~los)]):
        for lab, es in err.items():
            e = np.sort(es["none"][mask])
            ls = ":" if lab.startswith("guess") else ("-" if lab.startswith("CNN") else "--")
            ax.plot(e, np.arange(1, len(e) + 1) / len(e), ls, color=col[lab], label=f"{lab}: median {np.median(e):.1f} m")
        ax.set_title(f"{name} ({mask.sum()} spots), no noise"); ax.set_xlabel("position error (m)")
        ax.grid(alpha=0.3); ax.set_xlim(0, 80); ax.legend(fontsize=7, loc="lower right")
    axs[0].set_ylabel("share of test spots with a smaller error")
    fig.tight_layout(); fig.savefig(out / "cdf.png", bbox_inches="tight"); plt.close(fig)

    # 2. error maps: best CNN vs best kNN (absolute timing)
    pick = [l for l in err if l.startswith("CNN") and "absolute" in l][:1] + [l for l in err if l.startswith("kNN") and "absolute" in l][:1]
    vmax = max(np.percentile(err[l]["none"], 95) for l in pick)
    fig, axs = plt.subplots(1, len(pick), figsize=(7 * len(pick), 6), dpi=150)
    for ax, lab in zip(np.atleast_1d(axs), pick):
        e = err[lab]["none"]
        ax.imshow(d["heights"], origin="lower", extent=[-64, 64, -64, 64], cmap="Greys", vmin=0)
        ax.scatter(pos[tr, 0], pos[tr, 1], s=2, c="lightsteelblue", label="training spots")
        sc = ax.scatter(pos[test, 0], pos[test, 1], c=e, s=10, cmap="inferno_r", vmin=0, vmax=vmax)
        ax.scatter(pos[test][~los, 0], pos[test][~los, 1], s=18, facecolors="none", edgecolors="tab:cyan", lw=0.6, label="test, blocked")
        ax.scatter([0], [0], marker="*", s=200, c="gold", edgecolors="k", zorder=5, label="drone")
        fig.colorbar(sc, ax=ax, label="position error (m)")
        ax.set_title(f"{lab}: median {np.median(e):.1f} m", fontsize=9)
        ax.set_xlim(-64, 64); ax.set_ylim(-64, 64); ax.legend(fontsize=7, loc="upper left")
    fig.tight_layout(); fig.savefig(out / "error_maps.png", bbox_inches="tight"); plt.close(fig)

    # 3. predicted vs true positions (arrows), best CNN and best kNN
    fig, axs = plt.subplots(1, len(pick), figsize=(7 * len(pick), 6.5), dpi=150)
    for ax, lab in zip(np.atleast_1d(axs), pick):
        p = methods[lab]["none"]
        ax.imshow(d["heights"], origin="lower", extent=[-64, 64, -64, 64], cmap="Greys", vmin=0)
        for m_, c_ in [(los, "tab:green"), (~los, "tab:red")]:
            ax.quiver(pos[test][m_, 0], pos[test][m_, 1], p[m_, 0] - pos[test][m_, 0], p[m_, 1] - pos[test][m_, 1],
                      angles="xy", scale_units="xy", scale=1, width=0.002, color=c_, alpha=0.7)
        ax.plot([], [], color="tab:green", label="LOS: true -> predicted"); ax.plot([], [], color="tab:red", label="blocked: true -> predicted")
        ax.scatter([0], [0], marker="*", s=200, c="gold", edgecolors="k", zorder=5)
        ax.set_xlim(-64, 64); ax.set_ylim(-64, 64); ax.set_title(lab, fontsize=9); ax.legend(fontsize=7, loc="upper left")
    fig.tight_layout(); fig.savefig(out / "predictions.png", bbox_inches="tight"); plt.close(fig)

    # 4. training curves
    fig, axs = plt.subplots(1, len(labels), figsize=(7 * len(labels), 4.5), dpi=150, squeeze=False)
    for ax, (lab, (r, t, m)) in zip(axs[0], labels.items()):
        for s in m["seeds"]:
            h = np.loadtxt(HERE / "runs" / r / f"seed{s}" / "history.csv", delimiter=",", skiprows=1)
            ax.plot(h[:, 0], h[:, 1], color=f"C{int(s)}", alpha=0.5, label=f"seed {s} train (noise augmented)")
            ax.plot(h[:, 0], h[:, 2], "--", color=f"C{int(s)}", label=f"seed {s} validation area, mean")
        ax.set_ylim(0, 30); ax.set_xlabel("epoch"); ax.set_ylabel("mean error (m)"); ax.set_title(lab)
        ax.grid(alpha=0.3); ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(out / "training.png", bbox_inches="tight"); plt.close(fig)
    print(f"results in {out}")


if __name__ == "__main__":
    main()
