"""
Classical kNN fingerprinting baseline for Level 1 localization (fixed map, fixed drone).

Training spots give a fingerprint (a feature vector computed from their CSI) together with their known position.
A test spot is located by finding the k training fingerprints most similar to its own and averaging their
positions. The train / test split is the area split stored in the dataset (make_csi_dataset.spatial_split):
whole 32 m blocks are held out, so no test spot has a near-identical training neighbour.

Features (each computed on a common tap window):
    mag      |CSI| over antenna ports x taps, scaled to unit norm per sample (shape only, no received power)
    mag_db   20 log10 |CSI| clipped to 60 dB below the strongest training value (keeps the received power)
    adp      angle-delay power: 2D FFT over the 4 x 4 array (per polarisation), power summed over the two
             polarisations, unit norm per sample (beam directions x delay)
Timing:
    abs      taps as stored: absolute delays, the tap index carries the time of flight (needs a synced clock)
    rel      every sample shifted so that its first arrival sits at the same tap (no clock sync needed)
Noise: none, or white Gaussian noise at a given SNR per sample (same rule as channel_charting.load_csi --snr).

Usage (from this folder):
    python knn_baseline.py csi_dataset/blocks_0000.npz
    python knn_baseline.py csi_dataset/blocks_0000.npz --snr 20 --k 1 3 5 10
Writes results/knn_<scene>/results.json, results.csv and cdf.png.
"""

import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent


def add_noise(csi, snr_db, rng):
    if snr_db is None:
        return csi
    var = (np.abs(csi) ** 2).mean(tuple(range(1, csi.ndim)), keepdims=True) / 10 ** (snr_db / 10)
    return csi + np.sqrt(var / 2) * (rng.standard_normal(csi.shape) + 1j * rng.standard_normal(csi.shape))


def first_arrival(csi, rel_db=-20.0):
    """Index of the first tap whose power (summed over ports) is within rel_db of the sample's peak."""
    p = (np.abs(csi) ** 2).sum(1)                                   # (N, T)
    return (p >= p.max(1, keepdims=True) * 10 ** (rel_db / 10)).argmax(1)


def align(csi, first, lead=3):
    """Shift every sample so that its first arrival lands on tap `lead` (zeros shifted in, nothing wraps)."""
    n, m, t = csi.shape
    out = np.zeros_like(csi)
    for i in range(n):
        s = int(first[i]) - lead
        if s >= 0:
            out[i, :, :t - s] = csi[i, :, s:]
        else:
            out[i, :, -s:] = csi[i, :, :t + s]
    return out


def adp(csi, rows, cols):
    """Angle-delay power: FFT over the array rows and columns, for each polarisation, powers summed."""
    n, m, t = csi.shape
    npol = m // (rows * cols)
    h = csi.reshape(n, npol, rows, cols, t)
    a = np.fft.fft2(h, axes=(2, 3), norm="ortho")
    return (np.abs(a) ** 2).sum(1).reshape(n, rows * cols, t)


def unit(x):
    x = x.reshape(len(x), -1)
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-30)


def features(csi, kind, rows, cols, db_floor=None):
    if kind == "mag":
        return unit(np.abs(csi))
    if kind == "mag_db":
        return np.maximum(20 * np.log10(np.abs(csi) + 1e-30), db_floor).reshape(len(csi), -1)
    if kind == "adp":
        return unit(adp(csi, rows, cols))
    raise ValueError(kind)


def knn_predict(f_train, p_train, f_test, k, chunk=512):
    """Mean position of the k nearest training fingerprints (Euclidean), for every k in the list k."""
    sq = (f_train ** 2).sum(1)
    order = []
    for s in range(0, len(f_test), chunk):
        q = f_test[s:s + chunk]
        d = sq[None, :] - 2 * q @ f_train.T                         # + |q|^2, same for all training spots
        order.append(np.argsort(d, axis=1)[:, :max(k)])
    order = np.concatenate(order)
    return {kk: p_train[order[:, :kk]].mean(1) for kk in k}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csi_file")
    ap.add_argument("--out", default=None, help="result folder (default results/knn_<scene>)")
    ap.add_argument("--k", type=int, nargs="+", default=[1, 3, 5, 10, 20])
    ap.add_argument("--features", nargs="+", default=["mag", "mag_db", "adp"])
    ap.add_argument("--snr", type=float, nargs="+", default=[None, 20.0],
                    help="SNR values in dB to test (default: noise free and 20 dB)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    args.snr = [None if s is None else float(s) for s in args.snr]

    d = np.load(args.csi_file)
    if "split" not in d.files:
        raise SystemExit("no 'split' in the dataset: regenerate it with make_csi_dataset.py")
    cfg = json.loads(str(d["config"]))
    rows, cols = cfg["rows"], cfg["cols"]
    csi_all = d["csi"][:, 0]                                        # (N, M, T), first drone (Level 1 has one)
    pos = d["positions"][:, :2].astype(np.float64)
    los = d["los"][:, 0]
    split = d["split"]
    tr, te = split == "train", split == "test"
    scene = str(d["scene_name"])
    out = Path(args.out) if args.out else ROOT / "results" / f"knn_{scene}"
    out.mkdir(parents=True, exist_ok=True)
    print(f"{scene}: {tr.sum()} training spots, {te.sum()} test spots ({los[te].mean():.0%} LOS)")

    rows_out, best_err = [], {}
    for snr in args.snr:
        csi = add_noise(csi_all, snr, np.random.default_rng(args.seed))
        for timing in ["abs", "rel"]:
            if timing == "rel":
                c = align(csi, first_arrival(csi))
                start, stop = 0, 20                                 # 20 taps = 120 m of path after the first one
            else:
                c = csi
                peak = (np.abs(c[tr]) ** 2).sum(1).argmax(1)        # window chosen on training spots only
                start = max(0, int(np.quantile(peak, 0.01)) - 3)
                stop = min(c.shape[-1], int(np.quantile(peak, 0.99)) + 10)
            c = c[..., start:stop]
            for kind in args.features:
                floor = None
                if kind == "mag_db":
                    floor = 20 * np.log10(np.abs(c[tr]).max()) - 60
                f = features(c, kind, rows, cols, floor)
                pred = knn_predict(f[tr], pos[tr], f[te], args.k)
                for kk, pr in pred.items():
                    err = np.linalg.norm(pr - pos[te], axis=1)
                    r = dict(snr="none" if snr is None else snr, timing=timing, feature=kind, k=kk,
                             mean=float(err.mean()), median=float(np.median(err)), p90=float(np.percentile(err, 90)),
                             mean_los=float(err[los[te]].mean()), mean_nlos=float(err[~los[te]].mean()),
                             median_los=float(np.median(err[los[te]])), median_nlos=float(np.median(err[~los[te]])))
                    rows_out.append(r)
                    key = (r["snr"], timing)
                    if key not in best_err or r["mean"] < best_err[key][0]["mean"]:
                        best_err[key] = (r, err)
                    print(f"  snr={r['snr']!s:>4} timing={timing} {kind:6s} k={kk:2d}: mean {r['mean']:5.1f} m, "
                          f"median {r['median']:5.1f} m, LOS {r['mean_los']:5.1f} m, NLOS {r['mean_nlos']:5.1f} m",
                          flush=True)

    # reference: guess the centre of the training area for every test spot
    ref = np.linalg.norm(pos[tr].mean(0) - pos[te], axis=1)
    summary = dict(scene=scene, n_train=int(tr.sum()), n_test=int(te.sum()), test_los=float(los[te].mean()),
                   guess_centre_mean=float(ref.mean()), guess_centre_median=float(np.median(ref)),
                   best={f"snr={k[0]} timing={k[1]}": v[0] for k, v in best_err.items()}, all=rows_out)
    (out / "results.json").write_text(json.dumps(summary, indent=1))
    keys = list(rows_out[0])
    (out / "results.csv").write_text("\n".join([",".join(keys)] + [",".join(str(r[k]) for k in keys) for r in rows_out]))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 2, figsize=(13, 5), dpi=150)
    styles = {"abs": "-", "rel": "--"}
    for (snr, timing), (r, err) in best_err.items():
        lab = f"{'no noise' if snr == 'none' else f'SNR {snr:.0f} dB'}, {'absolute' if timing == 'abs' else 'relative'} timing " \
              f"({r['feature']}, k={r['k']}): median {r['median']:.1f} m"
        e = np.sort(err)
        axs[0].plot(e, np.arange(1, len(e) + 1) / len(e), styles[timing], label=lab,
                    color="tab:blue" if snr == "none" else "tab:orange")
    e = np.sort(ref)
    axs[0].plot(e, np.arange(1, len(e) + 1) / len(e), ":", color="gray", label=f"guess the map centre: median {np.median(ref):.0f} m")
    axs[0].set_xlabel("position error (m)"); axs[0].set_ylabel("share of test spots with a smaller error")
    axs[0].set_title(f"kNN fingerprinting, {scene}: error CDF (best setting of each case)")
    axs[0].grid(alpha=0.3); axs[0].legend(fontsize=7, loc="lower right"); axs[0].set_xlim(0, None)

    # error map of the best noise-free absolute-timing case and the best noise-free relative case
    key = ("none", "rel") if ("none", "rel") in best_err else next(iter(best_err))
    r, err = best_err[key]
    ax = axs[1]
    ax.imshow(d["heights"], origin="lower", extent=[-64, 64, -64, 64], cmap="Greys", vmin=0)
    ax.scatter(pos[tr, 0], pos[tr, 1], s=2, c="lightsteelblue", label="training spots")
    sc = ax.scatter(pos[te, 0], pos[te, 1], c=err, s=10, cmap="inferno_r", vmin=0, vmax=np.percentile(err, 95))
    ax.scatter(pos[te][~los[te], 0], pos[te][~los[te], 1], s=18, facecolors="none", edgecolors="tab:cyan", lw=0.6,
               label="test, no line of sight")
    fig.colorbar(sc, ax=ax, label="position error (m)")
    ax.scatter([0], [0], marker="*", s=200, c="gold", edgecolors="k", zorder=5, label="drone")
    ax.set_xlim(-64, 64); ax.set_ylim(-64, 64); ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)")
    ax.set_title(f"error per test spot (no noise, {'relative' if key[1] == 'rel' else 'absolute'} timing, "
                 f"{r['feature']}, k={r['k']})", fontsize=9)
    ax.legend(fontsize=7, loc="upper left")
    fig.tight_layout()
    fig.savefig(out / "cdf.png", bbox_inches="tight")
    print(f"guess the centre of the map: mean {ref.mean():.1f} m, median {np.median(ref):.1f} m")
    print(f"results in {out}")


if __name__ == "__main__":
    main()
