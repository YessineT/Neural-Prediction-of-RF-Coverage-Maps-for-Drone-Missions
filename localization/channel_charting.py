"""
Dissimilarity-metric channel charting on the simulated CSI (localization Level 1).

PyTorch port of the DICHASUS tutorial
https://dichasus.inue.uni-stuttgart.de/tutorials/tutorial/dissimilarity-metric-channelcharting/
(code CC0), run on the output of make_csi_dataset.py: one fixed map, one (or a few) fixed drone arrays,
many ground source positions.

Pipeline (same steps and defaults as the tutorial):
    1. CSI in the tutorial layout (N, B arrays, M antennas, T taps), one common tap window for every sample
       (so the tap index keeps the time of flight, like the tutorial's fixed window 507:520).
    2. ADP dissimilarity: sum over arrays and taps of 1 - |h_i^H h_j|^2 / (|h_i|^2 |h_j|^2).
    3. Geodesic dissimilarity: K nearest neighbour graph on the ADP dissimilarity (K = 20), Dijkstra.
       The tutorial also fuses a timestamp dissimilarity; a static grid of positions has no time stamps,
       so it is left out here (ADP + geodesic only).
    4. Baseline chart: Isomap (classical MDS on the geodesic dissimilarity).
    5. Siamese network: forward charting function (antenna pair sample correlations per tap ->
       dense 1024, 512, 256, 128, 64 with batch norm -> 2-D), trained on random pairs with the tutorial's
       normalised stress loss, 8 sessions with growing batch size and falling learning rate.
    6. Evaluation (ground truth used only here): continuity, trustworthiness and Kruskal stress on a random
       fifth of the points, mean error after the best affine transform, error CDF, LOS / non-LOS split.

Usage:
    python channel_charting.py csi_dataset/blocks_0000.npz
    python channel_charting.py csi_dataset/blocks_0000.npz --snr 20 --out results/blocks_0000_snr20
    python channel_charting.py csi_dataset/blocks_0000.npz --samples-per-session 30000   # quick run
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from scipy.sparse.csgraph import shortest_path
from scipy.spatial.distance import cdist as distance_matrix
from sklearn.manifold import trustworthiness
from sklearn.neighbors import NearestNeighbors, kneighbors_graph


# ---------------------------------------------------------------- data
def load_csi(path, arrays=None, taps=None, snr_db=None, tx_dbm=None, min_gain_db=-120.0, seed=0):
    """CSI (N, B, M, T) cut to one common tap window. taps = (start, stop) indices into the stored taps;
    default: the window from 3 taps before the earliest to 4 taps after the latest strongest tap (1st to 99th
    percentile). Positions whose path gain (best array) is below min_gain_db are dropped: in deep shadow the
    ray tracer still finds a few very weak diffracted paths that a real receiver could not detect.
    Noise (white Gaussian, optional):
        snr_db   every sample at this SNR (relative to its own power)
        tx_dbm   physical: transmit power in dBm, noise -174 dBm/Hz + 10 log10(bandwidth) + 7 dB noise figure,
                 so far and shadowed sources are noisier (like real measurements)"""
    d = np.load(path)
    csi, los, gain = d["csi"], d["los"], d["path_gain_db"]
    if arrays is not None:
        csi, los, gain = csi[:, arrays], los[:, arrays], gain[:, arrays]
    keep = gain.max(1) >= min_gain_db
    csi, los, pos = csi[keep], los[keep], d["positions"][keep, :2]
    split = d["split"][keep] if "split" in d.files else np.full(len(pos), "train")   # area split (make_csi_dataset)
    power = (np.abs(csi) ** 2).sum((1, 2))                     # (N, T)
    if taps is None:
        peak = power.argmax(1)
        start = max(0, int(np.quantile(peak, 0.01)) - 3)
        stop = min(csi.shape[-1], int(np.quantile(peak, 0.99)) + 5)
    else:
        start, stop = taps
    csi = csi[..., start:stop]
    rng = np.random.default_rng(seed)
    if snr_db is not None:
        noise_var = (np.abs(csi) ** 2).mean((1, 2, 3), keepdims=True) / 10 ** (snr_db / 10)
    elif tx_dbm is not None:
        bw = json.loads(str(d["config"]))["bandwidth"]
        noise_var = 10 ** ((-174 + 10 * np.log10(bw) + 7 - tx_dbm) / 10)   # relative to unit transmit power
    else:
        noise_var = 0.0
    if np.any(noise_var):
        sigma = np.sqrt(noise_var / 2)
        csi = csi + sigma * (rng.standard_normal(csi.shape) + 1j * rng.standard_normal(csi.shape))
    return dict(csi=csi.astype(np.complex64), pos=pos.astype(np.float64), los=los.any(1),
                drone_pos=d["drone_pos"], heights=d["heights"], tap_window=(start, stop),
                scene=str(d["scene_name"]), n_dropped=int((~keep).sum()), split=split)


# ---------------------------------------------------------------- dissimilarities
def adp_dissimilarity(csi, device, chunk=512):
    """ADP dissimilarity matrix (N, N): sum over arrays b and taps t of 1 - |<h_i, h_j>|^2 / (|h_i|^2 |h_j|^2),
    h = the M antenna vector of array b at tap t. Taps without energy count as fully dissimilar, like 0/0
    would in the tutorial."""
    h = torch.as_tensor(csi, device=device).permute(1, 3, 0, 2).contiguous()      # (B, T, N, M)
    pw = (h.abs() ** 2).sum(-1)                                                    # (B, T, N)
    n = h.shape[2]
    out = torch.zeros(n, n, device=device)
    for s in range(0, n, chunk):
        e = min(n, s + chunk)
        dots = torch.einsum("btim,btjm->btij", h[:, :, s:e].conj(), h).abs() ** 2  # (B, T, c, N)
        norm = pw[:, :, s:e, None] * pw[:, :, None, :]
        out[s:e] = (1 - dots / norm.clamp_min(1e-30)).clamp_min(0).sum((0, 1))
    out = 0.5 * (out + out.T)
    out.fill_diagonal_(0)
    return out.cpu().numpy()


def geodesic_dissimilarity(d, k):
    nbrs = NearestNeighbors(n_neighbors=k, metric="precomputed", n_jobs=-1).fit(d)
    g = kneighbors_graph(nbrs, k, metric="precomputed", mode="distance")
    geo = shortest_path(g, method="D", directed=False).astype(np.float32)
    bad = ~np.isfinite(geo)
    if bad.any():   # graph not connected: put unreachable pairs at the largest finite value
        print(f"WARNING: the {k}-NN graph is not connected ({bad.mean():.1%} of the pairs unreachable); "
              f"increase --k")
        geo[bad] = geo[~bad].max()
    return geo


def isomap(geo, dim=2):
    """Classical MDS of the geodesic dissimilarity (Isomap)."""
    n = len(geo)
    j = np.eye(n) - 1 / n
    b = -0.5 * j @ (geo.astype(np.float64) ** 2) @ j
    w, v = np.linalg.eigh(b)
    idx = np.argsort(w)[::-1][:dim]
    return v[:, idx] * np.sqrt(np.maximum(w[idx], 0))


# ---------------------------------------------------------------- Siamese network
def correlation_features(csi):
    """Tutorial's FeatureEngineeringLayer: sample correlations of every antenna pair of the whole system,
    per tap, real and imaginary parts, flattened. csi (N, B, M, T) -> (N, T * (B M)^2 * 2)."""
    c = torch.as_tensor(csi)
    feats = []
    for s in range(0, len(c), 1024):
        x = c[s:s + 1024]
        r = torch.einsum("damt,dbnt->dtabmn", x, x.conj())
        feats.append(torch.stack([r.real, r.imag], -1).flatten(1))
    return torch.cat(feats).float()


class ForwardChartingFunction(nn.Module):
    def __init__(self, n_in, widths=(1024, 512, 256, 128, 64), out_dim=2):
        super().__init__()
        layers, w0 = [], n_in
        for w in widths:     # Dense -> ReLU -> BatchNorm, as in the tutorial
            layers += [nn.Linear(w0, w), nn.ReLU(), nn.BatchNorm1d(w)]
            w0 = w
        layers.append(nn.Linear(w0, out_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


def train_siamese(feats, geo, args, device, log=print):
    torch.manual_seed(args.seed)
    n = len(feats)
    feats, geo_t = feats.to(device), torch.as_tensor(geo, device=device)
    model = ForwardChartingFunction(feats.shape[1]).to(device)
    opt = torch.optim.Adam(model.parameters())
    margin = float(np.quantile(geo, 0.01))
    gen = torch.Generator(device="cpu").manual_seed(args.seed)
    for session, (lr, bs) in enumerate(zip(args.learning_rates, args.batch_sizes)):
        for g in opt.param_groups:
            g["lr"] = lr
        model.train()
        steps, total, t0 = max(1, args.samples_per_session // bs), 0.0, time.perf_counter()
        for _ in range(steps):
            a = torch.randint(n, (bs,), generator=gen).to(device)
            b = torch.randint(n, (bs,), generator=gen).to(device)
            y = model(torch.cat([feats[a], feats[b]]))     # one batch: batch norm sees both halves
            dist = (y[:bs] - y[bs:]).pow(2).sum(1).add(1e-12).sqrt()
            target = geo_t[a, b]
            loss = ((dist - target) ** 2 / (target + margin)).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item()
        log(f"  session {session + 1}/{len(args.learning_rates)}: lr {lr:g}, batch {bs}, "
            f"loss {total / steps:.4f}, {time.perf_counter() - t0:.0f} s")
    model.eval()
    with torch.no_grad():
        return torch.cat([model(feats[s:s + 4096]) for s in range(0, n, 4096)]).cpu().numpy(), model


# ---------------------------------------------------------------- evaluation
def affine_fit(gt, chart):
    pad = lambda x: np.hstack([x, np.ones((len(x), 1))])
    a, *_ = np.linalg.lstsq(pad(chart), pad(gt), rcond=None)
    return (pad(chart) @ a)[:, :2]


def continuity(x, x_emb, n_neighbors):
    return trustworthiness(x_emb, x, n_neighbors=n_neighbors)


def kruskal_stress(x, x_emb):
    dx, de = distance_matrix(x, x), distance_matrix(x_emb, x_emb)
    beta = np.sum(dx * de) / np.sum(de * de)
    return float(np.sqrt(np.sum((dx - beta * de) ** 2) / np.sum(dx * dx)))


def evaluate(gt, chart, los, seed):
    rng = np.random.default_rng(seed)
    sub = rng.choice(len(gt), len(gt) // 5, replace=False)
    k = max(1, int(0.05 * len(sub)))
    fitted = affine_fit(gt, chart)
    err = np.linalg.norm(gt - fitted, axis=1)
    res = dict(CT=float(continuity(gt[sub], chart[sub], k)), TW=float(trustworthiness(gt[sub], chart[sub],
               n_neighbors=k)), KS=kruskal_stress(gt[sub], chart[sub]), MAE_affine_m=float(err.mean()),
               median_err_m=float(np.median(err)), p90_err_m=float(np.quantile(err, 0.9)))
    for name, m in (("LOS", los), ("NLOS", ~los)):
        if m.any():
            res[f"MAE_affine_{name}_m"] = float(err[m].mean())
            res[f"n_{name}"] = int(m.sum())
    return res, fitted, err


# ---------------------------------------------------------------- plots
def colors(gt):
    norm = lambda v: (v - v.min()) / (v.max() - v.min() + 1e-12)
    c = 0.5 * (gt.min(0) + gt.max(0))
    return np.column_stack([1 - 0.9 * norm(gt[:, 0]), 0.8 * norm(((gt - c) ** 2).sum(1)), 0.9 * norm(gt[:, 1])])


def plot_chart(ax, pts, gt, title, heights=None, drones=None):
    if heights is not None:
        half = heights.shape[0] / 2
        ax.imshow(heights, origin="lower", extent=[-half, half, -half, half], cmap="Greys", alpha=0.5)
    ax.scatter(pts[:, 0], pts[:, 1], c=colors(gt), s=4, linewidths=0)
    if drones is not None:
        ax.scatter(drones[:, 0], drones[:, 1], marker="^", c="k", s=60, label="drone")
    ax.set_title(title, fontsize=10)
    ax.set_aspect("equal")


def dissim_vs_distance(ax, d, dist, label, n=10):
    df, xf = d[::n, ::n].ravel(), dist[::n, ::n].ravel()
    bins = np.linspace(0, xf.max(), 60)
    idx = np.digitize(xf, bins)
    q = np.array([np.percentile(df[idx == i], [25, 50, 75]) if (idx == i).any() else [np.nan] * 3
                  for i in range(1, len(bins))])
    q = q / np.nanmax(q[:, 1])
    ax.plot(bins[:-1], q[:, 1], label=label)
    ax.fill_between(bins[:-1], q[:, 0], q[:, 2], alpha=0.3)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csi_file")
    ap.add_argument("--out", default=None, help="result folder (default results/<scene>)")
    ap.add_argument("--arrays", type=int, nargs="*", help="which drone arrays to use (default all)")
    ap.add_argument("--taps", type=int, nargs=2, help="tap window start stop (default: automatic)")
    ap.add_argument("--snr", type=float, default=None, help="add white noise at this SNR per sample, dB")
    ap.add_argument("--tx-dbm", type=float, default=None,
                    help="add physical receiver noise for this transmit power, dBm (e.g. 20)")
    ap.add_argument("--min-gain-db", type=float, default=-120.0,
                    help="drop positions with a weaker path gain (undetectable in practice)")
    ap.add_argument("--k", type=int, default=20, help="neighbours of the geodesic graph")
    ap.add_argument("--samples-per-session", type=int, default=150_000)
    ap.add_argument("--learning-rates", type=float, nargs="+", default=[1e-2, 1e-2, 8e-3, 4e-3, 1e-3, 5e-4, 2e-4, 1e-4])
    ap.add_argument("--batch-sizes", type=int, nargs="+", default=[500, 1000, 1500, 2000, 3000, 4000, 5000, 6000])
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    assert len(args.learning_rates) == len(args.batch_sizes)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    data = load_csi(args.csi_file, args.arrays, args.taps, args.snr, args.tx_dbm, args.min_gain_db, args.seed)
    out = Path(args.out or Path(__file__).resolve().parent / "results" / data["scene"])
    out.mkdir(parents=True, exist_ok=True)
    gt, los, csi = data["pos"], data["los"], data["csi"]
    print(f"{data['scene']}: {csi.shape} (N, arrays, antennas, taps), tap window {data['tap_window']}, "
          f"LOS {los.mean():.0%}, {data['n_dropped']} positions below {args.min_gain_db} dB dropped, device {device}")

    t0 = time.perf_counter()
    adp = adp_dissimilarity(csi, device)
    geo = geodesic_dissimilarity(adp, args.k)
    print(f"ADP + geodesic dissimilarity: {time.perf_counter() - t0:.0f} s")
    gt_dist = distance_matrix(gt, gt)

    results = {}
    chart_iso = isomap(geo)
    results["isomap"], fit_iso, _ = evaluate(gt, chart_iso, los, args.seed)
    print("Isomap:", {k: round(v, 4) for k, v in results["isomap"].items()})

    feats = correlation_features(csi / np.linalg.norm(csi.reshape(len(csi), -1), axis=1)[:, None, None, None])
    print(f"Siamese network, {feats.shape[1]} input features")
    chart_nn, model = train_siamese(feats, geo, args, device)
    results["siamese"], fit_nn, err_nn = evaluate(gt, chart_nn, los, args.seed)
    print("Siamese:", {k: round(v, 4) for k, v in results["siamese"].items()})

    # figures
    fig, ax = plt.subplots(2, 3, figsize=(15, 10), constrained_layout=True)
    plot_chart(ax[0, 0], gt, gt, "Ground truth positions", data["heights"], data["drone_pos"])
    plot_chart(ax[0, 1], chart_iso, gt, "Isomap chart (geodesic ADP)")
    plot_chart(ax[0, 2], chart_nn, gt, "Siamese channel chart")
    plot_chart(ax[1, 0], fit_nn, gt, f"Siamese chart after affine fit, MAE {results['siamese']['MAE_affine_m']:.2f} m",
               data["heights"], data["drone_pos"])
    for name, e in (("all", err_nn), ("LOS", err_nn[los]), ("NLOS", err_nn[~los])):
        if len(e):
            ax[1, 1].plot(np.sort(e), np.linspace(0, 1, len(e)), label=f"{name} ({len(e)})")
    ax[1, 1].set_xlabel("localization error after affine fit [m]")
    ax[1, 1].set_ylabel("CDF")
    ax[1, 1].grid()
    ax[1, 1].legend()
    dissim_vs_distance(ax[1, 2], adp, gt_dist, "ADP")
    dissim_vs_distance(ax[1, 2], geo, gt_dist, "geodesic ADP")
    ax[1, 2].set_xlabel("Euclidean distance [m]")
    ax[1, 2].set_ylabel("dissimilarity (scaled to median max 1)")
    ax[1, 2].legend()
    fig.savefig(out / "channel_chart.png", dpi=120)

    results.update(scene=data["scene"], csi_file=str(args.csi_file), csi_shape=list(csi.shape),
                   tap_window=list(data["tap_window"]), snr_db=args.snr, tx_dbm=args.tx_dbm,
                   min_gain_db=args.min_gain_db, n_dropped=data["n_dropped"], k=args.k,
                   samples_per_session=args.samples_per_session, seed=args.seed)
    (out / "metrics.json").write_text(json.dumps(results, indent=2))
    np.savez_compressed(out / "chart.npz", chart_siamese=chart_nn, chart_isomap=chart_iso, positions=gt, los=los)
    torch.save(model.state_dict(), out / "forward_charting_function.pt")
    print(f"results in {out}")


if __name__ == "__main__":
    main()
