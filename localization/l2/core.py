"""
Level 2 training code used by train.py: data, model, training loop, scores.

Task: one known map, the drone at any (known) position; find the ground user (x, y) from the CSI the drone receives.
The network predicts where the user is *relative to the drone*, so what it learns at one drone position carries
over to another one.

What is held out (see make_dataset.py): some drone positions and some areas of the map. Training only sees training
drones x training areas. The epoch is picked on the validation drones, on spots inside and outside the training area.

Two heads:
    reg    as in Level 1: features -> hidden layer -> offset (dx, dy) from the drone
    grid   scores every candidate spot on the free ground (one per 4 m square) and returns the average position
           weighted by the scores. The CSI features are matched with a description of where each candidate lies as
           seen from the drone. During training only candidates in the training area compete, so the network does not
           learn to avoid the areas it never saw.
"""

import copy
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "csi_cnn"), str(HERE.parent)]
from data import adp_images, torch_noise, validation_split  # noqa: E402  (Level 1 code)
from knn_baseline import align, first_arrival  # noqa: E402
from model import ADPNet  # noqa: E402

DEFAULTS = dict(
    data=dict(root="data", timing="abs", abs_taps=[6, 44], rel_taps=20, rel_lead=3,
              val=dict(blocks=2, gap=4.0, seed=0), max_drones=None),
    features=dict(floor_db=40, pol_sum=False),
    model=dict(head="grid", channels=[32, 64, 128], k_angle=3, k_delay=5, pool_every=1, hidden=256, dropout=0.3,
               head_channels=16, dim=128),
    augment=dict(noise_prob=0.8, snr_min=10, snr_max=40),
    train=dict(epochs=30, batch=128, lr=1.0e-3, weight_decay=5.0e-2, sigma=3.0, dist_weight=1.0, seeds=[0, 1, 2]),
    eval=dict(snr=[None, 20], noise_seed=0),
)


def merge(a, b):
    out = copy.deepcopy(a)
    for k, v in (b or {}).items():
        if k not in out:
            raise KeyError(f"unknown setting {k}")
        out[k] = merge(out[k], v) if isinstance(out[k], dict) else v
    return out


# ---------------------------------------------------------------------------------------------------------- data
class L2Data:
    """All drones of one map. Per sample: csi (N, M, T) windowed, d (drone index), g (grid spot index)."""

    def __init__(self, cfg, scene):
        dc = cfg["data"]
        root = HERE / dc["root"] / scene
        lay = np.load(root / "layout.npz")
        c = json.loads(str(lay["config"]))
        self.scene, self.rows, self.cols = scene, c["rows"], c["cols"]
        self.heights = lay["heights"]
        self.drone_pos, self.drone_split = lay["drone_pos"], lay["drone_split"].copy()
        self.grid, self.area = lay["grid_positions"], lay["split"]
        csi, dd, gg, los, gain = [], [], [], [], []
        for i in range(len(self.drone_pos)):
            f = root / f"drone_{i:02d}.npz"
            skip = self.drone_split[i] == "train" and dc["max_drones"] and \
                (self.drone_split[:i] == "train").sum() >= dc["max_drones"]
            if not f.exists() or skip:
                self.drone_split[i] = "none"
                continue
            z = np.load(f)
            h = z["csi"]
            if dc["timing"] == "abs":
                h = h[..., dc["abs_taps"][0]:dc["abs_taps"][1]]
            else:
                h = align(h, first_arrival(h), dc["rel_lead"])[..., :dc["rel_taps"]]
            csi.append(np.ascontiguousarray(h)); dd.append(np.full(len(h), i)); gg.append(z["index"])
            los.append(z["los"]); gain.append(z["path_gain_db"])
        self.csi = torch.from_numpy(np.concatenate(csi))
        self.d, self.g = np.concatenate(dd), np.concatenate(gg)
        self.los, self.gain = np.concatenate(los), np.concatenate(gain)
        self.pos = self.grid[self.g, :2].astype(np.float32)
        v = dc["val"]
        g_fit, g_val, self.val_blocks = validation_split(self.grid[:, :2], self.area, v["blocks"], v["gap"], v["seed"])
        self.g_fit, self.g_val, self.g_test = g_fit, g_val, self.area == "test"
        ds = self.drone_split[self.d]
        fit, val, test = g_fit[self.g], g_val[self.g], self.g_test[self.g]
        self.sets = dict(
            fit=(ds == "train") & fit,
            val_known_area=(ds == "val") & fit, val_new_area=(ds == "val") & val,
            test_known_area=(ds == "test") & fit, test_new_area=(ds == "test") & test,
            old_drone_new_area=(ds == "train") & test)


def candidate_spots(data, cell=4.0, half=64.0):
    """One free ground spot of the dataset grid per cell x cell m square: the one closest to its centre."""
    n = int(round(2 * half / cell))
    c = np.clip(((data.grid[:, :2] + half) // cell).astype(int), 0, n - 1)
    d = np.linalg.norm(data.grid[:, :2] - ((c + 0.5) * cell - half), axis=1)
    key = c[:, 1] * n + c[:, 0]
    return np.array([np.where(key == k)[0][d[key == k].argmin()] for k in np.unique(key)])


# --------------------------------------------------------------------------------------------------------- model
def geometry(rel):
    """Description of a spot seen from the drone. rel: (..., 3) spot - drone, m."""
    rh = torch.linalg.norm(rel[..., :2], dim=-1, keepdim=True)
    r3 = torch.linalg.norm(rel, dim=-1, keepdim=True)
    u = rel / r3                                              # direction: what the antenna array measures
    x = torch.cat([rel / 64, rh / 64, r3 / 64, u], -1)
    waves = [f(k * np.pi * v) for k in (1, 2, 4) for v in (u[..., :2], r3 / 64) for f in (torch.sin, torch.cos)]
    return torch.cat([x, *waves], -1)


class L2Net(nn.Module):
    """extra: (B, 4) standardised received power and drone position. Grid head: cells (B, C, K) descriptions."""

    def __init__(self, cfg, in_ch, rows, cols, taps, n_cell=0):
        super().__init__()
        m = cfg["model"]
        self.grid = m["head"] == "grid"
        self.net = ADPNet(in_ch, rows, cols, taps, tuple(m["channels"]), m["k_angle"], m["k_delay"], m["pool_every"],
                          m["hidden"], m["dropout"], m["head_channels"], n_extra=4)
        if self.grid:
            k = m["dim"]
            self.net.head[-1] = nn.Linear(m["hidden"], k)
            self.cell = nn.Sequential(nn.Linear(n_cell, k), nn.GELU(), nn.Linear(k, k), nn.GELU(), nn.Linear(k, k))
            self.score = nn.Sequential(nn.LayerNorm(2 * k), nn.Linear(2 * k, 64), nn.GELU(),
                                       nn.Linear(64, 1))

    def forward(self, x, extra, cells=None):
        z = self.net(x, extra)
        if not self.grid:
            return z
        c = self.cell(cells)
        zz = z[:, None]
        return self.score(torch.cat([zz * c, c], -1))[..., 0] + (zz * c).sum(-1) / c.shape[-1] ** 0.5


# ------------------------------------------------------------------------------------------------------ training
def summary(err, los):
    def s(e):
        if len(e) == 0:
            return dict(n=0)
        return dict(n=len(e), median=float(np.median(e)), mean=float(e.mean()), p90=float(np.percentile(e, 90)),
                    within10=float((e < 10).mean()))
    return dict(all=s(err), los=s(err[los]), blocked=s(err[~los]))


class Trainer:
    def __init__(self, cfg, data, dev):
        self.cfg, self.d, self.dev = cfg, data, dev
        fit = data.sets["fit"]
        p = self.power_db(data.csi[torch.from_numpy(np.where(fit)[0])])
        self.p_mu, self.p_sd = p.mean().item(), p.std().item()
        self.drone = torch.from_numpy(data.drone_pos).float().to(dev)
        self.grid_head = cfg["model"]["head"] == "grid"
        if self.grid_head:
            pick = candidate_spots(data)
            self.cand = torch.from_numpy(data.grid[pick]).float().to(dev)
            self.cand_fit = torch.from_numpy(data.g_fit[pick]).to(dev)
            self.desc = geometry(self.cand[None] - self.drone[:, None])                    # (D, C, K)

    @staticmethod
    def power_db(csi):
        return 10 * torch.log10((csi.real ** 2 + csi.imag ** 2).sum((1, 2)) + 1e-30)

    def build(self):
        c = 1 if self.cfg["features"]["pol_sum"] else self.d.csi.shape[1] // (self.d.rows * self.d.cols)
        return L2Net(self.cfg, c, self.d.rows, self.d.cols, self.d.csi.shape[-1],
                     self.desc.shape[-1] if self.grid_head else 0).to(self.dev)

    def forward(self, model, csi, d):
        f = self.cfg["features"]
        x = adp_images(csi, self.d.rows, self.d.cols, float(f["floor_db"]), f["pol_sum"])
        p = self.power_db(csi)
        extra = torch.cat([((p - self.p_mu) / self.p_sd)[:, None], self.drone[d] / 64], 1)
        if not self.grid_head:
            return model(x, extra)
        return model(x, extra, self.desc[d])

    def decode(self, out, d, mask=None):
        """Network output -> position (m)."""
        if not self.grid_head:
            return self.drone[d, :2] + out * 64
        if mask is not None:
            out = out.masked_fill(~mask, -1e4)
        return out.float().softmax(1) @ self.cand[:, :2]

    def loss(self, out, d, tgt):
        tc = self.cfg["train"]
        if not self.grid_head:
            return torch.linalg.norm(self.decode(out, d) - tgt, dim=1).mean() / 64
        lp = out.float().masked_fill(~self.cand_fit, -1e4).log_softmax(1)
        d2 = torch.cdist(tgt, self.cand[:, :2]) ** 2
        soft = torch.exp(-d2 / (2 * tc["sigma"] ** 2)) * self.cand_fit
        soft = soft / soft.sum(1, keepdim=True).clamp_min(1e-9)
        ce = -(soft * lp).sum(1).mean()
        dist = torch.linalg.norm(lp.exp() @ self.cand[:, :2] - tgt, dim=1).mean() / 64
        return ce + tc["dist_weight"] * dist

    @torch.no_grad()
    def predict(self, model, idx, snr=None, bs=256):
        model.eval()
        torch.manual_seed(self.cfg["eval"]["noise_seed"])
        out = []
        for s in range(0, len(idx), bs):
            i = torch.from_numpy(idx[s:s + bs])
            x = self.d.csi[i].to(self.dev)
            if snr is not None:
                x = torch_noise(x, torch.full((len(x),), float(snr), device=self.dev))
            d = torch.from_numpy(self.d.d[idx[s:s + bs]]).to(self.dev)
            out.append(self.decode(self.forward(model, x, d), d).cpu().numpy())
        return np.concatenate(out)

    def error(self, model, name, snr=None):
        idx = np.where(self.d.sets[name])[0]
        return np.linalg.norm(self.predict(model, idx, snr) - self.d.pos[idx], axis=1)

    def train(self, seed, out):
        tc, ac, dev = self.cfg["train"], self.cfg["augment"], self.dev
        torch.manual_seed(seed); np.random.seed(seed)
        fit = np.where(self.d.sets["fit"])[0]
        model = self.build()
        opt = torch.optim.AdamW(model.parameters(), lr=tc["lr"], weight_decay=tc["weight_decay"])
        nb = len(fit) // tc["batch"]
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, tc["lr"], total_steps=tc["epochs"] * nb, pct_start=0.1)
        pos, drone = torch.from_numpy(self.d.pos), torch.from_numpy(self.d.d)
        best, hist, t0 = np.inf, [], time.time()
        for ep in range(1, tc["epochs"] + 1):
            model.train()
            perm, tot = torch.from_numpy(fit)[torch.randperm(len(fit))], 0.0
            for b in range(nb):
                i = perm[b * tc["batch"]:(b + 1) * tc["batch"]]
                x, d, y = self.d.csi[i].to(dev), drone[i].to(dev), pos[i].to(dev)
                snr = torch.empty(len(i), device=dev).uniform_(ac["snr_min"], ac["snr_max"])
                snr[torch.rand(len(i), device=dev) >= ac["noise_prob"]] = 300.0
                loss = self.loss(self.forward(model, torch_noise(x, snr), d), d, y)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step(); sched.step()
                tot += loss.item()
            a, n = self.error(model, "val_known_area"), self.error(model, "val_new_area")
            v = (a.mean() + n.mean()) / 2
            hist.append(dict(epoch=ep, loss=tot / nb, val=v, val_known_median=np.median(a), val_known_mean=a.mean(),
                             val_new_median=np.median(n), val_new_mean=n.mean()))
            if v < best:
                best, best_ep, state = v, ep, copy.deepcopy(model.state_dict())
            if ep % 5 == 0 or ep == 1:
                print(f"  seed {seed} epoch {ep:3d}: loss {tot / nb:.3f}, val drones: known area median "
                      f"{np.median(a):.1f} m, new area median {np.median(n):.1f} m, mean of both {v:.1f} m "
                      f"({time.time() - t0:.0f} s)", flush=True)
        model.load_state_dict(state)
        out.mkdir(parents=True, exist_ok=True)
        with open(out / "history.csv", "w", newline="") as f:
            w = csv.DictWriter(f, list(hist[0])); w.writeheader(); w.writerows(hist)
        idx = np.where(~self.d.sets["fit"])[0]
        preds = {"none" if s is None else f"{s:g}": self.predict(model, idx, s) for s in self.cfg["eval"]["snr"]}
        torch.save(dict(state=state, cfg=self.cfg, epoch=best_ep, val=best), out / "model.pt")
        tmp = out / "pred.tmp.npz"
        np.savez(tmp, idx=idx, val=best, epoch=best_ep, **{f"snr_{k}": v for k, v in preds.items()})
        tmp.replace(out / "pred.npz")
        print(f"  seed {seed}: best epoch {best_ep}, val {best:.2f} m, {time.time() - t0:.0f} s", flush=True)


def run(cfg, scene, name, resume=True, trainer=None):
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = L2Data(cfg, scene)
    print(f"{name} on {scene}: drones " + ", ".join(f"{(data.drone_split == s).sum()} {s}" for s in
          ("train", "val", "test")) + "; samples " + ", ".join(f"{k} {v.sum()}" for k, v in data.sets.items()) +
          f"; {dev}", flush=True)
    tr = (trainer or Trainer)(cfg, data, dev)
    out = HERE / "runs" / scene / name
    out.mkdir(parents=True, exist_ok=True)
    f = out / "config.json"
    if f.exists() and resume:
        old = json.loads(f.read_text())
        same = {k: v for k, v in old.items() if k != "train"} == {k: v for k, v in cfg.items() if k != "train"} and \
            {k: v for k, v in old["train"].items() if k != "seeds"} == {k: v for k, v in cfg["train"].items() if k != "seeds"}
        assert same, f"{out} was made with other settings: use another --name or --restart"
    f.write_text(json.dumps(cfg, indent=1))
    preds = []
    for s in cfg["train"]["seeds"]:
        if not (resume and (out / f"seed{s}" / "pred.npz").exists()):
            tr.train(s, out / f"seed{s}")
        preds.append(np.load(out / f"seed{s}" / "pred.npz"))
    idx = preds[0]["idx"]
    res = dict(name=name, scene=scene, config=cfg, val=[float(p["val"]) for p in preds], scores={})
    ens = {}
    for k in [k for k in preds[0].files if k.startswith("snr_")]:
        ens[k] = np.mean([p[k] for p in preds], 0)
        res["scores"][k] = {}
        for sname, m in data.sets.items():
            if sname == "fit":
                continue
            j = m[idx]
            sc = lambda q: summary(np.linalg.norm(q[j] - data.pos[idx][j], axis=1), data.los[idx][j])  # noqa: E731
            res["scores"][k][sname] = dict(ensemble=sc(ens[k]), seeds=[sc(p[k]) for p in preds])
    np.savez(out / "pred_ensemble.npz", idx=idx, **ens)
    (out / "metrics.json").write_text(json.dumps(res, indent=1))
    for sname, m in res["scores"]["snr_none"].items():
        e = m["ensemble"]
        print(f"  {sname:20s} median {e['all']['median']:5.1f} m, mean {e['all']['mean']:5.1f} m | line of sight "
              f"{e['los'].get('median', np.nan):5.1f} | blocked {e['blocked'].get('median', np.nan):5.1f}", flush=True)
    return res


def cli(doc, configs, trainer=None):
    import argparse
    ap = argparse.ArgumentParser(description=doc, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("scene")
    ap.add_argument("--config", default=next(iter(configs)), choices=list(configs))
    ap.add_argument("--seeds", type=int, nargs="+")
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--max-drones", type=int, help="use only the first N training drones")
    ap.add_argument("--name")
    ap.add_argument("--restart", action="store_true", help="ignore finished seeds")
    a = ap.parse_args()
    cfg = merge(DEFAULTS, configs[a.config])
    if a.seeds:
        cfg["train"]["seeds"] = a.seeds
    if a.epochs:
        cfg["train"]["epochs"] = a.epochs
    cfg["data"]["max_drones"] = a.max_drones
    run(cfg, a.scene, a.name or a.config, resume=not a.restart, trainer=trainer)
