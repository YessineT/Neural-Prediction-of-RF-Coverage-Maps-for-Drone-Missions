"""
Level 3, step 3: one network trained on many maps (maps_level3.py), same network, input and loss as train_multi.py.

    python train_many.py --seeds 0 1 2

Training: the 16 new training maps (5 drone positions each) and the 3 Level 2 maps (first 5 training positions, so that
they do not dominate). Every map counts the same. The epoch is picked on the 2 validation maps, which are not trained
on. The 2 test maps are only loaded after the training.
"""
import argparse
import copy
import csv
import ctypes
import json
import time

import numpy as np
import torch

from core import DEFAULTS, HERE, L2Data, merge, torch_noise
from ground_map import MapTrainer, UNet
from maps_level3 import maps
from run_level3_power import status
from train_multi import CONFIGS, images, turn, turn_back

OLD = ["canyon_0000", "grid_0000", "downtown_0000"]
STEPS, EPOCHS, VAL_STRIDE, BATCH = 350, 40, 4, 64


class AllData(L2Data):
    """Every area; only the first n training drones (old maps) or all 5 drones (new maps)."""

    def __init__(self, cfg, scene, n=5):
        import core
        real = np.load

        def load(f, *a, **k):                       # leave out the held-out drones of the old maps without reading them
            z = real(f, *a, **k)
            if str(f).endswith("layout.npz") and scene in OLD:
                z = dict(z)
                s = z["drone_split"].copy()
                z["drone_split"] = s
                keep = np.where(s == "train")[0][:n]
                z["drone_pos"], z["drone_split"] = z["drone_pos"][:keep[-1] + 1], s[:keep[-1] + 1]
                self._skip = set(range(keep[-1] + 1)) - set(keep.tolist())
            return z
        self._skip = set()
        core.np.load = load
        try:
            super().__init__(cfg, scene)
        finally:
            core.np.load = real
        ok = ~np.isin(self.d, list(self._skip))
        if not ok.all():
            self.csi = self.csi[torch.from_numpy(ok)].clone()
            self.d, self.g, self.los, self.gain, self.pos = (v[ok] for v in (self.d, self.g, self.los, self.gain, self.pos))
        self.g_fit = np.ones(len(self.grid), bool)
        self.sets = dict(fit=np.ones(len(self.d), bool))


class Many:
    """Projection of a batch that mixes maps and drones."""

    def __init__(self, cfg, scenes, dev):
        self.cfg, self.dev, self.t, self.off, n = cfg, dev, [], [], 0
        for s in scenes:
            t = MapTrainer(cfg, AllData(cfg, s), dev)
            self.t.append(t); self.off.append(n); n += len(t.steer)
        t = self.t
        self.steer, self.tap, self.w, self.geo = (torch.cat([getattr(k, a) for k in t]) for a in ("steer", "tap", "w", "geo"))
        for k in t:
            del k.steer, k.tap, k.w, k.geo
        self.height = torch.stack([k.height for k in t])
        self.ground = torch.stack([k.ground for k in t])
        self.cand = t[0].cand[:, :2]
        p = torch.cat([MapTrainer.power_db(k.d.csi) for k in t])
        self.p_mu, self.p_sd = p.mean().item(), p.std().item()

    def images(self, csi, k, d):
        """k: map of each sample, d: its row in the stacked drones."""
        b, n, fl = len(csi), MapTrainer.N, float(self.cfg["features"]["floor_db"])
        z = torch.matmul(self.steer[d][:, None], csi.view(b, 2, 16, -1))                         # (B, 2, S, T)
        z = (z.gather(3, self.tap[d][:, None].expand(-1, 2, -1, -1)) * self.w[d][:, None]).sum(-1)
        out = z.real ** 2 + z.imag ** 2
        db = 10 * torch.log10(out / out.flatten(1).amax(1).view(-1, 1, 1).clamp_min(1e-30) + 1e-12)
        pr = ((db.clamp(min=-fl) + fl) / fl).view(b, 2, n, n)
        p = ((MapTrainer.power_db(csi) - self.p_mu) / self.p_sd).view(b, 1, 1, 1).expand(b, 1, n, n)
        return torch.cat([pr, self.geo[d], self.height[k][:, None], self.ground[k].view(b, 1, n, n).float(), p], 1)

    def batch(self, rng, size):
        """Every map has the same chance, then a random sample of it."""
        k = np.sort(rng.integers(len(self.t), size=size))
        h, d, y = [], [], []
        for m in np.unique(k):
            i = rng.integers(len(self.t[m].d.d), size=(k == m).sum())
            dd = self.t[m].d
            h.append(dd.csi[torch.from_numpy(i)]); d.append(dd.d[i] + self.off[m]); y.append(dd.pos[i])
        to = lambda v: torch.from_numpy(np.concatenate(v)).to(self.dev)  # noqa: E731
        return torch.cat(h).to(self.dev), torch.from_numpy(k).to(self.dev), to(d), to(y)

    def loss(self, model, rng):
        tc, ac, dev = self.cfg["train"], self.cfg["augment"], self.dev
        h, k, d, y = self.batch(rng, BATCH)
        with torch.no_grad():
            snr = torch.empty(len(h), device=dev).uniform_(ac["snr_min"], ac["snr_max"])
            snr[torch.rand(len(h), device=dev) >= ac["noise_prob"]] = 300.0
            x = self.images(torch_noise(h, snr), k, d)
            op = torch.from_numpy(rng.integers(8, size=len(x)))
            sel = [(o, torch.where(op == o)[0].to(dev)) for o in range(8) if (op == o).any()]
            xx = x.clone()
            for o, j in sel:
                xx[j] = turn(x[j], o)
        r = model(xx)
        out = torch.empty_like(r)
        for o, j in sel:
            out[j] = turn_back(r[j], o)
        g = self.ground[k]
        lp = out.flatten(1).float().masked_fill(~g, -1e4).log_softmax(1)
        soft = torch.exp(-torch.cdist(y, self.cand) ** 2 / (2 * tc["sigma"] ** 2)) * g
        soft = soft / soft.sum(1, keepdim=True).clamp_min(1e-9)
        return -(soft * lp).sum(1).mean() + tc["dist_weight"] * torch.linalg.norm(lp.exp() @ self.cand - y, dim=1).mean() / 64


def evaluate(cfg, scene, dev, p_mu, p_sd, model, stride=1, t=None, snr=None):
    t = t or MapTrainer(cfg, AllData(cfg, scene), dev)
    t.p_mu, t.p_sd = p_mu, p_sd
    i = np.arange(0, len(t.d.d), stride)
    return t, i, t.predict(model, i, snr)


def train(cfg, data, val, seed, out):
    dev, tc = data.dev, cfg["train"]
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = UNet(8, cfg["model"]["dim"] // 4, cfg["model"]["dropout"]).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=tc["lr"], weight_decay=tc["weight_decay"])
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, tc["lr"], total_steps=tc["epochs"] * STEPS, pct_start=0.1)
    best, hist, t0 = np.inf, [], time.time()
    for ep in range(1, tc["epochs"] + 1):
        while status()[0] and status()[1] <= 15:
            print('battery at 15 % or less: waiting for the charger', flush=True)
            time.sleep(60)
        model.train()
        tot = 0.0
        for _ in range(STEPS):
            loss = data.loss(model, rng)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step(); sched.step()
            tot += loss.item()
        r = {}
        for s, t in val.items():
            _, i, p = evaluate(cfg, s, dev, data.p_mu, data.p_sd, model, VAL_STRIDE, t)
            r[s] = float(np.linalg.norm(p - t.d.pos[i], axis=1).mean())
        v = float(np.mean(list(r.values())))
        hist.append(dict(epoch=ep, loss=tot / STEPS, val=v, **r))
        if v < best:
            best, best_ep, state = v, ep, copy.deepcopy(model.state_dict())
        print(f"  seed {seed} epoch {ep:2d}: loss {tot / STEPS:.3f}, val maps mean error {v:.2f} m ({time.time() - t0:.0f} s)",
              flush=True)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "history.csv", "w", newline="") as f:
        w = csv.DictWriter(f, list(hist[0])); w.writeheader(); w.writerows(hist)
    torch.save(dict(state=state, cfg=cfg, epoch=best_ep, val=best, p_mu=data.p_mu, p_sd=data.p_sd), out / "model.pt")
    print(f"  seed {seed}: best epoch {best_ep}, val {best:.2f} m", flush=True)


def predict_tests(cfg, folder, dev, out):
    """Predictions of one trained model on the validation and test maps."""
    c = torch.load(folder / "model.pt", map_location=dev, weights_only=False)
    model = UNet(8, cfg["model"]["dim"] // 4, cfg["model"]["dropout"]).to(dev)
    model.load_state_dict(c["state"])
    out.mkdir(parents=True, exist_ok=True)
    for s, use, _ in maps():
        if use == "train" or (out / f"pred_{s}.npz").exists():
            continue
        t, _, p = evaluate(cfg, s, dev, c["p_mu"], c["p_sd"], model)
        _, _, q = evaluate(cfg, s, dev, c["p_mu"], c["p_sd"], model, t=t, snr=20)
        np.savez(out / f"pred_{s}.npz", d=t.d.d, g=t.d.g, los=t.d.los, pos=t.d.pos, pred=p, pred20=q)
        e, l = np.linalg.norm(p - t.d.pos, axis=1), t.d.los
        print(f"  {use} map {s}: median {np.median(e):.1f}, mean {e.mean():.1f} | sees {np.median(e[l]):.1f} | "
              f"blocked {np.median(e[~l]):.1f} (mean {e[~l].mean():.1f})", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    a = ap.parse_args()
    if hasattr(ctypes, 'windll'):
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)      # no automatic sleep while this runs
    cfg = merge(DEFAULTS, CONFIGS["aug"])
    cfg["train"]["epochs"] = EPOCHS
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    root = HERE / "runs" / "level3" / "many"
    root.mkdir(parents=True, exist_ok=True)
    print("two-map CNNs of step 1 on the new maps", flush=True)
    for f in sorted((HERE / "runs" / "level3" / "aug").glob("*/seed0")):
        print(" ", f.parent.name, flush=True)
        predict_tests(cfg, f, dev, root / "two_maps" / f.parent.name)
    todo = [s for s in a.seeds if not (root / f"seed{s}" / "model.pt").exists()]
    if todo:
        scenes = [n for n, u, _ in maps() if u == "train"] + OLD
        data = Many(cfg, scenes, dev)
        val = {n: MapTrainer(cfg, AllData(cfg, n), dev) for n, u, _ in maps() if u == "val"}
        print(f"training on {len(scenes)} maps, {sum(len(t.d.d) for t in data.t)} samples, {dev}", flush=True)
        (root / "config.json").write_text(json.dumps(dict(cfg, maps=scenes, steps=STEPS, batch=BATCH), indent=1))
        for s in todo:
            train(cfg, data, val, s, root / f"seed{s}")
            predict_tests(cfg, root / f"seed{s}", dev, root / f"seed{s}")
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
