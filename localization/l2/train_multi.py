"""
Level 3 training: one network for several maps, tested on a map it has never seen.

    python train_multi.py --train canyon_0000 grid_0000 --test downtown_0000 --config aug

Same network and input as train_map.py (ground_map.py). The test map is only loaded once the training is over: neither
the training, nor the choice of the epoch, nor the normalisation uses it. Its building heights and the drone position
are inputs, as in Level 2.

Training maps: all areas and all drones, except 3 drones and 2 blocks per map that are kept to pick the epoch.
Configs:
    plain   exactly the Level 2 training, on several maps
    aug     each training sample is also shown mirrored / rotated by 90 degrees at random (8 versions). The square
            antenna array has the same symmetry (its two polarisations swap when x and y swap), so this is as good as
            tracing the mirrored and rotated city.
Every run does the same number of training steps, whatever the number of maps.
"""

import argparse
import copy
import csv
import json
import time

import numpy as np
import torch

from core import DEFAULTS, HERE, L2Data, merge, torch_noise
from ground_map import MapTrainer, UNet

CONFIGS = {
    "plain": dict(model=dict(dropout=0.1), train=dict(epochs=20, batch=64)),
    "aug": dict(model=dict(dropout=0.1), train=dict(epochs=20, batch=64)),
}
STEPS = 350         # training steps per epoch (Level 2: about 300)
VAL_STRIDE = 3      # the epoch is picked on every third validation sample
MAX_DRONES = 20     # drone positions used per map (canyon_0000 has 40)


def load(cfg, scene, training):
    """L2Data with the split of this level."""
    d = L2Data(cfg, scene)
    keep = np.arange(len(d.drone_pos)) < MAX_DRONES
    if training:
        g = d.grid[:, :2]
        far = np.array([np.linalg.norm(g[d.g_val] - p, axis=1).min() for p in g]) > cfg["data"]["val"]["gap"]
        d.g_fit = far & ~d.g_val
        val_d = (d.drone_split == "val")[d.d]
        d.sets = dict(fit=~val_d & d.g_fit[d.g] & keep[d.d], val_known=val_d & d.g_fit[d.g], val_new=val_d & d.g_val[d.g])
    else:
        d.sets = dict(fit=np.ones(len(d.d), bool), test=keep[d.d])
    return d


def turn(x, op):
    """Mirror / rotate the input images (B, 8, N, N); image rows are y, columns are x."""
    if op & 1:
        x = x.flip(3).clone(); x[:, 2] *= -1
    if op & 2:
        x = x.flip(2).clone(); x[:, 3] *= -1
    if op & 4:
        x = x.transpose(2, 3)[:, [1, 0, 3, 2, 4, 5, 6, 7]]
    return x


def turn_back(y, op):
    if op & 4:
        y = y.transpose(1, 2)
    if op & 2:
        y = y.flip(1)
    if op & 1:
        y = y.flip(2)
    return y


class Maps:
    """The training maps, each with its own projection, sharing one network."""

    def __init__(self, cfg, scenes, dev, aug):
        self.cfg, self.dev, self.aug, self.scenes = cfg, dev, aug, scenes
        self.m = [MapTrainer(cfg, load(cfg, s, True), dev) for s in scenes]
        p = torch.cat([t.power_db(t.d.csi[torch.from_numpy(np.where(t.d.sets["fit"])[0])]) for t in self.m])
        self.p_mu, self.p_sd = p.mean().item(), p.std().item()
        for t in self.m:
            t.p_mu, t.p_sd = self.p_mu, self.p_sd
        self.fit = np.concatenate([np.column_stack([np.full(t.d.sets["fit"].sum(), k), np.where(t.d.sets["fit"])[0]])
                                   for k, t in enumerate(self.m)])

    def step_loss(self, model, pick):
        tc, ac, dev = self.cfg["train"], self.cfg["augment"], self.dev
        x, tgt, ground, cf = [], [], [], []
        for k, t in enumerate(self.m):
            i = torch.from_numpy(pick[pick[:, 0] == k, 1])
            if len(i) == 0:
                continue
            h, d = t.d.csi[i].to(dev), torch.from_numpy(t.d.d[i.numpy()]).to(dev)
            snr = torch.empty(len(i), device=dev).uniform_(ac["snr_min"], ac["snr_max"])
            snr[torch.rand(len(i), device=dev) >= ac["noise_prob"]] = 300.0
            x.append(images(t, torch_noise(h, snr), d))
            tgt.append(torch.from_numpy(t.d.pos[i.numpy()]).to(dev))
            cf.append(t.cand_fit.expand(len(i), -1))
        x, tgt, cf = torch.cat(x), torch.cat(tgt), torch.cat(cf)
        if self.aug:
            op = torch.randint(0, 8, (len(x),))
            xx = x.clone()
            for o in range(8):
                j = torch.where(op == o)[0].to(dev)
                if len(j):
                    xx[j] = turn(x[j], o)
            y = model(xx)
            out = torch.empty_like(y)
            for o in range(8):
                j = torch.where(op == o)[0].to(dev)
                if len(j):
                    out[j] = turn_back(y[j], o)
        else:
            out = model(x)
        lp = out.flatten(1).float().masked_fill(~cf, -1e4).log_softmax(1)
        cand = self.m[0].cand[:, :2]                                             # same squares on every map
        soft = torch.exp(-torch.cdist(tgt, cand) ** 2 / (2 * tc["sigma"] ** 2)) * cf
        soft = soft / soft.sum(1, keepdim=True).clamp_min(1e-9)
        dist = torch.linalg.norm(lp.exp() @ cand - tgt, dim=1).mean() / 64
        return -(soft * lp).sum(1).mean() + tc["dist_weight"] * dist

    def val(self, model):
        r = {}
        for s, t in zip(self.scenes, self.m):
            for n in ("val_known", "val_new"):
                idx = np.where(t.d.sets[n])[0][::VAL_STRIDE]
                r[f"{s}_{n}"] = float(np.linalg.norm(t.predict(model, idx) - t.d.pos[idx], axis=1).mean())
        return float(np.mean(list(r.values()))), r


def images(t, csi, d):
    """The input images of MapTrainer.forward."""
    got = {}

    def grab(x):
        got["x"] = x
        return x[:, 0]
    t.forward(grab, csi, d)
    return got["x"]


def train(cfg, maps, seed, out):
    tc, dev = cfg["train"], maps.dev
    torch.manual_seed(seed); np.random.seed(seed)
    rng = np.random.default_rng(seed)
    model = UNet(8, cfg["model"]["dim"] // 4, cfg["model"]["dropout"]).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=tc["lr"], weight_decay=tc["weight_decay"])
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, tc["lr"], total_steps=tc["epochs"] * STEPS, pct_start=0.1)
    order, at, best, hist, t0 = rng.permutation(len(maps.fit)), 0, np.inf, [], time.time()
    for ep in range(1, tc["epochs"] + 1):
        model.train()
        tot = 0.0
        for _ in range(STEPS):
            if at + tc["batch"] > len(order):
                order, at = rng.permutation(len(maps.fit)), 0
            pick = maps.fit[order[at:at + tc["batch"]]]
            at += tc["batch"]
            loss = maps.step_loss(model, pick)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step(); sched.step()
            tot += loss.item()
        v, r = maps.val(model)
        hist.append(dict(epoch=ep, loss=tot / STEPS, val=v, **r))
        if v < best:
            best, best_ep, state = v, ep, copy.deepcopy(model.state_dict())
        print(f"  seed {seed} epoch {ep:2d}: loss {tot / STEPS:.3f}, val mean error {v:.1f} m "
              f"({time.time() - t0:.0f} s)", flush=True)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "history.csv", "w", newline="") as f:
        w = csv.DictWriter(f, list(hist[0])); w.writeheader(); w.writerows(hist)
    torch.save(dict(state=state, cfg=cfg, epoch=best_ep, val=best, p_mu=maps.p_mu, p_sd=maps.p_sd,
                    train_maps=maps.scenes, aug=maps.aug), out / "model.pt")
    print(f"  seed {seed}: best epoch {best_ep}, val {best:.2f} m, {time.time() - t0:.0f} s", flush=True)


def test(cfg, scene, dev, folder):
    """Predictions on every drone position and spot of the unseen map; 20 dB noise on the Level 2 test drones."""
    c = torch.load(folder / "model.pt", map_location=dev, weights_only=False)
    t = MapTrainer(cfg, load(cfg, scene, False), dev)
    t.p_mu, t.p_sd = c["p_mu"], c["p_sd"]
    model = UNet(8, cfg["model"]["dim"] // 4, cfg["model"]["dropout"]).to(dev)
    model.load_state_dict(c["state"])
    idx = np.where(t.d.sets["test"])[0]
    four = idx[(t.d.drone_split == "test")[t.d.d[idx]]]
    p, q = t.predict(model, idx), t.predict(model, four, 20)
    np.savez(folder / "pred.tmp.npz", d=t.d.d[idx], g=t.d.g[idx], pred=p, d20=t.d.d[four], g20=t.d.g[four], pred20=q)
    (folder / "pred.tmp.npz").replace(folder / "pred.npz")
    e = np.linalg.norm(p - t.d.pos[idx], axis=1)
    los = t.d.los[idx]
    print(f"  UNSEEN {scene}: median {np.median(e):.1f}, mean {e.mean():.1f} | line of sight {np.median(e[los]):.1f} | "
          f"blocked {np.median(e[~los]):.1f} (mean {e[~los].mean():.1f})", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", nargs="+", required=True)
    ap.add_argument("--test", nargs="+", required=True)
    ap.add_argument("--config", default="aug", choices=list(CONFIGS))
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--name")
    a = ap.parse_args()
    assert not set(a.train) & set(a.test), "a test map cannot be a training map"
    cfg = merge(DEFAULTS, CONFIGS[a.config])
    if a.epochs:
        cfg["train"]["epochs"] = a.epochs
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = HERE / "runs" / "level3" / (a.name or a.config) / ("trained_on_" + "+".join(sorted(a.train)))
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(dict(cfg, train_maps=a.train, config=a.config, steps=STEPS), indent=1))
    maps = None
    for s in a.seeds:
        f = out / f"seed{s}"
        if not (f / "model.pt").exists():
            if maps is None:
                maps = Maps(cfg, a.train, dev, a.config == "aug")
                print(f"{a.config}, trained on {a.train}: {len(maps.fit)} samples, {dev}", flush=True)
            train(cfg, maps, s, f)
    maps = None
    torch.cuda.empty_cache()
    for s in a.seeds:
        for t in a.test:
            folder = out / f"seed{s}"
            if not (folder / "pred.npz").exists():
                test(cfg, t, dev, folder)


if __name__ == "__main__":
    main()
