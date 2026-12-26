"""
Train the ADP CNN for Level 1 localization (fixed map, fixed drone) from a YAML config.

    python train.py configs/adp_abs.yaml            # all seeds of the config
    python train.py configs/adp_abs.yaml --seeds 0  # one seed
    python train.py configs/adp_abs.yaml --epochs 5 --name smoke   # quick check

Split: the dataset's area split (same test blocks as knn_baseline.py). Two more 32 m training blocks are held
out as a validation area (with a 4 m gap) to pick the epoch; the test area is only used for the final numbers.
Per seed, runs/<name>/seed<k>/ gets model.pt, history.csv and pred.npz (test predictions, clean and noisy);
runs/<name>/ gets the seed ensemble (mean of the seeds' predictions) and metrics.json.
"""

import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from data import CSIData, adp_images, torch_noise
from model import ADPNet

HERE = Path(__file__).resolve().parent


def metrics(err, los):
    def m(e):
        return dict(n=int(len(e)), mean=float(e.mean()), median=float(np.median(e)), p90=float(np.percentile(e, 90)))
    return dict(all=m(err), los=m(err[los]), blocked=m(err[~los]))


class Runner:
    def __init__(self, cfg, data, dev):
        self.cfg, self.d, self.dev = cfg, data, dev
        f = cfg["features"]
        self.floor, self.pol_sum = float(f["floor_db"]), bool(f["pol_sum"])
        self.half = data.half
        self.use_power = bool(f.get("power", False))
        if self.use_power:   # received power in dB, standardised on the fit spots (clean CSI)
            p = self.power_db(torch.from_numpy(data.csi[data.fit]))
            self.p_mu, self.p_sd = float(p.mean()), float(p.std())

    @staticmethod
    def power_db(csi):
        return 10 * torch.log10((csi.real ** 2 + csi.imag ** 2).sum((1, 2)) + 1e-30)

    def images(self, csi):
        return adp_images(csi, self.d.rows, self.d.cols, self.floor, self.pol_sum)

    def run(self, model, csi):
        """Model output for a CSI batch: the ADP image, plus the received power when features.power is on."""
        extra = ((self.power_db(csi) - self.p_mu) / self.p_sd)[:, None] if self.use_power else None
        return model(self.images(csi), extra)

    @torch.no_grad()
    def predict(self, model, csi_np, idx, bs=512):
        model.eval()
        out = []
        for s in range(0, len(idx), bs):
            c = torch.from_numpy(csi_np[idx[s:s + bs]]).to(self.dev)
            out.append(self.run(model, c).cpu().numpy())
        return np.concatenate(out) * self.half

    def train_seed(self, seed, out):
        cfg, d, dev = self.cfg, self.d, self.dev
        tc, mc, ac = cfg["train"], cfg["model"], cfg["augment"]
        torch.manual_seed(seed); np.random.seed(seed)
        fit, val = np.where(d.fit)[0], np.where(d.val)[0]
        ev = getattr(self, "eval_data", d)
        test = np.where(ev.test)[0]
        csi = torch.from_numpy(d.csi).to(dev)
        tgt = torch.from_numpy(d.pos / self.half).to(dev)
        c = 1 if self.pol_sum else d.csi.shape[1] // (d.rows * d.cols)
        model = ADPNet(c, d.rows, d.cols, d.csi.shape[-1], tuple(mc["channels"]), mc["k_angle"], mc["k_delay"],
                       mc["pool_every"], mc["hidden"], mc["dropout"], mc.get("head_channels", 0),
                       1 if self.use_power else 0).to(dev)
        opt = torch.optim.AdamW(model.parameters(), lr=tc["lr"], weight_decay=tc["weight_decay"])
        steps = tc["epochs"] * int(np.ceil(len(fit) / tc["batch"]))
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, tc["lr"], total_steps=steps, pct_start=0.1)
        g = torch.Generator(device="cpu").manual_seed(seed)
        best, best_state, hist = np.inf, None, []
        t0 = time.time()
        for ep in range(tc["epochs"]):
            model.train()
            perm = torch.from_numpy(fit)[torch.randperm(len(fit), generator=g)]
            tot = 0.0
            for s in range(0, len(perm), tc["batch"]):
                b = perm[s:s + tc["batch"]].to(dev)
                x = csi[b]
                if ac["noise_prob"] > 0:
                    snr = torch.empty(len(b), device=dev).uniform_(ac["snr_min"], ac["snr_max"])
                    keep = torch.rand(len(b), device=dev) >= ac["noise_prob"]
                    snr[keep] = 300.0                                         # effectively no noise
                    x = torch_noise(x, snr)
                pred = self.run(model, x)
                loss = torch.linalg.norm(pred - tgt[b], dim=1).mean()         # mean distance (normalised units)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step(); sched.step()
                tot += loss.item() * len(b)
            v = np.linalg.norm(self.predict(model, d.csi, val) - d.pos[val], axis=1)
            hist.append((ep + 1, tot / len(fit) * self.half, v.mean(), np.median(v)))
            if v.mean() < best:
                best, best_ep, best_state = v.mean(), ep + 1, copy.deepcopy(model.state_dict())
            if (ep + 1) % 20 == 0 or ep == 0:
                print(f"  seed {seed} epoch {ep + 1:4d}: train {hist[-1][1]:6.2f} m, val mean {v.mean():6.2f} m, "
                      f"median {np.median(v):6.2f} m  ({time.time() - t0:.0f} s)", flush=True)
        model.load_state_dict(best_state)
        out.mkdir(parents=True, exist_ok=True)
        torch.save(dict(state=best_state, cfg=cfg, epoch=best_ep, start=d.start, stop=d.stop), out / "model.pt")
        (out / "history.csv").write_text("epoch,train_dist_m,val_mean_m,val_median_m\n" +
                                         "\n".join(",".join(f"{x:.4f}" for x in h) for h in hist))
        preds = {}
        for snr in cfg["eval"]["snr"]:
            key = "none" if snr is None else f"{float(snr):g}"
            preds[key] = self.predict(model, ev.noisy(snr, cfg["eval"]["noise_seed"]), test)
        np.savez(out / "pred.npz", idx=test, **{f"snr_{k}": v for k, v in preds.items()})
        print(f"  seed {seed}: best epoch {best_ep}, val mean {best:.2f} m, {time.time() - t0:.0f} s", flush=True)
        return preds, best_ep, float(best), time.time() - t0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config")
    ap.add_argument("--seeds", type=int, nargs="+")
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--name")
    ap.add_argument("--file", help="dataset, relative to localization/ (overrides data.file of the config)")
    ap.add_argument("--eval-file", help="dataset whose test spots are used for the final numbers (e.g. the 2 m grid "
                    "of the same map, to compare a denser training grid on identical test spots)")
    ap.add_argument("--resume", action="store_true", help="reuse seeds that already have pred.npz in the run folder")
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    if args.seeds is not None:
        cfg["train"]["seeds"] = args.seeds
    if args.epochs is not None:
        cfg["train"]["epochs"] = args.epochs
    if args.file is not None:
        cfg["data"]["file"] = args.file
    name = args.name or Path(args.config).stem
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = CSIData(cfg)
    print(f"{data.scene}: fit {data.fit.sum()}, val {data.val.sum()} (blocks {data.val_blocks.tolist()}), "
          f"test {data.test.sum()}; taps {data.start}..{data.stop}, timing {cfg['data']['timing']}, device {dev}")
    run = Runner(cfg, data, dev)
    out = HERE / "runs" / name
    ev = data
    if args.eval_file:   # same tap window as the training data
        ecfg = copy.deepcopy(cfg); ecfg["data"]["file"] = args.eval_file
        ev = CSIData(ecfg)
        assert ev.scene == data.scene
        ev.start, ev.stop = data.start, data.stop
        ev.csi = ev.window(ev.csi_raw)
        print(f"evaluating on the test spots of {args.eval_file}: {ev.test.sum()}")
    run.eval_data = ev
    test = np.where(ev.test)[0]
    los = ev.los[test]
    seeds, all_preds = {}, []
    for s in cfg["train"]["seeds"]:
        sd = out / f"seed{s}"
        if args.resume and (sd / "pred.npz").exists():
            z, ck = np.load(sd / "pred.npz"), torch.load(sd / "model.pt", weights_only=False)
            preds = {k[4:]: z[k] for k in z.files if k.startswith("snr_")}
            h = np.loadtxt(sd / "history.csv", delimiter=",", skiprows=1)
            ep, vbest, secs = ck["epoch"], float(h[ck["epoch"] - 1, 2]), 0.0
            print(f"  seed {s}: reused from {sd}")
        else:
            preds, ep, vbest, secs = run.train_seed(s, sd)
        all_preds.append(preds)
        seeds[s] = dict(best_epoch=ep, val_mean=vbest, seconds=secs,
                        test={k: metrics(np.linalg.norm(p - ev.pos[test], axis=1), los) for k, p in preds.items()})
    ens = {k: np.mean([p[k] for p in all_preds], 0) for k in all_preds[0]}
    np.savez(out / "pred_ensemble.npz", idx=test, **{f"snr_{k}": v for k, v in ens.items()})
    res = dict(name=name, config=cfg, scene=data.scene, taps=[data.start, data.stop],
               n_fit=int(data.fit.sum()), n_val=int(data.val.sum()), n_test=int(len(test)), eval_file=args.eval_file,
               val_blocks=data.val_blocks.tolist(), seeds=seeds,
               ensemble={k: metrics(np.linalg.norm(p - ev.pos[test], axis=1), los) for k, p in ens.items()})
    (out / "metrics.json").write_text(json.dumps(res, indent=1))
    for k, m in res["ensemble"].items():
        print(f"ensemble of {len(all_preds)} seeds, snr={k}: median {m['all']['median']:.1f} m, mean {m['all']['mean']:.1f} m, "
              f"p90 {m['all']['p90']:.1f} m | LOS median {m['los']['median']:.1f} | blocked median {m['blocked']['median']:.1f}")


if __name__ == "__main__":
    main()
