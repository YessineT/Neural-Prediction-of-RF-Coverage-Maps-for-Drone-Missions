"""
Train and evaluate PMNet. Every setting comes from configs.py; the command line only picks experiments and seeds.

    python train.py --list                                   # experiments and groups defined in configs.py
    python train.py --group final --seeds 0 1 2              # the three model sizes, 60 epochs, three seeds
    python train.py --exp pmnet_medium --seeds 0             # one experiment
    python train.py --exp pm_mse_los --set epochs=5 lr=3e-4  # override any setting of configs.BASE_CFG
    python train.py --exp pmnet_small --quick-test           # 2 epochs on 64 maps: checks that everything runs
    python train.py --eval-only runs/pmnet_small_s0          # evaluate the best.pt of a finished run again
    python train.py --summary runs                           # results/summary.csv: mean and std over the seeds

Each run writes <runs_dir>/<experiment>_s<seed>/: config.json, history.json, last.pt, best.pt and results.json
(validation, test and out-of-distribution metrics). A run whose results.json exists is skipped; an interrupted run
resumes from last.pt when the same command is started again.
"""
import argparse
import ast
import json
from pathlib import Path

import numpy as np
import torch

from configs import BASE_CFG, EXPERIMENTS, GROUPS, MODEL_SIZES, QUICK_TEST, make_cfg
from data import load_split
from engine import DEVICE, evaluate, group_rmse, model_predictor, prediction_time_ms, seed_everything, summarize, train
from model import build_model, count_parameters

EVAL_SPLITS = ("val", "test", "ood")


def parse_set(items):
    """["epochs=5", "lr=3e-4", "in_channels=('height','los')"] -> dict (values read as Python literals)."""
    out = {}
    for item in items:
        key, _, value = item.partition("=")
        if key not in BASE_CFG and key != "size":
            raise SystemExit(f"--set {key}: not a setting of configs.BASE_CFG")
        try:
            out[key] = ast.literal_eval(value)
        except (ValueError, SyntaxError):
            out[key] = value                                     # plain strings: loss=combo
    return out


def load_run_cfg(run_dir):
    """Settings of a run folder. Also reads the config.json of the earlier runs ({"cfg": ..., "model_kwargs": ...})."""
    saved = json.loads((run_dir / "config.json").read_text())
    if "cfg" in saved:
        mk = saved["model_kwargs"]
        saved = {**saved["cfg"], "variant": mk["variant"], "n_blocks": mk["n_blocks"], "width": mk["width"]}
    cfg = {**BASE_CFG, **saved}
    if cfg.get("select_metric") is None:
        cfg["select_metric"] = "rmse_db" if cfg["floor_method"] == "none" else "rmse_link_db"
    return cfg


class Splits:
    """Loads each split once and keeps it for the following runs."""

    def __init__(self):
        self.cache = {}

    def get(self, name, cfg):
        key = (name, cfg.get("data_dir"), cfg["repo_id"], cfg.get("revision"),
               cfg["max_train_maps"] if name == "train" else None)
        if key not in self.cache:
            self.cache[key] = load_split(name, cfg, max_maps=key[-1])
            print(self.cache[key])
        return self.cache[key]


def evaluate_run(model, cfg, run_dir, splits, history):
    """Evaluate best.pt on val, test and ood, print the main numbers and write results.json."""
    ck = torch.load(run_dir / "best.pt", map_location=DEVICE, weights_only=False)
    model.load_state_dict(ck["model"])
    model.eval()
    predict = model_predictor(model, cfg)
    summary, groups = {}, {}
    for split in EVAL_SPLITS:
        data = splits.get(split, cfg)
        res = evaluate(predict, data, cfg)
        summary[split], groups[split] = summarize(res, cfg), group_rmse(res, cfg)
        s = summary[split]
        print(f"  {split:5s} RMSE {s['rmse_db']:.3f} dB  MAE {s['mae_db']:.3f}  link RMSE {s['rmse_link_db']:.3f}  "
              f"edge RMSE {s['edge_rmse_db']:.3f}  cov err@-110 {100 * s['cov_err@-110']:.2f}%  "
              f"false links {100 * s['no_signal_false_link']:.2f}%")
        print("        by altitude: " + ", ".join(f"{k}: {v:.2f}" for k, v in groups[split]["altitude"].items())
              + "   by family: " + ", ".join(f"{k}: {v:.2f}" for k, v in groups[split]["family"].items()))
    times = [h["time_s"] for h in history]
    result = dict(name=run_dir.name, experiment=cfg.get("experiment"), size=cfg.get("size"), loss=cfg["loss"],
                  floor_method=cfg["floor_method"], in_channels=cfg["in_channels"],
                  parameters=count_parameters(model), best_epoch=ck["epoch"],
                  train_time_min=sum(times) / 60 if times else None,
                  epoch_time_s=float(np.median(times)) if times else None,
                  ms_per_map=prediction_time_ms(predict, splits.get("test", cfg)),
                  summary=summary, groups=groups, history=history, cfg=cfg)
    (run_dir / "results.json").write_text(json.dumps(result, indent=2, default=lambda o: o.item()
                                                     if hasattr(o, "item") else list(o)))
    print(f"results written to {run_dir / 'results.json'}")
    return result


def write_summary(runs_dirs, out_csv):
    """One row per experiment: number of seeds, parameters, mean and std over the seeds of the RMSE / MAE (dB)."""
    import csv
    import re
    by_exp = {}
    for runs_dir in runs_dirs:
        for f in sorted(Path(runs_dir).glob("*/results.json")):
            r = json.loads(f.read_text())
            if "summary" not in r:
                continue
            seed_run = re.match(r"(.+)_s(\d+)$", f.parent.name)
            exp, seed = (seed_run.group(1), seed_run.group(2)) if seed_run else (f.parent.name, "0")
            by_exp.setdefault(exp, {})[seed] = r                     # the same run found twice counts once
    rows = []
    for exp, seeds in by_exp.items():
        rs = list(seeds.values())
        row = dict(experiment=exp, seeds=len(rs), parameters=rs[0]["parameters"], epochs=rs[0]["cfg"]["epochs"])
        for split in EVAL_SPLITS:
            for metric in ("rmse_db", "mae_db"):
                v = np.array([r["summary"][split][metric] for r in rs])
                row[f"{split}_{metric}"] = round(float(v.mean()), 3)
                row[f"{split}_{metric}_std"] = round(float(v.std()), 3) if len(v) > 1 else ""
        rows.append(row)
    rows.sort(key=lambda r: r["test_rmse_db"])
    Path(out_csv).parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    for r in rows:
        print(f"{r['experiment']:30s} seeds {r['seeds']}  test RMSE {r['test_rmse_db']:.3f} dB  "
              f"ood RMSE {r['ood_rmse_db']:.3f} dB")
    print(f"written to {out_csv}")


def run(cfg, run_dir, splits):
    if (run_dir / "results.json").exists():
        print(f"skip {run_dir} (results.json exists)")
        return
    run_dir.mkdir(parents=True, exist_ok=True)
    seed_everything(cfg["seed"])                                   # same initial weights for every run with this seed
    model = build_model(cfg).to(DEVICE)
    print(f"=== {run_dir.name}: PMNet {cfg['variant']} width {cfg['width']}, {count_parameters(model) / 1e6:.2f} M "
          f"parameters, channels {cfg['in_channels']}, loss {cfg['loss']}, no-signal cells: {cfg['floor_method']}, "
          f"{cfg['epochs']} epochs, seed {cfg['seed']}")
    history = train(model, splits.get("train", cfg), splits.get("val", cfg), cfg, run_dir)
    evaluate_run(model, cfg, run_dir, splits, history)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exp", nargs="+", default=[], help="experiments of configs.EXPERIMENTS")
    ap.add_argument("--group", nargs="+", default=[], help="groups of configs.GROUPS")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--set", nargs="+", default=[], metavar="KEY=VALUE", help="override settings of configs.BASE_CFG")
    ap.add_argument("--data-dir", default=None, help="folder with <split>.npz (default: download from Hugging Face)")
    ap.add_argument("--quick-test", action="store_true", help="2 epochs on 64 maps, written under <runs_dir>_quicktest")
    ap.add_argument("--eval-only", nargs="+", default=[], metavar="RUN_DIR", help="evaluate finished runs again")
    ap.add_argument("--list", action="store_true", help="print the experiments and groups")
    ap.add_argument("--summary", nargs="+", default=[], metavar="RUNS_DIR",
                    help="table of the finished runs (mean and std over seeds), written to --summary-csv")
    ap.add_argument("--summary-csv", default="results/summary.csv")
    a = ap.parse_args()

    if a.summary:
        write_summary(a.summary, a.summary_csv)
        return
    if a.list:
        for name, exp in EXPERIMENTS.items():
            print(f"{name:30s} {exp}")
        print("\ngroups:", {k: v for k, v in GROUPS.items()})
        print("model sizes:", MODEL_SIZES)
        return
    overrides = parse_set(a.set)
    if a.data_dir:
        overrides["data_dir"] = a.data_dir
    splits = Splits()

    for run_dir in map(Path, a.eval_only):
        cfg = {**load_run_cfg(run_dir), **overrides}
        hf = run_dir / "history.json"
        evaluate_run(build_model(cfg).to(DEVICE), cfg, run_dir, splits, json.loads(hf.read_text()) if hf.exists() else [])

    names = list(a.exp) + [n for g in a.group for n in GROUPS[g]]
    if not names and not a.eval_only:
        ap.error("give --exp, --group, --eval-only or --list")
    for name in names:
        for seed in a.seeds:
            cfg = make_cfg(name, {**overrides, "seed": seed, **(QUICK_TEST if a.quick_test else {})})
            runs_dir = Path(cfg["runs_dir"] + ("_quicktest" if a.quick_test else ""))
            run(cfg, runs_dir / f"{name}_s{seed}", splits)


if __name__ == "__main__":
    main()
