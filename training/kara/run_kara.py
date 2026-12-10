"""
Trains the runs listed in kara_config.RUNS (U-Net, PMNet, RMTransformer coverage map models), then writes
results_summary.csv in each study folder (runs with another number of epochs go to <study_dir>_<epochs>ep).

    python run_kara.py --list              # the runs of the dictionary and their state (nothing is loaded)
    python run_kara.py --download-only     # download the dataset (for clusters whose compute nodes have no internet)
    python run_kara.py --prepare           # load the data and compute the reflection / diffraction maps once (before parallel jobs)
    python run_kara.py --quick-test       # 2 epochs on 64 maps per run, in a separate folder: checks that all runs fit
    python run_kara.py                     # train every run of the dictionary, one after the other
    python run_kara.py --index 3           # train only run number 3 of --list (e.g. a job array: --index $SLURM_ARRAY_TASK_ID)
    python run_kara.py --summary           # only rebuild results_summary.csv

A finished run (results.json present) is skipped; an interrupted run resumes from its last epoch, so a job can be
started again at any time.
"""

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
os.chdir(HERE)                              # the paths of kara_config.py are relative to this folder
sys.path.insert(0, str(HERE))
os.environ.setdefault("MPLBACKEND", "Agg")  # no display on a cluster

import kara_config as K  # noqa: E402

SUMMARY_METRICS = [("test", "mae_db", "test_MAE_dB"), ("ood", "mae_db", "ood_MAE_dB"),
                   ("test", "rmse_db", "test_RMSE_per_map_dB"), ("ood", "rmse_db", "ood_RMSE_per_map_dB"),
                   ("test", "rmse_db_pooled", "test_RMSE_pooled_dB"), ("ood", "rmse_db_pooled", "ood_RMSE_pooled_dB"),
                   ("test", "edge_rmse_db", "test_edge_RMSE_dB"), ("ood", "edge_rmse_db", "ood_edge_RMSE_dB"),
                   ("ood", "no_signal_false_link", "ood_false_links"), ("ood", "cov_err@-110", "ood_coverage_error_-110")]


BASE_STUDY_DIR, BASE_EPOCHS = K.CFG["study_dir"], K.CFG["epochs"]   # read before the notebook code changes CFG


def parse(run):
    """(architecture, size, seed) or (architecture, size, seed, epochs) -> the four values"""
    arch, size, seed, *more = run
    return arch, size, seed, (more[0] if more else BASE_EPOCHS)


def run_name(arch, size, seed):
    return f"{arch}_{size}_s{seed}"                 # same names as the notebook


def run_folder(epochs, quick):
    """Runs with the standard number of epochs go to study_dir, the others to study_dir + "_<epochs>ep", so that the
    comparison notebooks never mix runs trained for different numbers of epochs."""
    return Path(BASE_STUDY_DIR + ("_quicktest" if quick else "") + ("" if epochs == BASE_EPOCHS else f"_{epochs}ep"))


def write_summary(folder):
    """One line per finished run of the folder (all of them, also the ones not in RUNS)."""
    rows = []
    for f in sorted(Path(folder).glob("*/results.json")):
        r = json.loads(f.read_text())
        if "arch" not in r:
            continue
        info = f.with_name("kara_info.json")
        row = dict(run=r["name"], architecture=r["arch"], size=r["size"], seed=r["seed"],
                   parameters_M=round(r["parameters"] / 1e6, 3), epochs=r["cfg"]["epochs"], best_epoch=r["best_epoch"],
                   train_time_min=round(r["train_time_min"], 1),
                   peak_gpu_GB=json.loads(info.read_text()).get("peak_gpu_GB") if info.exists() else "")
        for split, key, label in SUMMARY_METRICS:
            row[label] = round(r["summary"][split][key], 4)
        rows.append(row)
    if rows:
        out = Path(folder) / "results_summary.csv"
        with open(out, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print(f"{len(rows)} finished runs -> {out}")
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--list", action="store_true", help="list the runs and their state, then stop")
    ap.add_argument("--download-only", action="store_true", help="download the dataset, then stop")
    ap.add_argument("--prepare", action="store_true",
                    help="load the data and compute the missing reflection / diffraction maps, then stop "
                         "(run it once before starting several jobs in parallel, so they do not all compute them)")
    ap.add_argument("--quick-test", action="store_true", help="2 epochs on 64 maps per run, in <study_dir>_quicktest")
    ap.add_argument("--index", type=int, nargs="+", help="train only these runs (numbers from --list)")
    ap.add_argument("--summary", action="store_true", help="only rebuild results_summary.csv")
    ap.add_argument("--progress", action="store_true", help="show progress bars (off by default: they flood log files)")
    args = ap.parse_args()

    runs = [parse(r) for r in K.RUNS]
    for arch, size, seed, epochs in runs:
        assert (arch, size) in K.MODEL_ZOO, f"({arch!r}, {size!r}) is not in MODEL_ZOO"
        assert arch in K.ARCH_SETTINGS, f"{arch!r} is not in ARCH_SETTINGS"
    quick = args.quick_test

    def where(r):
        return run_folder(r[3], quick) / run_name(*r[:3])

    def label(r):
        return run_name(*r[:3]) + ("" if r[3] == BASE_EPOCHS else f" ({r[3]} epochs)")

    if args.list:
        print(f"{len(runs)} runs in kara_config.RUNS")
        for i, r in enumerate(runs):
            d = where(r)
            state = ("finished" if (d / "results.json").exists() else
                     "started (will resume)" if (d / "last.pt").exists() else "to do")
            print(f"  [{i:2d}] {label(r):32s} {state:22s} -> {d.parent.name}/")
        return
    if args.summary:
        for f in sorted({run_folder(r[3], quick) for r in runs}):
            write_summary(f)
        return
    if args.download_only:
        from huggingface_hub import hf_hub_download      # public dataset: no login needed
        for split in K.CFG["splits"]:
            p = hf_hub_download(K.CFG["repo_id"], f"{split}.npz", repo_type="dataset", revision=K.CFG["revision"])
            print(split, p)
        return

    if args.prepare:
        import airwise_pipeline  # noqa: F401  (importing it loads the data and computes the missing maps)
        print("data and reflection / diffraction maps ready")
        return

    if args.index is not None:
        runs = [runs[i] for i in args.index]
    todo = [r for r in runs if not (where(r) / "results.json").exists()]
    print(f"{len(runs)} runs selected, {len(todo)} to train: {[label(r) for r in todo]}", flush=True)
    if not todo:
        for f in sorted({run_folder(r[3], quick) for r in runs}):
            write_summary(f)
        return

    if quick:
        K.CFG["quick_test"] = True
    import torch
    import airwise_pipeline as P                     # loads the data and the reflection / diffraction maps
    if not args.progress:
        P.tqdm = None
    for r in todo:
        arch, size, seed, epochs = r
        P.STUDY_DIR = run_folder(epochs, quick)      # run_experiment writes into P.STUDY_DIR / <run name>
        P.STUDY_DIR.mkdir(parents=True, exist_ok=True)
        if not quick:
            P.CFG["epochs"] = epochs                 # the learning-rate schedule spans all the epochs of the run
        t0 = time.time()
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        P.run_experiment(arch, size, seed)
        info = dict(peak_gpu_GB=round(torch.cuda.max_memory_allocated() / 1e9, 2) if torch.cuda.is_available() else None,
                    gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
                    wall_time_min=round((time.time() - t0) / 60, 1))
        (where(r) / "kara_info.json").write_text(json.dumps(info, indent=2))
        print(f"{label(r)} done: {info}", flush=True)
        write_summary(P.STUDY_DIR)                   # updated after every run

if __name__ == "__main__":
    main()
