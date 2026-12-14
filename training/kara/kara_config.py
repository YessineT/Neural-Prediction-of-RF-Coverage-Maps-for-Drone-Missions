"""
Experiment dictionary for the Kara cluster: the only file to edit.

RUNS lists the runs to train, as (architecture, size, seed), or (architecture, size, seed, epochs) for a run with
another number of epochs than CFG["epochs"]. The run name is <architecture>_<size>_s<seed>; its results go to
CFG["study_dir"]/<name>/, or to CFG["study_dir"] + "_<epochs>ep"/<name>/ for the other numbers of epochs (so that
runs of different lengths are never compared as if they were the same). A run whose results.json exists is skipped,
and an interrupted run resumes from its last epoch. Everything else (inputs, loss, learning rates, scoring) is the
protocol of training/architecture_comparison.ipynb, so the results are comparable with the runs already done.

Sizes: small (about 2 M parameters), medium (3.7 M), large (8 M), xlarge (10 M), xxlarge (15 M).
"""

CFG = dict(
    # --- data
    repo_id="TYessine/airwise-rf-coverage-maps",
    revision=None,
    data_dir=None,                # folder that already holds <split>.npz (None = download from the Hub)
    splits=("train", "val", "test", "ood"),
    study_dir="../runs/architecture_comparison",   # one sub-folder per run (same folder as the local runs)
    geometry_dir="../../dataset/geometry_mahdi",   # reflection and diffraction maps (computed once if missing)
    seed=0,
    quick_test=False,             # True = 2 epochs on 64 maps, to check that everything runs (or: run_kara.py --quick-test)
    # --- physics and normalisation
    freq_hz=2.4e9,
    floor_db=-150.0,
    max_db=-50.0,
    height_scale=60.0,
    tx_sigma=1.0,
    in_channels=("height", "rel_height", "valid", "tx", "fspl", "tx_z", "altitude", "los", "reflection", "diffraction"),
    # --- RMTransformer settings (used when arch = "rmt")
    window=8,
    head_dim=32,
    mbconv_expand=4,
    drop_path=0.1,
    # --- training (identical for every architecture, except the learning rate: see ARCH_SETTINGS)
    epochs=30,
    batch_size=16,
    lr=1e-4,
    min_lr=1e-5,
    warmup_steps=500,
    weight_decay=0.0,
    grad_clip=1.0,
    augment=True,
    amp=True,
    loss="combo",
    huber_delta=0.05,
    loss_weights=dict(l1=0.4, mse=0.1, ssim=0.2, grad=0.3),
    floor_method="none",
    floor_threshold_db=-130.0,
    signal_loss_weight=0.1,
    weak_db=-110.0,
    asym_factor=4.0,
    reweight_bin_db=5.0,
    reweight_table=None,
    select_metric="mae_db",       # validation metric used to keep the best checkpoint
    edge_threshold_db=3.0,
    edge_width=2,
    edge_weight=1.0,
    los_samples=96,
    eval_batch_size=32,
    max_train_maps=None,          # None = all training maps
    max_val_maps=None,            # None = all validation maps after every epoch
    coverage_thresholds_db=(-80.0, -100.0, -110.0),
    boundary_width=2,
)

# Learning rate per architecture (each one as in its own study); everything else is shared.
ARCH_SETTINGS = dict(
    unet=dict(lr=1e-3, min_lr=1e-5, weight_decay=1e-4),
    pmnet=dict(lr=1e-4, min_lr=1e-5, weight_decay=0.0),
    rmt=dict(lr=1e-4, min_lr=1e-5, weight_decay=0.0),
)

# The models: (architecture, size) -> constructor settings. The sizes grow by widening the channels only.
MODEL_ZOO = {
    ("unet", "small"): dict(c=32),
    ("unet", "medium"): dict(c=44),
    ("pmnet", "small"): dict(width=0.24),
    ("pmnet", "medium"): dict(width=0.33),
    ("rmt", "small"): dict(stem_dim=24, dims=(24, 48, 96, 192), depths=(1, 1, 1, 1), head_dim=24),
    ("rmt", "medium"): dict(stem_dim=32, dims=(32, 64, 128, 256), depths=(1, 1, 1, 1), head_dim=32),
    # large, about 8 M parameters (architecture_comparison_8M.ipynb)
    ("unet", "large"): dict(c=64),                                                                    # 7.71 M
    ("pmnet", "large"): dict(width=0.48),                                                             # 7.70 M
    ("rmt", "large"): dict(stem_dim=48, dims=(48, 96, 192, 384), depths=(1, 1, 1, 1), head_dim=48),   # 8.24 M
    # xlarge, about 10 M parameters
    ("unet", "xlarge"): dict(c=73),                                                                   # 10.02 M
    ("pmnet", "xlarge"): dict(width=0.55),                                                            # 10.04 M
    ("rmt", "xlarge"): dict(stem_dim=52, dims=(52, 104, 208, 416), depths=(1, 1, 1, 1), head_dim=52),  # 9.66 M
    # xxlarge, about 15 M parameters
    ("unet", "xxlarge"): dict(c=89),                                                                  # 14.90 M
    ("pmnet", "xxlarge"): dict(width=0.67),                                                           # 15.09 M
    ("rmt", "xxlarge"): dict(stem_dim=64, dims=(64, 128, 256, 512), depths=(1, 1, 1, 1), head_dim=64),  # 14.62 M
}
SEEDS = (0, 1, 2)

# ---------------------------------------------------------------------------------------------------------------
# The runs to train on Kara. Put a "#" in front of a line to leave that run out.
# Already done on the local GPU (do not repeat): small and medium, seeds 0, 1, 2; large, seed 0 (30 epochs).
RUNS = [
    # xlarge (about 10 M), seed 0
    ("unet", "xlarge", 0), ("rmt", "xlarge", 0), ("pmnet", "xlarge", 0),

    # xxlarge (about 15 M), seed 0
    ("unet", "xxlarge", 0), ("rmt", "xxlarge", 0), ("pmnet", "xxlarge", 0),

    # RMTransformer large (the best model so far), seed 0, 60 epochs from scratch (learning-rate schedule over 60
    # epochs); compared with its 30-epoch run done locally
    ("rmt", "large", 0, 60),
]
