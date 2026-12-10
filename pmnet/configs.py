"""
Every setting of the PMNet runs, as plain Python dicts: the only file to edit to change or add a run.

    BASE_CFG       defaults shared by every run (data, normalisation, inputs, model, training, evaluation)
    MODEL_SIZES    PMNet width for each model size (parameter counts are for the 8 input channels of BASE_CFG)
    EXPERIMENTS    named runs: each one is BASE_CFG updated with its own overrides
    GROUPS         lists of experiments that are run together (python train.py --group <name>)

A run is BASE_CFG | MODEL_SIZES[size] | EXPERIMENTS[name] | the --set overrides of the command line.
"""

# Input channels computed from the height map, the station and the drone altitude (see channels.py).
BASE_CHANNELS = ("height", "rel_height", "valid", "tx", "fspl", "tx_z", "altitude")
LOS = BASE_CHANNELS + ("los",)   # line of sight: about 20 % lower RMSE than BASE_CHANNELS (7.09 -> 5.68 dB)

BASE_CFG = dict(
    # --- data (private Hugging Face dataset: run `hf auth login` once, or point data_dir to the .npz files)
    repo_id="TYessine/airwise-rf-coverage-maps",
    revision=None,                # pin a commit hash or tag of the dataset repo for reproducibility
    data_dir=None,                # folder that already holds <split>.npz (None = download from the Hub)
    cache_dir=None,               # Hugging Face cache folder (None = default ~/.cache/huggingface)
    runs_dir="runs",              # one sub-folder per run: <runs_dir>/<experiment>_s<seed>
    seed=0,
    # --- physics and normalisation
    freq_hz=2.4e9,
    floor_db=-150.0,              # dataset floor: -150 dB means no ray arrived
    max_db=-50.0,                 # top of the [0, 1] scale (highest gain in the data is about -54 dB)
    height_scale=60.0,            # m, heights, altitudes and station z are divided by this
    tx_sigma=1.0,                 # cells, width of the Gaussian station marker
    in_channels=LOS,
    los_samples=96,               # points checked along each station-to-cell segment (los, los_cont, diffraction)
    los_cont_scale=10.0,          # m of clearance that map to tanh = 0.76 in "los_cont"
    height_edge_scale=5.0,        # Sobel gradient (m per cell) that maps to 1 in "height_edge"
    reflection_loss_db=6.0,       # wall reflection attenuation of the "reflection" channel
    wall_grad_min=2.0,            # "reflection": height gradient (m per cell) that marks a wall
    reflection_max_walls=256,     # "reflection": wall cells kept per map (strongest first)
    reflection_beam_sigma=0.12,   # "reflection": angular tolerance of a specular bounce
    # --- model (PMNet, see model.py)
    variant="v3",                 # "v3": output stride 8, "v1": output stride 16
    n_blocks=(3, 3, 27, 3),
    width=0.24,                   # channel multiplier, set by MODEL_SIZES
    bn_momentum=0.1,
    # --- training (warm-up then cosine learning rate, AdamW, gradient clipping, mixed precision)
    epochs=60,
    batch_size=16,
    lr=1e-4,
    min_lr=1e-5,
    warmup_steps=500,
    weight_decay=0.0,             # 0 = plain Adam
    grad_clip=1.0,
    augment=True,                 # random 90 degree rotations and mirroring
    amp=True,
    loss="mse",                   # "mse", "l1", "huber" or "combo"
    huber_delta=0.05,             # Huber threshold in [0, 1] units: 0.05 = 5 dB
    loss_weights=dict(l1=0.4, mse=0.1, ssim=0.2, grad=0.3),   # "combo" (RadioMamba weights)
    floor_method="none",          # no-signal cells: "none", "truncate", "censor" or "asymmetric" (losses.py)
    floor_threshold_db=-130.0,    # path gain below which no drone link is possible
    weak_db=-110.0,               # "asymmetric": cells weaker than this are weak-signal cells
    asym_factor=4.0,              # "asymmetric": an overestimation in a weak-signal cell counts this many times
    select_metric=None,           # validation metric that picks best.pt (None: rmse_db, or rmse_link_db with a floor method)
    edge_threshold_db=3.0,        # a cell is an edge where the ray traced map changes by >= this many dB per cell
    edge_width=2,                 # cells within this distance of an edge are "near an edge"
    edge_weight=1.0,              # weight of the cells near an edge in the loss (1 = no edge weighting)
    max_train_maps=None,          # None = all training maps (a number = the first maps only, for quick tests)
    max_val_maps=None,            # validate on an evenly spaced subset each epoch to save time (None = all)
    # --- evaluation
    eval_batch_size=32,
    coverage_thresholds_db=(-80.0, -100.0, -110.0),   # path gain needed for a link
    boundary_width=2,             # cells on each side of the coverage boundary counted as "boundary"
)

# Width of PMNet for each size (8 input channels). "slim" is the model of the loss / input-channel study.
MODEL_SIZES = dict(
    slim=dict(width=0.22),        # 1.6 M parameters
    small=dict(width=0.24),       # 1.9 M  (2 M class of the architecture comparison)
    medium=dict(width=0.33),      # 3.6 M  (3 M class)
    large=dict(width=0.48),       # 7.7 M  (8 M class)
    # xlarge=dict(width=0.56),    # about 10 M
    # xxlarge=dict(width=0.68),   # about 15 M
)

# The study (20 epochs, slim model) that chose the inputs and the loss. Results in results/study_summary.csv.
_STUDY = dict(size="slim", epochs=20)
EXPERIMENTS = {
    # 1) losses, 7 input channels
    "pm_mse_nolos": dict(_STUDY, loss="mse", in_channels=BASE_CHANNELS),
    "pm_l1_nolos": dict(_STUDY, loss="l1", in_channels=BASE_CHANNELS),
    "pm_huber_nolos": dict(_STUDY, loss="huber", in_channels=BASE_CHANNELS),
    "pm_combo_nolos": dict(_STUDY, loss="combo", in_channels=BASE_CHANNELS),
    # 2) line-of-sight channel, and the asymmetric treatment of the no-signal cells
    "pm_mse_los": dict(_STUDY, loss="mse", in_channels=LOS),
    "pm_combo_los": dict(_STUDY, loss="combo", in_channels=LOS),
    "pm_combo_los_asym": dict(_STUDY, loss="combo", in_channels=LOS, floor_method="asymmetric"),
    # 3) more physics channels on top of MSE + LoS
    "pm_mse_los_hedge": dict(_STUDY, in_channels=LOS + ("height_edge",)),
    "pm_mse_los_lcont": dict(_STUDY, in_channels=LOS + ("los_cont",)),
    "pm_mse_los_hedge_lcont": dict(_STUDY, in_channels=LOS + ("height_edge", "los_cont")),
    "pm_mse_los_refl": dict(_STUDY, in_channels=LOS + ("reflection",)),
    "pm_mse_los_diff": dict(_STUDY, in_channels=LOS + ("diffraction",)),
    "pm_mse_los_refl_diff": dict(_STUDY, in_channels=LOS + ("reflection", "diffraction")),
    "pm_combo_los_asym_refl_diff": dict(_STUDY, loss="combo", in_channels=LOS + ("reflection", "diffraction"),
                                        floor_method="asymmetric"),
    # Final runs (cluster): best inputs of the study (7 channels + LoS), MSE, 60 epochs, three sizes.
    "pmnet_small": dict(size="small"),
    "pmnet_medium": dict(size="medium"),
    "pmnet_large": dict(size="large"),
}

GROUPS = dict(
    final=["pmnet_small", "pmnet_medium", "pmnet_large"],
    study=[k for k in EXPERIMENTS if k.startswith("pm_")],
)

# Settings of --quick-test: a couple of minutes, to check that everything runs (the results mean nothing).
QUICK_TEST = dict(epochs=2, max_train_maps=64, max_val_maps=32, warmup_steps=4)


def make_cfg(name, overrides=None):
    """Full settings of experiment `name`: BASE_CFG, then its model size, then its own overrides, then `overrides`."""
    if name not in EXPERIMENTS:
        raise KeyError(f"unknown experiment {name!r}; known: {', '.join(EXPERIMENTS)}")
    exp = dict(EXPERIMENTS[name])
    overrides = dict(overrides or {})
    size = overrides.pop("size", exp.pop("size", "small"))
    cfg = {**BASE_CFG, **MODEL_SIZES[size], **exp, **overrides}
    cfg.update(experiment=name, size=size, in_channels=list(cfg["in_channels"]), n_blocks=list(cfg["n_blocks"]))
    if cfg["select_metric"] is None:
        cfg["select_metric"] = "rmse_db" if cfg["floor_method"] == "none" else "rmse_link_db"
    return cfg
