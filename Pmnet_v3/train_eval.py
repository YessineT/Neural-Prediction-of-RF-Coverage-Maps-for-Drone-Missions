"""train_eval.py — Unified training, evaluation, diagnostics & plotting CLI for AIRWISE.

Combines:
  - Losses: mse, l1, huber, combo (L1 + MSE + SSIM + Sobel grad), optional --grad-weight,
    and edge-aware pixel weighting (--edge-weight).
  - No-signal floor handling: none, truncate, censor, two_output, asymmetric, reweight,
    plus optional symmetric --floor-clip.
  - Channels: base 7 + optional --los, --los-cont, --height-edge, --reflection, --diffraction,
    --distance (using precomputed --geom-cache when available, or on-the-fly fallback).
  - Automatic checkpointing (best.pt, last.pt), seamless --resume, --smoke, --overfit,
    --bench, --eval-only, and --plot (prediction/error panels + learning curves).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from model import build_model, load_checkpoint
from physics_data import (
    BASE_CFG,
    HF_REPO,
    CoverageSplit,
    db_to_unit,
    resolve_channel_names,
    unit_to_db,
)


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# Losses & Floor Handling
# ---------------------------------------------------------------------------


def edge_weights(y_db: torch.Tensor, valid: torch.Tensor, cfg: Dict[str, Any]) -> torch.Tensor:
    w_hi = float(cfg.get("edge_weight", 1.0))
    if w_hi == 1.0:
        return valid.float()
    thresh = float(cfg.get("edge_thresh_db", 3.0))
    gx = (y_db[:, :, 1:] - y_db[:, :, :-1]).abs() > thresh
    gy = (y_db[:, 1:, :] - y_db[:, :-1, :]).abs() > thresh
    edge = torch.zeros_like(valid)
    edge[:, :, 1:] |= gx
    edge[:, :, :-1] |= gx
    edge[:, 1:, :] |= gy
    edge[:, :-1, :] |= gy
    return torch.where(edge, w_hi, 1.0) * valid.float()


def masked_mse(pred: torch.Tensor, target: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    return (((pred - target) ** 2) * w).sum() / w.sum().clamp_min(1.0)


def masked_l1(pred: torch.Tensor, target: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    return ((pred - target).abs() * w).sum() / w.sum().clamp_min(1.0)


def masked_huber(
    pred: torch.Tensor, target: torch.Tensor, w: torch.Tensor, delta_unit: float
) -> torch.Tensor:
    err = (pred - target).abs()
    quad = torch.minimum(err, torch.tensor(delta_unit, device=err.device, dtype=err.dtype))
    lin = err - quad
    loss = 0.5 * quad * quad + delta_unit * lin
    return (loss * w).sum() / w.sum().clamp_min(1.0)


def ssim_loss(
    pred: torch.Tensor, target: torch.Tensor, valid: torch.Tensor, win: int = 7
) -> torch.Tensor:
    p = pred.unsqueeze(1)
    t = target.unsqueeze(1)
    m = valid.float().unsqueeze(1)
    pad = win // 2
    k = torch.ones((1, 1, win, win), device=p.device, dtype=p.dtype) / (win * win)
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    mu_p = F.conv2d(p, k, padding=pad)
    mu_t = F.conv2d(t, k, padding=pad)
    sig_p = F.conv2d(p * p, k, padding=pad) - mu_p * mu_p
    sig_t = F.conv2d(t * t, k, padding=pad) - mu_t * mu_t
    sig_pt = F.conv2d(p * t, k, padding=pad) - mu_p * mu_t
    num = (2.0 * mu_p * mu_t + c1) * (2.0 * sig_pt + c2)
    den = (mu_p * mu_p + mu_t * mu_t + c1) * (sig_p + sig_t + c2)
    val = ((1.0 - num / den.clamp_min(1e-8)) * m).sum() / m.sum().clamp_min(1.0)
    return val.clamp_min(0.0)


def grad_loss(pred: torch.Tensor, target: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    kx = torch.tensor(
        [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]],
        device=pred.device,
        dtype=pred.dtype,
    ).view(1, 1, 3, 3) / 4.0
    ky = kx.transpose(2, 3)
    p4 = pred.unsqueeze(1)
    t4 = target.unsqueeze(1)
    m = valid.float()
    gx = (F.conv2d(p4, kx, padding=1) - F.conv2d(t4, kx, padding=1)).abs()[:, 0]
    gy = (F.conv2d(p4, ky, padding=1) - F.conv2d(t4, ky, padding=1)).abs()[:, 0]
    return ((gx + gy) * m).sum() / m.sum().clamp_min(1.0)


def combo_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    valid: torch.Tensor,
    w: torch.Tensor,
    cfg: Dict[str, Any],
) -> torch.Tensor:
    wl1, wmse, wssim, wgrad = [float(v) for v in cfg["combo_weights"]]
    return (
        wl1 * masked_l1(pred, target, w)
        + wmse * masked_mse(pred, target, w)
        + wssim * ssim_loss(pred, target, valid)
        + wgrad * grad_loss(pred, target, valid)
    )


def base_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    valid: torch.Tensor,
    w: torch.Tensor,
    cfg: Dict[str, Any],
) -> torch.Tensor:
    kind = cfg["loss"]
    if kind == "mse":
        loss = masked_mse(pred, target, w)
    elif kind == "l1":
        loss = masked_l1(pred, target, w)
    elif kind == "huber":
        span = float(cfg["max_db"]) - float(cfg["floor_db"])
        delta_u = float(cfg.get("huber_delta", 5.0)) / span
        loss = masked_huber(pred, target, w, delta_u)
    elif kind == "combo":
        loss = combo_loss(pred, target, valid, w, cfg)
    else:
        raise ValueError(f"Unknown loss: {kind}")

    gw = float(cfg.get("grad_weight", 0.0))
    if gw > 0.0 and kind != "combo":
        loss = loss + gw * grad_loss(pred, target, valid)
    return loss


def apply_floor_loss(
    out: torch.Tensor,
    y_db: torch.Tensor,
    valid: torch.Tensor,
    cfg: Dict[str, Any],
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return (loss, predicted_path_gain_db) for any floor_method."""
    method = cfg["floor_method"]
    floor_db = float(cfg["floor_db"])
    no_sig = valid & (y_db <= float(cfg["no_signal_db"]))
    has_sig = valid & ~no_sig
    w = edge_weights(y_db, valid, cfg)

    y_work = y_db.clamp_min(float(cfg["floor_clip"])) if cfg.get("floor_clip") is not None else y_db
    target = db_to_unit(y_work, cfg)

    if method == "two_output":
        gain_u = out[:, 0]
        logit = out[:, 1]
        reg = base_loss(gain_u, target, has_sig, w * has_sig.float(), cfg)
        bce = F.binary_cross_entropy_with_logits(logit, has_sig.float(), reduction="none")
        bce = (bce * valid.float()).sum() / valid.float().sum().clamp_min(1.0)
        p_sig = torch.sigmoid(logit)
        pred_db = torch.where(p_sig > 0.5, unit_to_db(gain_u, cfg), floor_db)
        return reg + float(cfg["two_output_bce_weight"]) * bce, pred_db

    pred_u = out[:, 0] if out.ndim == 4 else out
    pred_db = unit_to_db(pred_u, cfg)

    if method == "none":
        loss = base_loss(pred_u, target, valid, w, cfg)
    elif method == "truncate":
        loss = base_loss(pred_u, target, has_sig, w * has_sig.float(), cfg)
    elif method == "censor":
        # Tobit-like one-sided penalty for no-signal pixels (no penalty for predicting <= floor)
        sig_loss = base_loss(pred_u, target, has_sig, w * has_sig.float(), cfg)
        above = (pred_u - target).clamp_min(0.0)
        cen = (((above ** 2) if cfg["loss"] == "mse" else above) * w * no_sig.float()).sum()
        cen = cen / no_sig.float().sum().clamp_min(1.0)
        loss = sig_loss + cen
    elif method == "asymmetric":
        w_asym = w * torch.where(no_sig & (pred_u > target), float(cfg["asymmetric_weight"]), 1.0)
        loss = base_loss(pred_u, target, valid, w_asym, cfg)
    elif method == "reweight":
        w_rw = w * torch.where(no_sig, float(cfg["reweight_floor"]), 1.0)
        loss = base_loss(pred_u, target, valid, w_rw, cfg)
    else:
        raise ValueError(f"Unknown floor_method: {method}")

    return loss, pred_db


# ---------------------------------------------------------------------------
# Evaluation (Yessine + Mahdi metrics)
# ---------------------------------------------------------------------------


@torch.no_grad()
def predict_batch(
    model: nn.Module,
    x: torch.Tensor,
    cfg: Dict[str, Any],
) -> torch.Tensor:
    out = model(x)
    floor_db = float(cfg["floor_db"])
    if cfg.get("floor_method") == "two_output":
        p_sig = torch.sigmoid(out[:, 1])
        return torch.where(p_sig > 0.5, unit_to_db(out[:, 0], cfg), floor_db)
    pred_u = out[:, 0] if out.ndim == 4 else out
    return unit_to_db(pred_u, cfg)


def _metric_dict(
    pred: np.ndarray,
    truth: np.ndarray,
    valid: np.ndarray,
    cfg: Dict[str, Any],
) -> Dict[str, Any]:
    """Compute full evaluation metrics (Yessine's suite + Mahdi's -140 dB link detection)."""
    if valid.sum() == 0:
        return {"n_maps": int(len(truth))}

    floor_db = float(cfg["floor_db"])
    link_t = float(cfg.get("link_thresh_db", -140.0))
    nosig_t = float(cfg.get("no_signal_db", -149.5))

    p = pred.clip(floor_db, 0.0)
    t = truth.clip(floor_db, 0.0)
    err = p - t

    rmse = float(np.sqrt(np.mean(err[valid] ** 2)))
    mae = float(np.mean(np.abs(err[valid])))

    # Signal-bearing (> no_signal_db) vs no-signal cells
    no_sig = valid & (t <= nosig_t)
    has_sig = valid & ~no_sig
    rmse_sig = float(np.sqrt(np.mean(err[has_sig] ** 2))) if has_sig.any() else float("nan")

    # Link threshold (-140 dB) metrics (both Yessine & Mahdi definitions)
    link_truth = valid & (t >= link_t)
    link_pred = valid & (p >= link_t)
    rmse_link = float(np.sqrt(np.mean(err[link_truth] ** 2))) if link_truth.any() else float("nan")
    link_yesno_err_pct = float(np.mean((link_truth != link_pred)[valid]) * 100.0)
    nosig_found_pct = float(np.mean((p[no_sig] < link_t)) * 100.0) if no_sig.any() else float("nan")

    # Sharp building-shadow edge RMSE (>= 3 dB/cell transition)
    gx = np.abs(t[:, :, 1:] - t[:, :, :-1]) > float(cfg.get("edge_thresh_db", 3.0))
    gy = np.abs(t[:, 1:, :] - t[:, :-1, :]) > float(cfg.get("edge_thresh_db", 3.0))
    edge = np.zeros_like(valid)
    edge[:, :, 1:] |= gx
    edge[:, :, :-1] |= gx
    edge[:, 1:, :] |= gy
    edge[:, :-1, :] |= gy
    edge &= valid
    edge_rmse = float(np.sqrt(np.mean(err[edge] ** 2))) if edge.any() else float("nan")

    # Coverage fraction error & false link rate in no-signal zones
    cov_true = link_truth.sum(axis=(1, 2)) / np.maximum(valid.sum(axis=(1, 2)), 1)
    cov_pred = link_pred.sum(axis=(1, 2)) / np.maximum(valid.sum(axis=(1, 2)), 1)
    cov_err = float(np.mean(np.abs(cov_pred - cov_true)))
    false_link = float(np.mean(p[no_sig] > link_t)) if no_sig.any() else float("nan")

    return {
        "n_maps": int(len(truth)),
        "rmse_db": rmse,
        "mae_db": mae,
        "rmse_sig_db": rmse_sig,
        "rmse_link_db": rmse_link,
        "edge_rmse_db": edge_rmse,
        "cov_err": cov_err,
        "no_signal_false_link": false_link,
        "link_yesno_err_pct": link_yesno_err_pct,
        "nosig_found_pct": nosig_found_pct,
    }


@torch.no_grad()
def evaluate_split(
    model: nn.Module,
    ds: CoverageSplit,
    device: torch.device,
    cfg: Dict[str, Any],
    batch_size: int = 32,
) -> Dict[str, Any]:
    model.eval()
    N = len(ds)
    preds = np.empty((N, *ds.gain.shape[1:]), dtype=np.float32)
    truths = np.empty_like(preds)
    valids = np.empty(preds.shape, dtype=bool)

    for s in range(0, N, batch_size):
        e = min(s + batch_size, N)
        idx = torch.arange(s, e)
        x, y_db, v = ds.get_batch(idx, device, augment=False)
        preds[s:e] = predict_batch(model, x, cfg).cpu().numpy()
        truths[s:e] = y_db.cpu().numpy()
        valids[s:e] = v.cpu().numpy()

    out: Dict[str, Any] = {
        "overall": _metric_dict(preds, truths, valids, cfg),
        "by_group": {},
    }
    alts = ds.altitude.numpy()
    modes = ds.height_mode if ds.height_mode is not None else np.array(["all"] * N)
    for m in sorted(set(modes)):
        for a in sorted(set(alts)):
            sel = (modes == m) & (alts == a)
            if sel.any():
                out["by_group"][f"{m}_alt{int(round(float(a)))}"] = _metric_dict(
                    preds[sel], truths[sel], valids[sel], cfg
                )
    return out


# ---------------------------------------------------------------------------
# Plotting (Predictions, Error Maps & Training Curves)
# ---------------------------------------------------------------------------


def run_plotting(
    run_dirs: Sequence[str],
    split: str = "ood",
    n_samples: int = 6,
    out_dir: str = "figures",
    local_dir: Optional[str] = None,
    geom_cache: Optional[str] = None,
    pmnet_dir: str = "",
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    loaded = []
    for rdir in run_dirs:
        p = Path(rdir)
        ckpt_path = p / "best.pt" if p.is_dir() else p
        run_name = p.name if p.is_dir() else p.parent.name
        model, mk, cfg, ck = load_checkpoint(ckpt_path, device, pmnet_dir=pmnet_dir)
        loaded.append((run_name, model, mk, cfg, ck))

    # Plot training curves if history.json exists in any run directory
    fig_c, axes_c = plt.subplots(1, 2, figsize=(11, 4))
    has_hist = False
    for rdir in run_dirs:
        p = Path(rdir)
        hist_path = (p if p.is_dir() else p.parent) / "history.json"
        if hist_path.is_file():
            hist = json.loads(hist_path.read_text())
            if hist:
                has_hist = True
                ep = [h["epoch"] for h in hist]
                axes_c[0].plot(ep, [h["train_loss"] for h in hist], label=p.name)
                axes_c[1].plot(ep, [h["val_rmse_db"] for h in hist], label=p.name)
    if has_hist:
        axes_c[0].set_title("Train Loss")
        axes_c[0].set_xlabel("Epoch")
        axes_c[0].grid(True, alpha=0.3)
        axes_c[1].set_title("Validation RMSE (dB)")
        axes_c[1].set_xlabel("Epoch")
        axes_c[1].grid(True, alpha=0.3)
        axes_c[1].legend(fontsize=8)
        fig_c.tight_layout()
        fig_c.savefig(out / "training_curves.png", dpi=150)
        print(f"Saved {out / 'training_curves.png'}")
    plt.close(fig_c)

    # Load dataset per run (in case runs use different channel configurations)
    datasets = []
    for _, _, _, cfg, _ in loaded:
        ds = CoverageSplit(
            cfg.get("hf_repo", HF_REPO),
            split,
            cfg,
            local_dir=local_dir,
            geom_cache=geom_cache,
        )
        datasets.append(ds)

    N = len(datasets[0])
    indices = np.linspace(0, N - 1, min(n_samples, N), dtype=int)

    for idx_i in indices:
        idx_t = torch.tensor([int(idx_i)])
        _, y_db_t, valid_t = datasets[0].get_batch(idx_t, device, augment=False)
        truth = y_db_t[0].cpu().numpy()
        valid = valid_t[0].cpu().numpy()
        h_map = datasets[0].heights[datasets[0].scene_idx[int(idx_i)]].numpy()
        st = datasets[0].station[int(idx_i)].numpy()
        alt = float(datasets[0].altitude[int(idx_i)].item())

        n_cols = 2 + len(loaded)
        fig, axes = plt.subplots(2, n_cols, figsize=(3.6 * n_cols, 6.8))

        # Col 0: Building Height Map + TX marker
        im0 = axes[0, 0].imshow(h_map, origin="lower", cmap="terrain")
        axes[0, 0].scatter([st[0] + 63.5], [st[1] + 63.5], c="red", s=45, marker="^", label="TX")
        axes[0, 0].set_title(f"Buildings (alt={alt:.0f}m)")
        axes[0, 0].legend(loc="upper right", fontsize=7)
        plt.colorbar(im0, ax=axes[0, 0], fraction=0.046)
        axes[1, 0].axis("off")

        # Col 1: Ground Truth Path Gain
        truth_masked = np.where(valid, truth, np.nan)
        im1 = axes[0, 1].imshow(truth_masked, origin="lower", vmin=-150, vmax=-50, cmap="viridis")
        axes[0, 1].set_title(f"Ground Truth ({split} #{idx_i})")
        plt.colorbar(im1, ax=axes[0, 1], fraction=0.046)
        axes[1, 1].axis("off")

        # Cols 2..: Model Predictions (row 0) & Signed Error (row 1)
        for j, ((rname, model, _, cfg, _), ds_j) in enumerate(zip(loaded, datasets)):
            x_j, _, _ = ds_j.get_batch(idx_t, device, augment=False)
            pred_j = predict_batch(model, x_j, cfg)[0].cpu().numpy()
            pred_masked = np.where(valid, pred_j, np.nan)
            err_masked = np.where(valid, pred_j - truth, np.nan)
            rmse_j = float(np.sqrt(np.nanmean((pred_j - truth)[valid] ** 2)))

            im_p = axes[0, 2 + j].imshow(pred_masked, origin="lower", vmin=-150, vmax=-50, cmap="viridis")
            axes[0, 2 + j].set_title(f"{rname}\nRMSE={rmse_j:.2f} dB")
            plt.colorbar(im_p, ax=axes[0, 2 + j], fraction=0.046)

            im_e = axes[1, 2 + j].imshow(err_masked, origin="lower", vmin=-25, vmax=25, cmap="RdBu_r")
            axes[1, 2 + j].set_title("Pred - Truth (dB)")
            plt.colorbar(im_e, ax=axes[1, 2 + j], fraction=0.046)

        for ax in axes.flat:
            ax.set_xticks([])
            ax.set_yticks([])

        fig.tight_layout()
        save_path = out / f"{split}_map_{idx_i:04d}.png"
        fig.savefig(save_path, dpi=140)
        plt.close(fig)
        print(f"Saved {save_path}")


# ---------------------------------------------------------------------------
# Training Loop & Diagnostics
# ---------------------------------------------------------------------------


def train(
    cfg: Dict[str, Any],
    out_dir: str,
    pmnet_dir: str = "",
    local_dir: Optional[str] = None,
    geom_cache: Optional[str] = None,
    variant: str = "v3",
    n_blocks: Sequence[int] = (3, 3, 27, 3),
    width: Optional[float] = 0.5,
    bn_momentum: float = 0.1,
    resume: bool = True,
    eval_only: bool = False,
    overfit_n: Optional[int] = None,
    bench_steps: Optional[int] = None,
    smoke: bool = False,
) -> Dict[str, Any]:
    set_seed(int(cfg["seed"]))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    channels = resolve_channel_names(cfg)
    in_ch = len(channels)
    out_ch = 2 if cfg["floor_method"] == "two_output" else 1

    model_kwargs = {
        "in_channels": in_ch,
        "variant": variant,
        "n_blocks": list(n_blocks),
        "width": width,
        "bn_momentum": bn_momentum,
        "out_channels": out_ch,
    }
    model = build_model(
        in_channels=in_ch,
        variant=variant,
        n_blocks=n_blocks,
        width=width,
        bn_momentum=bn_momentum,
        pmnet_dir=pmnet_dir,
        out_channels=out_ch,
        squeeze=(out_ch == 1),
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(
        f"device={device} | variant={variant} width={width} params={n_params:,} | "
        f"in_ch={in_ch} {channels} | loss={cfg['loss']} floor={cfg['floor_method']}"
    )

    if smoke:
        x = torch.randn(2, in_ch, 128, 128, device=device)
        y = torch.full((2, 128, 128), -90.0, device=device)
        v = torch.ones((2, 128, 128), dtype=torch.bool, device=device)
        loss, pred_db = apply_floor_loss(model(x), y, v, cfg)
        loss.backward()
        print(f"SMOKE OK: pred_db={tuple(pred_db.shape)} loss={loss.item():.4f}")
        return {"smoke": True, "params": n_params, "channels": channels}

    repo = cfg["hf_repo"]
    train_ds = CoverageSplit(repo, "train", cfg, local_dir=local_dir, geom_cache=geom_cache)
    val_ds = CoverageSplit(repo, "val", cfg, local_dir=local_dir, geom_cache=geom_cache)

    if bench_steps is not None:
        opt = torch.optim.AdamW(model.parameters(), lr=float(cfg["lr"]))
        bs = int(cfg["batch_size"])
        for step in range(bench_steps + 2):
            if step == 2:
                if device.type == "cuda":
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
            idx = torch.randint(0, len(train_ds), (bs,))
            x, y_db, v = train_ds.get_batch(idx, device, augment=True)
            loss, _ = apply_floor_loss(model(x), y_db, v, cfg)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        if device.type == "cuda":
            torch.cuda.synchronize()
        dt = (time.perf_counter() - t0) / bench_steps
        steps_ep = math.ceil(len(train_ds) / bs)
        print(f"BENCH: {dt*1000:.1f} ms/step ({steps_ep*dt:.1f} s/epoch @ bs={bs})")
        return {"ms_per_step": dt * 1000.0}

    opt = torch.optim.AdamW(
        model.parameters(), lr=float(cfg["lr"]), weight_decay=float(cfg["weight_decay"])
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=max(1, int(cfg["epochs"])), eta_min=float(cfg["lr"]) * 1e-2
    )

    start_ep = 1
    best_val = float("inf")
    history: List[Dict[str, Any]] = []
    last_ckpt = out / "last.pt"
    best_ckpt = out / "best.pt"

    if resume and (last_ckpt.is_file() or best_ckpt.is_file()):
        ckpt_to_load = last_ckpt if last_ckpt.is_file() else best_ckpt
        ck = torch.load(ckpt_to_load, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        if "opt" in ck:
            opt.load_state_dict(ck["opt"])
        if "sched" in ck:
            sched.load_state_dict(ck["sched"])
        start_ep = int(ck.get("epoch", 0)) + 1
        best_val = float(ck.get("best_val", best_val))
        if (out / "history.json").is_file():
            history = json.loads((out / "history.json").read_text())
        print(f"Resumed from {ckpt_to_load} at epoch {start_ep} (best_val={best_val:.3f} dB)")

    if not eval_only:
        bs = int(cfg["batch_size"])
        n_train = overfit_n if overfit_n is not None else len(train_ds)
        for ep in range(start_ep, int(cfg["epochs"]) + 1):
            t0 = time.perf_counter()
            model.train()
            perm = torch.arange(n_train) if overfit_n is not None else torch.randperm(n_train)
            tot_loss, n_steps = 0.0, 0
            for s in range(0, n_train, bs):
                idx = perm[s : s + bs]
                x, y_db, v = train_ds.get_batch(idx, device, augment=(overfit_n is None))
                loss, _ = apply_floor_loss(model(x), y_db, v, cfg)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
                tot_loss += float(loss.item())
                n_steps += 1
            sched.step()
            train_loss = tot_loss / max(n_steps, 1)

            if ep % int(cfg["eval_every"]) == 0 or ep == int(cfg["epochs"]):
                val_res = evaluate_split(model, val_ds, device, cfg)
                ov = val_res["overall"]
                val_rmse = float(ov["rmse_db"])
                if val_rmse < best_val:
                    best_val = val_rmse
                    torch.save(
                        {
                            "epoch": ep,
                            "best_val": best_val,
                            "model": model.state_dict(),
                            "model_kwargs": model_kwargs,
                            "channels": channels,
                            "cfg": cfg,
                        },
                        best_ckpt,
                    )
                torch.save(
                    {
                        "epoch": ep,
                        "best_val": best_val,
                        "model": model.state_dict(),
                        "opt": opt.state_dict(),
                        "sched": sched.state_dict(),
                        "model_kwargs": model_kwargs,
                        "channels": channels,
                        "cfg": cfg,
                    },
                    last_ckpt,
                )
                dt = time.perf_counter() - t0
                row = {
                    "epoch": ep,
                    "train_loss": train_loss,
                    "val_rmse_db": val_rmse,
                    "val_mae_db": ov["mae_db"],
                    "val_rmse_link_db": ov["rmse_link_db"],
                    "val_edge_rmse_db": ov["edge_rmse_db"],
                    "val_cov_err": ov["cov_err"],
                    "val_link_yesno_err_pct": ov["link_yesno_err_pct"],
                    "val_nosig_found_pct": ov["nosig_found_pct"],
                    "lr": opt.param_groups[0]["lr"],
                    "sec": dt,
                }
                history.append(row)
                (out / "history.json").write_text(json.dumps(history, indent=2))
                with (out / "log.csv").open("w", newline="") as f:
                    w = csv.DictWriter(f, fieldnames=list(history[0].keys()))
                    w.writeheader()
                    w.writerows(history)
                print(
                    f"ep {ep:3d}/{cfg['epochs']} | loss={train_loss:.4f} | "
                    f"val_rmse={val_rmse:5.2f} dB (best {best_val:5.2f}) | "
                    f"link={ov['rmse_link_db']:5.2f} | edge={ov['edge_rmse_db']:5.2f} | "
                    f"yesno_err={ov['link_yesno_err_pct']:4.1f}% | {dt:.1f}s"
                )

    if best_ckpt.is_file():
        ck = torch.load(best_ckpt, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])

    results: Dict[str, Any] = {
        "cfg": cfg,
        "model_kwargs": model_kwargs,
        "channels": channels,
        "params": n_params,
        "best_val_rmse_db": best_val,
        "splits": {},
    }
    for sp in ("val", "test", "ood"):
        ds = val_ds if sp == "val" else CoverageSplit(repo, sp, cfg, local_dir=local_dir, geom_cache=geom_cache)
        results["splits"][sp] = evaluate_split(model, ds, device, cfg)
        ov = results["splits"][sp]["overall"]
        print(
            f"[{sp:4s}] rmse={ov['rmse_db']:5.2f} dB | mae={ov['mae_db']:5.2f} dB | "
            f"link={ov['rmse_link_db']:5.2f} dB | edge={ov['edge_rmse_db']:5.2f} dB | "
            f"cov_err={ov['cov_err']*100:4.2f}% | yesno_err={ov['link_yesno_err_pct']:4.1f}% | "
            f"nosig_found={ov['nosig_found_pct']:4.1f}%"
        )

    (out / "results.json").write_text(json.dumps(results, indent=2))
    return results


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="AIRWISE unified training, evaluation & plotting CLI")

    # Mode selection
    p.add_argument("--plot", nargs="+", default=None, help="Plot mode: pass one or more run directories or .pt files")
    p.add_argument("--plot-split", default="ood", choices=["train", "val", "test", "ood"])
    p.add_argument("--plot-samples", type=int, default=6)
    p.add_argument("--eval-only", action="store_true", help="Skip training and evaluate out/best.pt")
    p.add_argument("--smoke", action="store_true", help="Run 1-batch forward/backward sanity check")
    p.add_argument("--overfit", type=int, default=None, help="Overfit on N maps to verify convergence")
    p.add_argument("--bench", type=int, default=None, help="Time N training steps and exit")

    # Paths & Model
    p.add_argument("--out", default="runs/default", help="Output directory for checkpoints/results or plots")
    p.add_argument("--local-dir", default=None, help="Optional local folder with <split>.npz files")
    p.add_argument("--geom-cache", default=None, help="Directory with precomputed geom_<split>.npz")
    p.add_argument("--pmnet-dir", default="", help="Optional path to external PMNet/models directory")
    p.add_argument("--variant", default="v3", choices=["v1", "v3"])
    p.add_argument("--width", type=float, default=0.5, help="Channel width multiplier (e.g. 0.5 or 1.0)")
    p.add_argument("--n-blocks", nargs=4, type=int, default=[3, 3, 27, 3])
    p.add_argument("--bn-momentum", type=float, default=0.1)
    p.add_argument("--no-resume", action="store_true", help="Start fresh even if last.pt/best.pt exists")

    # Input Channels
    p.add_argument("--distance", action="store_true", help="Include normalized 3D distance channel")
    p.add_argument("--los", action="store_true", help="Include binary Line-of-Sight channel")
    p.add_argument("--los-cont", action="store_true", help="Include continuous LoS clearance channel")
    p.add_argument("--height-edge", action="store_true", help="Include Sobel building-edge channel")
    p.add_argument("--reflection", action="store_true", help="Include 1-bounce reflection channel")
    p.add_argument("--diffraction", action="store_true", help="Include corner diffraction channel")

    # Optimization, Loss & Floor Handling
    p.add_argument("--epochs", type=int, default=BASE_CFG["epochs"])
    p.add_argument("--batch-size", type=int, default=BASE_CFG["batch_size"])
    p.add_argument("--lr", type=float, default=BASE_CFG["lr"])
    p.add_argument("--loss", default="mse", choices=["mse", "l1", "huber", "combo"])
    p.add_argument("--huber-delta", type=float, default=5.0, help="Huber transition delta in dB")
    p.add_argument("--combo-weights", nargs=4, type=float, default=[0.4, 0.1, 0.2, 0.3])
    p.add_argument("--grad-weight", type=float, default=0.0, help="Extra Sobel gradient loss weight")
    p.add_argument("--edge-weight", type=float, default=1.0, help="Pixel weight on sharp >=3 dB transitions")
    p.add_argument(
        "--floor-method",
        default="none",
        choices=["none", "truncate", "censor", "two_output", "asymmetric", "reweight"],
    )
    p.add_argument("--floor-clip", type=float, default=None)
    p.add_argument("--asymmetric-weight", type=float, default=3.0)
    p.add_argument("--reweight-floor", type=float, default=0.25)
    p.add_argument("--eval-every", type=int, default=1)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.plot is not None:
        run_plotting(
            run_dirs=args.plot,
            split=args.plot_split,
            n_samples=args.plot_samples,
            out_dir=args.out,
            local_dir=args.local_dir,
            geom_cache=args.geom_cache,
            pmnet_dir=args.pmnet_dir,
        )
        return

    cfg = dict(BASE_CFG)
    cfg.update(
        {
            "use_distance": args.distance,
            "use_los": args.los,
            "use_los_cont": args.los_cont,
            "use_height_edge": args.height_edge,
            "use_reflection": args.reflection,
            "use_diffraction": args.diffraction,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "loss": args.loss,
            "huber_delta": args.huber_delta,
            "combo_weights": list(args.combo_weights),
            "grad_weight": args.grad_weight,
            "edge_weight": args.edge_weight,
            "floor_method": args.floor_method,
            "floor_clip": args.floor_clip,
            "asymmetric_weight": args.asymmetric_weight,
            "reweight_floor": args.reweight_floor,
            "eval_every": args.eval_every,
            "seed": args.seed,
        }
    )
    train(
        cfg=cfg,
        out_dir=args.out,
        pmnet_dir=args.pmnet_dir,
        local_dir=args.local_dir,
        geom_cache=args.geom_cache,
        variant=args.variant,
        n_blocks=args.n_blocks,
        width=args.width,
        bn_momentum=args.bn_momentum,
        resume=not args.no_resume,
        eval_only=args.eval_only,
        overfit_n=args.overfit,
        bench_steps=args.bench,
        smoke=args.smoke,
    )


if __name__ == "__main__":
    main()
