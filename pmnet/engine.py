"""
Losses, training loop and evaluation metrics. Same procedure as Yessine's RMTransformer study (his notebook
rmtransformer_loss_and_size_study.ipynb), so that PMNet is trained and measured exactly like the other architectures.

Losses (cfg["loss"]), on the valid cells, path gain on the [0, 1] scale:
    mse, l1, huber (huber_delta), combo = 0.4 L1 + 0.1 MSE + 0.2 (1 - SSIM) + 0.3 Sobel gradient L1
Treatment of the no-signal cells (cfg["floor_method"]), target -150 dB = no ray arrived:
    none        plain loss
    truncate    every target below floor_threshold_db (-130 dB) becomes -130 dB
    censor      a no-signal cell only asks for "any value <= -130 dB"
    asymmetric  overestimating a weak cell (< weak_db) costs asym_factor times more
Optional edge weighting (cfg["edge_weight"] != 1): cells near sharp changes of the ray traced map count more.
"""
import json
import math
import random
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from channels import db_to_unit, make_inputs, sobel, unit_to_db
from data import prepare_batch

try:
    from tqdm.auto import tqdm
except ImportError:              # progress bars are optional
    tqdm = None

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.backends.cudnn.benchmark = True
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
AMP_DTYPE = torch.bfloat16 if DEVICE.type == "cuda" and torch.cuda.is_bf16_supported() else torch.float16


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def amp_autocast(cfg):
    return torch.autocast(device_type=DEVICE.type, dtype=AMP_DTYPE, enabled=cfg["amp"] and DEVICE.type == "cuda")


# ------------------------------------------------------------------------------------------------------------ losses
def masked_mean(values, m):
    """Mean of `values` over the cells where the mask m is 1."""
    return (values * m).sum() / m.sum().clamp_min(1.0)


def gaussian_window(size=11, sigma=1.5, device=None):
    ax = torch.arange(size, dtype=torch.float32, device=device) - (size - 1) / 2
    g = torch.exp(-ax ** 2 / (2 * sigma ** 2))
    g = g / g.sum()
    return (g[:, None] * g[None, :])[None, None]


def ssim_map(x, y, size=11, sigma=1.5, data_range=1.0):
    """Local SSIM of every cell of two (B, H, W) maps."""
    w = gaussian_window(size, sigma, x.device)
    pad = size // 2
    blur = lambda t: F.conv2d(F.pad(t[:, None], (pad, pad, pad, pad), mode="replicate"), w)[:, 0]
    mu_x, mu_y = blur(x), blur(y)
    var_x = blur(x * x) - mu_x ** 2
    var_y = blur(y * y) - mu_y ** 2
    cov = blur(x * y) - mu_x * mu_y
    c1, c2 = (0.01 * data_range) ** 2, (0.03 * data_range) ** 2
    return ((2 * mu_x * mu_y + c1) * (2 * cov + c2)) / ((mu_x ** 2 + mu_y ** 2 + c1) * (var_x + var_y + c2))


def masked_loss(pred, y, valid, cfg, weight=None):
    """Training loss over the valid cells. pred and y: (B, H, W) path gain on the [0, 1] scale.
    weight: optional (B, H, W) weight of every cell for the pixel terms (L1, MSE, Huber)."""
    m = valid.float()
    pixel_mean = lambda values: masked_mean(values if weight is None else values * weight, m)
    kind = cfg["loss"]
    if kind == "mse":
        return pixel_mean((pred - y) ** 2)
    if kind == "l1":
        return pixel_mean((pred - y).abs())
    if kind == "huber":
        return pixel_mean(F.huber_loss(pred, y, reduction="none", delta=cfg["huber_delta"]))
    if kind == "combo":
        w = cfg["loss_weights"]
        total = pred.new_zeros(())
        if w.get("l1", 0):
            total = total + w["l1"] * pixel_mean((pred - y).abs())
        if w.get("mse", 0):
            total = total + w["mse"] * pixel_mean((pred - y) ** 2)
        if w.get("ssim", 0):
            filled = torch.where(valid, pred, y)
            total = total + w["ssim"] * masked_mean(1.0 - ssim_map(filled, y), m)
        if w.get("grad", 0):
            inner = -F.max_pool2d(-m[:, None], 3, 1, 1)[:, 0]
            gx_p, gy_p = sobel(pred)
            gx_t, gy_t = sobel(y)
            total = total + w["grad"] * masked_mean((gx_p - gx_t).abs() + (gy_p - gy_t).abs(), inner)
        return total
    raise ValueError(f"unknown loss {kind!r}")


def no_signal(y, cfg):
    """Cells whose target is at the floor (-150 dB): no ray reached them."""
    return y <= db_to_unit(cfg["floor_db"] + 1e-3, cfg)


def near_edges(gain_db, valid, cfg):
    """Valid cells within edge_width cells of a sharp change (>= edge_threshold_db per cell) of a (B, H, W) path gain
    map in dB. The map is clipped at floor_threshold_db first, so the no-signal cells do not create edges."""
    gx, gy = sobel(gain_db.clamp_min(cfg["floor_threshold_db"]))
    inner = -F.max_pool2d(-valid.float()[:, None], 3, 1, 1)[:, 0] > 0           # valid cells with 8 valid neighbours
    edge = inner & (torch.sqrt(gx ** 2 + gy ** 2) >= cfg["edge_threshold_db"])
    w = cfg["edge_width"]
    return valid & (F.max_pool2d(edge.float()[:, None], 2 * w + 1, 1, w)[:, 0] > 0)


def edge_weight_map(y, valid, cfg):
    """Per-cell weight of the edge-weighted loss (None when edge_weight is 1). y: target on the [0, 1] scale."""
    if cfg.get("edge_weight", 1.0) == 1.0:
        return None
    near = near_edges(unit_to_db(y, cfg), valid, cfg)
    return 1.0 + (cfg["edge_weight"] - 1.0) * near.float()


def training_loss(out, y, valid, cfg):
    """Loss of one batch with the selected treatment of the no-signal cells and the optional edge weighting."""
    method = cfg.get("floor_method", "none")
    tau = db_to_unit(cfg["floor_threshold_db"], cfg)                  # -130 dB on the [0, 1] scale
    edge_w = edge_weight_map(y, valid, cfg)                           # None unless edge_weight != 1
    if method == "none":
        return masked_loss(out, y, valid, cfg, edge_w)
    if method == "truncate":                                          # every target below tau becomes tau
        return masked_loss(out, y.clamp_min(tau), valid, cfg, edge_w)
    if method == "censor":                                            # no-signal cell: target "any value <= tau"
        target = torch.where(no_signal(y, cfg), torch.clamp(out.detach(), max=tau), y)
        return masked_loss(out, target, valid, cfg, edge_w)
    if method == "asymmetric":                                        # overestimating a weak signal costs more
        weak = y < db_to_unit(cfg["weak_db"], cfg)
        over = out.detach() > y
        weight = 1.0 + (cfg["asym_factor"] - 1.0) * (weak & over).float()
        return masked_loss(out, y, valid, cfg, weight if edge_w is None else weight * edge_w)
    raise ValueError(f"unknown floor_method {method!r}")


# -------------------------------------------------------------------------------------------------------- evaluation
def model_predictor(model, cfg):
    """predict(heights, station, altitude) -> path gain in dB (B, H, W)."""
    low = db_to_unit(cfg["floor_threshold_db"], cfg) if cfg.get("floor_method") == "truncate" else 0.0

    @torch.no_grad()
    def predict(heights, station, altitude):
        x, _ = make_inputs(heights, station, altitude, cfg)
        with amp_autocast(cfg):
            out = model(x).float()
        return unit_to_db(out.clamp(low, 1.0), cfg)
    return predict


def coverage_boundary(cov, valid, width):
    """Valid cells with both covered and uncovered valid cells within `width` cells (Chebyshev distance)."""
    k = 2 * width + 1
    hi = F.max_pool2d(torch.where(valid, cov, -1.0)[:, None], k, 1, width)[:, 0]      # max over valid neighbours
    lo = -F.max_pool2d(torch.where(valid, -cov, -2.0)[:, None], k, 1, width)[:, 0]    # min over valid neighbours
    return valid & (hi == 1) & (lo == 0)


@torch.no_grad()
def evaluate(predict, split, cfg, indices=None):
    """Per map error sums and metrics of predict() on the maps `indices` of a split (all maps by default)."""
    idx_all = np.arange(len(split)) if indices is None else np.asarray(indices)
    thr, w = cfg["coverage_thresholds_db"], cfg["boundary_width"]
    link = cfg.get("floor_threshold_db", -130.0)
    acc = {k: [] for k in ("n", "sse", "sae", "se", "n_sig", "sse_sig", "sse_link", "n_nosig", "nosig_link",
                           "nosig_low", "n_edge", "sse_edge")}
    for t in thr:
        acc.update({f"cov_wrong@{t:g}": [], f"bnd_n@{t:g}": [], f"bnd_sse@{t:g}": []})
    for s in range(0, len(idx_all), cfg["eval_batch_size"]):
        h, st, alt, tgt = split.batch(idx_all[s:s + cfg["eval_batch_size"]], DEVICE)
        pred = predict(h, st, alt)
        tgt = tgt.clamp_min(cfg["floor_db"])
        valid = h < alt.view(-1, 1, 1) - 0.5
        m = valid.float()
        err = (pred - tgt) * m
        sig = m * (tgt > cfg["floor_db"] + 1e-3).float()
        acc["n"].append(m.sum((1, 2)))
        acc["sse"].append((err ** 2).sum((1, 2)))
        acc["sae"].append(err.abs().sum((1, 2)))
        acc["se"].append(err.sum((1, 2)))
        acc["n_sig"].append(sig.sum((1, 2)))
        acc["sse_sig"].append((err ** 2 * sig).sum((1, 2)))
        err_link = (pred.clamp_min(link) - tgt.clamp_min(link)) * m
        nosig = m - sig
        acc["sse_link"].append((err_link ** 2).sum((1, 2)))
        acc["n_nosig"].append(nosig.sum((1, 2)))
        acc["nosig_link"].append((nosig * (pred >= thr[-1]).float()).sum((1, 2)))
        acc["nosig_low"].append((nosig * (pred <= link + 0.01).float()).sum((1, 2)))
        near = near_edges(tgt, valid, cfg).float()
        acc["n_edge"].append(near.sum((1, 2)))
        acc["sse_edge"].append((err_link ** 2 * near).sum((1, 2)))
        for t in thr:
            cov_t, cov_p = (tgt >= t).float(), (pred >= t).float()
            band = coverage_boundary(cov_t, valid, w).float()
            acc[f"cov_wrong@{t:g}"].append(((cov_t != cov_p).float() * m).sum((1, 2)))
            acc[f"bnd_n@{t:g}"].append(band.sum((1, 2)))
            acc[f"bnd_sse@{t:g}"].append((err ** 2 * band).sum((1, 2)))
    res = {k: torch.cat(v).double().cpu().numpy() for k, v in acc.items()}
    n = np.maximum(res["n"], 1)
    res.update(idx=idx_all, rmse_db=np.sqrt(res["sse"] / n), mae_db=res["sae"] / n,
               rmse_link_db=np.sqrt(res["sse_link"] / n),
               family=split.family[idx_all], altitude=split.altitude.numpy()[idx_all],
               source=split.source[idx_all], rt_time=split.rt_time[idx_all])
    return res


def summarize(res, cfg, mask=None):
    """Scalar metrics of an evaluate() result (optionally of the maps where mask is True)."""
    r = res if mask is None else {k: (v[mask] if isinstance(v, np.ndarray) and len(v) == len(mask) else v)
                                  for k, v in res.items()}
    N = r["n"].sum()
    out = dict(maps=len(r["n"]), rmse_db=r["rmse_db"].mean(), rmse_db_pooled=np.sqrt(r["sse"].sum() / N),
               mae_db=r["sae"].sum() / N, bias_db=r["se"].sum() / N,
               rmse_signal_db=np.sqrt(r["sse_sig"].sum() / max(r["n_sig"].sum(), 1)))
    out["nrmse"] = out["rmse_db_pooled"] / (cfg["max_db"] - cfg["floor_db"])
    out["rmse_link_db"] = r["rmse_link_db"].mean()
    n_nosig = max(r["n_nosig"].sum(), 1)
    out["no_signal_false_link"] = r["nosig_link"].sum() / n_nosig
    out["no_signal_detected"] = r["nosig_low"].sum() / n_nosig
    n_edge = r["n_edge"].sum()
    out["edge_rmse_db"] = np.sqrt(r["sse_edge"].sum() / max(n_edge, 1))
    out["non_edge_rmse_db"] = np.sqrt((r["sse_link"].sum() - r["sse_edge"].sum()) / max(N - n_edge, 1))
    for t in cfg["coverage_thresholds_db"]:
        out[f"cov_err@{t:g}"] = r[f"cov_wrong@{t:g}"].sum() / N
        out[f"boundary_rmse@{t:g}"] = np.sqrt(r[f"bnd_sse@{t:g}"].sum() / max(r[f"bnd_n@{t:g}"].sum(), 1))
    return {k: float(v) for k, v in out.items()}


def group_rmse(res, cfg):
    """RMSE (dB, mean over maps) per city family and per altitude."""
    return dict(family={f: summarize(res, cfg, mask=res["family"] == f)["rmse_db"] for f in np.unique(res["family"])},
                altitude={f"{a:g} m": summarize(res, cfg, mask=res["altitude"] == a)["rmse_db"]
                          for a in np.unique(res["altitude"])})


@torch.no_grad()
def prediction_time_ms(predict, split, batch_sizes=(1, 32), n_iter=30, warmup=5):
    """Milliseconds per map, from inputs on the GPU to the path gain map in dB."""
    out = {}
    for bs in batch_sizes:
        h, st, alt, _ = split.batch(np.arange(min(bs, len(split))), DEVICE)
        for _ in range(warmup):
            predict(h, st, alt)
        if DEVICE.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(n_iter):
            predict(h, st, alt)
        if DEVICE.type == "cuda":
            torch.cuda.synchronize()
        out[f"batch {bs}"] = 1e3 * (time.perf_counter() - t0) / (n_iter * len(h))
    return out


# ---------------------------------------------------------------------------------------------------------- training
def make_optimizer(model, cfg):
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        (no_decay if p.ndim < 2 else decay).append(p)
    return torch.optim.AdamW([dict(params=decay, weight_decay=cfg["weight_decay"]),
                              dict(params=no_decay, weight_decay=0.0)], lr=cfg["lr"])


def warmup_cosine(total_steps, cfg):
    """Learning rate factor: linear warm-up over warmup_steps, then cosine decay from lr to min_lr."""
    lr, min_lr, warm = cfg["lr"], cfg["min_lr"], cfg["warmup_steps"]

    def factor(step):
        if step < warm:
            return (step + 1) / warm
        t = min(1.0, (step - warm) / max(1, total_steps - warm))
        return (min_lr + 0.5 * (lr - min_lr) * (1 + math.cos(math.pi * t))) / lr
    return factor


def train(model, train_set, val_set, cfg, run_dir, resume=True):
    """Train for cfg["epochs"] epochs. Writes run_dir/config.json, history.json, last.pt (to resume) and best.pt
    (best validation cfg["select_metric"]). An interrupted run resumes from last.pt."""
    bs = cfg["batch_size"]
    steps_per_epoch = len(train_set) // bs
    total = steps_per_epoch * cfg["epochs"]
    opt = make_optimizer(model, cfg)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, warmup_cosine(total, cfg))
    scaler = torch.amp.GradScaler("cuda", enabled=cfg["amp"] and DEVICE.type == "cuda" and AMP_DTYPE == torch.float16)
    start, best, history = 0, float("inf"), []
    last, best_path = run_dir / "last.pt", run_dir / "best.pt"
    select = cfg["select_metric"]
    if resume and last.exists():
        ck = torch.load(last, map_location=DEVICE, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        scaler.load_state_dict(ck["scaler"])
        start, best, history = ck["epoch"], ck["best"], ck["history"]
        print(f"resumed from {last} after epoch {start} (best validation {select} {best:.3f} dB)")
    (run_dir / "config.json").write_text(json.dumps(cfg, indent=2, default=list))
    val_idx = None if cfg["max_val_maps"] is None else np.linspace(0, len(val_set) - 1, cfg["max_val_maps"]).astype(int)
    span = cfg["max_db"] - cfg["floor_db"]
    print(f"{len(train_set)} training maps, {steps_per_epoch} steps per epoch, {total} steps in total")

    for epoch in range(start, cfg["epochs"]):
        t0 = time.time()
        seed_everything(cfg["seed"] + epoch)                   # same order and augmentation when resuming
        perm = torch.randperm(len(train_set))
        model.train()
        loss_sum = torch.zeros((), device=DEVICE)
        steps = range(steps_per_epoch)
        if tqdm is not None:
            steps = tqdm(steps, desc=f"epoch {epoch + 1}/{cfg['epochs']}", leave=False)
        for b in steps:
            x, y, valid = prepare_batch(*train_set.batch(perm[b * bs:(b + 1) * bs], DEVICE), cfg,
                                        augment=cfg["augment"])
            with amp_autocast(cfg):
                out = model(x)
            loss = training_loss(out.float(), y, valid, cfg)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"loss is {loss.item()} at epoch {epoch + 1}, step {b}")
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
            scaler.step(opt)
            scaler.update()
            sched.step()
            loss_sum += loss.detach()
            if tqdm is not None and b % 50 == 0:
                steps.set_postfix(loss=f"{loss.item():.2e}", lr=f"{sched.get_last_lr()[0]:.1e}")
        train_loss = loss_sum.item() / steps_per_epoch

        model.eval()
        val = summarize(evaluate(model_predictor(model, cfg), val_set, cfg, val_idx), cfg)
        entry = dict(epoch=epoch + 1, train_loss=train_loss, lr=sched.get_last_lr()[0], time_s=time.time() - t0,
                     **{f"val_{k}": v for k, v in val.items() if k != "maps"})
        if cfg["loss"] == "mse":
            entry["train_rmse_db"] = math.sqrt(train_loss) * span   # on augmented training batches, in train mode
        history.append(entry)
        if val[select] < best:
            best = val[select]
            torch.save(dict(model=model.state_dict(), cfg=cfg, epoch=epoch + 1, val=val), best_path)
        torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(),
                        scaler=scaler.state_dict(), epoch=epoch + 1, best=best, history=history, cfg=cfg), last)
        (run_dir / "history.json").write_text(json.dumps(history, indent=2))
        t_cov = cfg["coverage_thresholds_db"][-1]
        print(f"epoch {epoch + 1:3d}/{cfg['epochs']} | train loss {train_loss:.3e} | val RMSE {val['rmse_db']:.3f} dB "
              f"(MAE {val['mae_db']:.3f}, cov err@{t_cov:g} {val[f'cov_err@{t_cov:g}']:.3%}) | lr {entry['lr']:.1e} | "
              f"{entry['time_s']:.0f} s" + ("  *best*" if val[select] == best else ""))
    return history
