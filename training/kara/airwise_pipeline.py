"""
Training and evaluation code of training/architecture_comparison.ipynb (sections 1 to 9), copied cell by cell
without any change; only the configuration cell is replaced by an import of kara_config.py.
Generated file: change the notebook, not this file. Importing it loads the data and the reflection and diffraction
maps (computed once if missing), so run_kara.py imports it only when there is something to train.
"""


# ====================================================================================================
# notebook section: 1. Setup  (cell 2)
# ====================================================================================================
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from tqdm.auto import tqdm
except ImportError:              # progress bars are optional
    tqdm = None

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.backends.cudnn.benchmark = True
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
# bf16 needs no loss scaling. Older GPUs without bf16 fall back to fp16 with a GradScaler.
AMP_DTYPE = torch.bfloat16 if DEVICE.type == "cuda" and torch.cuda.is_bf16_supported() else torch.float16

print("torch", torch.__version__, "| device:", DEVICE,
      f"({torch.cuda.get_device_name(0)}, AMP {AMP_DTYPE})" if DEVICE.type == "cuda" else "(no GPU found)")


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

import pandas as pd
try:
    from scipy.ndimage import label as cc_label
    from skimage.measure import find_contours, approximate_polygon
except ImportError:                                      # needed for the reflection / diffraction maps (section 4)
    import subprocess, sys
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "scikit-image", "scipy"])
    from scipy.ndimage import label as cc_label
    from skimage.measure import find_contours, approximate_polygon


# ====================================================================================================
# configuration: kara_config.py replaces the CFG cell (cell 3)
# ====================================================================================================
from kara_config import CFG, ARCH_SETTINGS, MODEL_ZOO, SEEDS

if CFG["quick_test"]:
    CFG.update(epochs=2, max_train_maps=64, max_val_maps=32, warmup_steps=4)
    CFG["study_dir"] += "_quicktest"

STUDY_DIR = Path(CFG["study_dir"])
STUDY_DIR.mkdir(parents=True, exist_ok=True)
seed_everything(CFG["seed"])


# ====================================================================================================
# notebook section: 2. Data  (cell 5)
# ====================================================================================================
# The dataset repository is private: a Hugging Face token with access is required (hf auth login),
# unless CFG["data_dir"] points to a folder that already holds the .npz files.
paths = {}
for split in CFG["splits"]:
    if CFG["data_dir"] is not None:
        paths[split] = Path(CFG["data_dir"]) / f"{split}.npz"
    else:
        from huggingface_hub import hf_hub_download
        paths[split] = Path(hf_hub_download(CFG["repo_id"], f"{split}.npz", repo_type="dataset",
                                            revision=CFG["revision"]))
    print(f"{split:5s} {paths[split]}  ({paths[split].stat().st_size / 1e6:.0f} MB)")


# ====================================================================================================
# notebook section: 2. Data  (cell 6)
# ====================================================================================================
class CoverageSplit:
    """One split held in CPU memory as torch tensors. Height maps are stored once per scene and paired with the
    maps through scene_idx, so the train split takes about 0.9 GB."""

    def __init__(self, path, name):
        self.name = name
        with np.load(path) as d:
            self.heights = torch.from_numpy(np.ascontiguousarray(d["heights"], dtype=np.float32))
            self.scene_idx = torch.from_numpy(np.ascontiguousarray(d["scene_idx"], dtype=np.int64))
            self.station = torch.from_numpy(np.ascontiguousarray(d["station_pos"], dtype=np.float32))
            self.altitude = torch.from_numpy(np.ascontiguousarray(d["altitude"], dtype=np.float32))
            self.target = torch.from_numpy(np.ascontiguousarray(d["target_db"], dtype=np.float32))
            self.rt_time = np.asarray(d["rt_time"], dtype=np.float32)
            self.scene_names = d["scene_names"].astype(str)
            self.scene_source = (d["scene_source"].astype(str) if "scene_source" in d.files
                                 else np.full(len(self.scene_names), "unknown"))
        si = self.scene_idx.numpy()
        self.family = np.array([n.rsplit("_", 1)[0] for n in self.scene_names])[si]   # per map
        self.source = self.scene_source[si]                                         # per map

    def __len__(self):
        return len(self.target)

    def batch(self, idx, device):
        """heights (B,H,W), station (B,3), altitude (B,), target_db (B,H,W) of the maps idx, on device."""
        idx = torch.as_tensor(np.asarray(idx), dtype=torch.long)
        return (self.heights[self.scene_idx[idx]].to(device, non_blocking=True),
                self.station[idx].to(device, non_blocking=True),
                self.altitude[idx].to(device, non_blocking=True),
                self.target[idx].to(device, non_blocking=True))

    def __repr__(self):
        fams, counts = np.unique(self.family, return_counts=True)
        return (f"{self.name}: {len(self.scene_names)} scenes, {len(self)} maps, "
                f"maps per family {dict(zip(fams.tolist(), counts.tolist()))}")


# ====================================================================================================
# notebook section: 2. Data  (cell 7)
# ====================================================================================================
data = {s: CoverageSplit(paths[s], s) for s in CFG["splits"]}
train_set, val_set, test_set, ood_set = (data[s] for s in ("train", "val", "test", "ood"))
for d in data.values():
    print(d)


# ====================================================================================================
# notebook section: 3. Inputs  (cell 9)
# ====================================================================================================
WAVELENGTH = 299_792_458.0 / CFG["freq_hz"]


def db_to_unit(db, cfg=CFG):
    return (db - cfg["floor_db"]) / (cfg["max_db"] - cfg["floor_db"])


def unit_to_db(u, cfg=CFG):
    return u * (cfg["max_db"] - cfg["floor_db"]) + cfg["floor_db"]


def free_space_gain_db(d):
    return 20.0 * torch.log10(WAVELENGTH / (4.0 * math.pi * d))


def plane_geometry(heights, station, altitude):
    """dx, dy (B,H,W) from the station to every cell centre, and the 3D distance to the drone plane."""
    B, H, W = heights.shape
    dev = heights.device
    xs = torch.arange(W, device=dev, dtype=torch.float32) - (W - 1) / 2     # x of column j = j - 63.5
    ys = torch.arange(H, device=dev, dtype=torch.float32) - (H - 1) / 2     # y of row i    = i - 63.5
    dx = xs.view(1, 1, W) - station[:, 0].view(B, 1, 1)
    dy = ys.view(1, H, 1) - station[:, 1].view(B, 1, 1)
    dz = (altitude - station[:, 2]).view(B, 1, 1)
    d3 = torch.sqrt(dx ** 2 + dy ** 2 + dz ** 2).clamp_min(1.0)
    return dx.expand(B, H, W), dy.expand(B, H, W), d3


def los_clearance(heights, station, altitude, cfg=CFG):
    """Clearance (m) of every cell: smallest height above the surface of the segment from the station to the centre of
    the cell at the drone altitude (> 0: line of sight). The surface height is read (bilinear) at los_samples points
    along each segment."""
    B, H, W = heights.shape
    dev = heights.device
    t = torch.linspace(0, 1, cfg["los_samples"] + 2, device=dev)[1:-1].view(1, -1, 1, 1)     # (1, K, 1, 1)
    xs = (torch.arange(W, device=dev, dtype=torch.float32) - (W - 1) / 2).view(1, 1, 1, W)
    ys = (torch.arange(H, device=dev, dtype=torch.float32) - (H - 1) / 2).view(1, 1, H, 1)
    sx, sy, sz = (station[:, k].view(B, 1, 1, 1) for k in range(3))
    px = sx + t * (xs - sx)                                                 # (B, K, 1, W)
    py = sy + t * (ys - sy)                                                 # (B, K, H, 1)
    pz = sz + t * (altitude.view(B, 1, 1, 1) - sz)                         # (B, K, 1, 1)
    grid = torch.stack(torch.broadcast_tensors(px / (W / 2), py / (H / 2)), dim=-1)    # (B, K, H, W, 2) in [-1, 1]
    K = t.shape[1]
    surface = F.grid_sample(heights[:, None], grid.view(B, K * H, W, 2), mode="bilinear", padding_mode="border",
                            align_corners=False).view(B, K, H, W)
    return (pz - surface).amin(dim=1)


def line_of_sight(heights, station, altitude, cfg=CFG):
    """1 where the segment from the station to the cell stays above the surface (clearance > 0), else 0."""
    return (los_clearance(heights, station, altitude, cfg) > 0).float()


SOBEL_KERNELS = torch.stack([torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]) / 8.0,
                             torch.tensor([[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]]) / 8.0])[:, None]


def edge_magnitude(img):
    """Edge strength of a (B, H, W) map: magnitude of its Sobel derivatives (3 x 3 convolution, borders replicated)."""
    g = F.conv2d(F.pad(img[:, None], (1, 1, 1, 1), mode="replicate"), SOBEL_KERNELS.to(img))
    return torch.sqrt(g[:, 0] ** 2 + g[:, 1] ** 2)


GEOMETRY_MAPS = dict(index={}, reflection=None, diffraction=None,    # filled by load_geometry_maps (section 14)
                     bounce=None)                                     # filled by load_bounce_maps (section 15)


def geometry_key(height_sum, station_row, altitude_value):
    """Identifies a map by its scene (sum of its height map), its station position and its altitude."""
    return (round(float(height_sum)), *(round(float(v), 3) for v in station_row[:3]), round(float(altitude_value), 2))


def load_geometry_maps(files_and_splits):
    """Registers the precomputed reflection and diffraction maps (dataset-generation/make_geometry_maps.py) of the
    given (file, split) pairs, so that make_inputs can look them up for any batch."""
    refl, diff, offset = [], [], 0
    for path, split in files_and_splits:
        with np.load(path) as g:
            assert len(g["altitude"]) == len(split) and np.allclose(g["altitude"], split.altitude.numpy()), path
            refl.append(torch.from_numpy(g["reflection"]))
            diff.append(torch.from_numpy(g["diffraction"]))
        sums = split.heights.double().sum((1, 2))[split.scene_idx].numpy()
        stations, alts = split.station.numpy(), split.altitude.numpy()
        for k in range(len(split)):
            GEOMETRY_MAPS["index"][geometry_key(sums[k], stations[k], alts[k])] = offset + k
        offset += len(split)
    GEOMETRY_MAPS["reflection"], GEOMETRY_MAPS["diffraction"] = torch.cat(refl), torch.cat(diff)


def load_bounce_maps(files_and_splits):
    """Registers the precomputed multi-bounce maps (dataset-generation/make_bounce_maps.py): minimum number of
    reflections needed to reach every cell, 0..8, 255 = not reached. The rows follow the same index as
    load_geometry_maps (same splits, same order)."""
    orders, offset = [], 0
    for path, split in files_and_splits:
        with np.load(path) as g:
            assert len(g["altitude"]) == len(split) and np.allclose(g["altitude"], split.altitude.numpy()), path
            orders.append(torch.from_numpy(g["order"]))
        sums = split.heights.double().sum((1, 2))[split.scene_idx].numpy()
        stations, alts = split.station.numpy(), split.altitude.numpy()
        for k in range(len(split)):
            row = GEOMETRY_MAPS["index"].setdefault(geometry_key(sums[k], stations[k], alts[k]), offset + k)
            assert row == offset + k, "load the bounce maps with the same splits, in the same order, as load_geometry_maps"
        offset += len(split)
    GEOMETRY_MAPS["bounce"] = torch.cat(orders)


def make_inputs(heights, station, altitude, cfg=CFG):
    """Model input (B, C, H, W) and validity mask (B, H, W) for one batch."""
    B, H, W = heights.shape
    dx, dy, d3 = plane_geometry(heights, station, altitude)
    alt = altitude.view(B, 1, 1)
    valid = heights < alt - 0.5
    hs = cfg["height_scale"]
    cache = {}

    def clearance_m():                                                 # computed once, even if several channels use it
        if "clearance" not in cache:
            cache["clearance"] = los_clearance(heights, station, altitude, cfg)
        return cache["clearance"]

    def los_map():
        return (clearance_m() > 0).float()

    def geometry_rows():                                               # rows of this batch in GEOMETRY_MAPS
        if "rows" not in cache:
            sums = heights.double().sum((1, 2)).cpu().numpy()
            stations, alts = station.cpu().numpy(), altitude.cpu().numpy()
            keys = [geometry_key(sums[b], stations[b], alts[b]) for b in range(B)]
            missing = [k for k in keys if k not in GEOMETRY_MAPS["index"]]
            if missing:
                raise KeyError(f"no precomputed reflection / diffraction map for {len(missing)} maps of the batch: "
                               "run load_geometry_maps / load_bounce_maps first (sections 14 and 15)")
            cache["rows"] = torch.tensor([GEOMETRY_MAPS["index"][k] for k in keys])
        return cache["rows"]

    def bounce_map(limit):                     # 1 = line of sight, lower with each reflection, 0 = not reached
        n = GEOMETRY_MAPS["bounce"][geometry_rows()].to(heights.device).float()
        return torch.where(n <= limit, 1 - n / (limit + 1), torch.zeros_like(n))

    channels = dict(
        height=lambda: heights / hs,
        rel_height=lambda: (alt - heights) / hs,
        valid=lambda: valid.float(),
        tx=lambda: torch.exp(-(dx ** 2 + dy ** 2) / (2 * cfg["tx_sigma"] ** 2)),
        fspl=lambda: db_to_unit(free_space_gain_db(d3), cfg),
        tx_z=lambda: (station[:, 2] / hs).view(B, 1, 1).expand(B, H, W),
        altitude=lambda: (alt / hs).expand(B, H, W),
        los=lambda: los_map(),
        los_edge=lambda: edge_magnitude(los_map()),
        height_edge=lambda: edge_magnitude(heights / hs),
        clearance=lambda: (clearance_m() / hs).clamp(-1.0, 1.0),
        reflection=lambda: GEOMETRY_MAPS["reflection"][geometry_rows()].to(heights.device).float() / 3,
        diffraction=lambda: GEOMETRY_MAPS["diffraction"][geometry_rows()].to(heights.device).float() / 255,
        bounce2=lambda: bounce_map(2),
        bounce8=lambda: bounce_map(8),
    )
    x = torch.stack([channels[c]() for c in cfg["in_channels"]], dim=1)
    return x, valid


def augment_d4(*tensors):
    """Apply the same random rotation (k * 90 deg) and optional mirror to every sample of each (B, ..., H, W) tensor."""
    B = tensors[0].shape[0]
    ks = torch.randint(0, 4, (B,)).tolist()
    flips = torch.randint(0, 2, (B,)).tolist()
    out = [t.clone() for t in tensors]
    for b in range(B):
        for o, t in zip(out, tensors):
            v = t[b].flip(-1) if flips[b] else t[b]
            o[b] = torch.rot90(v, ks[b], dims=(-2, -1))
    return out


def prepare_batch(heights, station, altitude, target_db, augment=False, cfg=CFG):
    x, valid = make_inputs(heights, station, altitude, cfg)
    y = db_to_unit(target_db.clamp_min(cfg["floor_db"]), cfg)
    if augment:
        x, y, valid = augment_d4(x, y, valid)
    return x, y, valid


# ====================================================================================================
# notebook section: 4. Reflection and diffraction maps (method of M. Ben Mefteh)  (cell 11)
# ====================================================================================================
device = DEVICE                                    # the geometry functions below use `device`
# Reflection map: for each square, how many building walls can bounce the antenna signal to it (one bounce, mirror method).
from scipy.ndimage import label as cc_label
from skimage.measure import find_contours, approximate_polygon

def walls_of_town(H):
    """straight wall pieces of every building: start (x,y), end (x,y), outward normal, wall height"""
    lab, nb = cc_label(H > 1.0)
    segs = []
    for b in range(1, nb + 1):
        m = np.pad(lab == b, 1).astype(float)
        for c in find_contours(m, 0.5):
            poly = approximate_polygon(c, tolerance=0.8)
            for p, q in zip(poly[:-1], poly[1:]):
                ax_, ay, bx, by = p[1] - 64.5, p[0] - 64.5, q[1] - 64.5, q[0] - 64.5
                L = np.hypot(bx - ax_, by - ay)
                if L < 2: continue                                   # ignore tiny pieces
                nx, ny = -(by - ay) / L, (bx - ax_) / L
                mx, my = (ax_ + bx) / 2, (ay + by) / 2
                i, j = int(np.clip(round(my + 0.8 * ny + 63.5), 0, 127)), int(np.clip(round(mx + 0.8 * nx + 63.5), 0, 127))
                if lab[i, j] == b: nx, ny = -nx, -ny                 # make the normal point OUT of the building
                i, j = int(np.clip(round(my - 0.8 * ny + 63.5), 0, 127)), int(np.clip(round(mx - 0.8 * nx + 63.5), 0, 127))
                hb = H[i, j] if lab[i, j] == b else H[lab == b].max()
                segs.append((ax_, ay, bx, by, nx, ny, hb))
    return np.array(segs, np.float32).reshape(-1, 7)

@torch.no_grad()
def reflection_one(H, segs, sx, sy, sz, alt, steps=64):
    """one map: number of walls (0, 1, 2, 3+) that send a one-bounce ray to each square"""
    Ht = torch.as_tensor(H, device=device).float().reshape(-1)
    def blocked(x0, y0, z0, x1, y1, z1):
        hit = torch.zeros_like(x1, dtype=torch.bool)
        for t in torch.linspace(0.01, 0.99, steps, device=device):
            px, py, pz = x0 + t * (x1 - x0), y0 + t * (y1 - y0), z0 + t * (z1 - z0)
            ci = (py + 63.5).round().clamp(0, 127).long(); cj = (px + 63.5).round().clamp(0, 127).long()
            hit |= Ht[ci * 128 + cj] > pz
        return hit
    S = torch.as_tensor(segs, device=device)
    ax_, ay, bx, by, nx, ny, hb = (S[:, c, None, None] for c in range(7))
    ds = (sx - ax_) * nx + (sy - ay) * ny                            # antenna distance in front of each wall
    ii, jj = torch.meshgrid(torch.arange(128, device=device), torch.arange(128, device=device), indexing="ij")
    X, Y = (jj - 63.5).float(), (ii - 63.5).float()
    dc = (X - ax_) * nx + (Y - ay) * ny                              # square distance in front of each wall
    mx, my = sx - 2 * ds * nx, sy - 2 * ds * ny                      # mirror image of the antenna
    t = ds / (dc + ds + 1e-6)                                        # where the line mirror → square hits the wall
    Px, Py = mx + t * (X - mx), my + t * (Y - my)
    dx, dy = bx - ax_, by - ay
    u = ((Px - ax_) * dx + (Py - ay) * dy) / (dx ** 2 + dy ** 2)
    zP = sz + t * (alt - sz)                                         # height of the bounce point
    valid = torch.as_tensor(H < alt - 0.5, device=device)
    cand = (ds > 0.3) & (dc > 0.3) & (u > 0.02) & (u < 0.98) & (zP < hb) & valid
    out = torch.zeros(128 * 128, device=device)
    s_, i_, j_ = cand.nonzero(as_tuple=True)
    if len(s_):
        px0 = Px[s_, i_, j_] + 0.6 * nx[s_, 0, 0]; py0 = Py[s_, i_, j_] + 0.6 * ny[s_, 0, 0]; pz0 = zP[s_, i_, j_]
        xs, ys = X[i_, j_], Y[i_, j_]
        ok = ~blocked(torch.full_like(px0, sx), torch.full_like(px0, sy), torch.full_like(px0, sz), px0, py0, pz0) \
             & ~blocked(px0, py0, pz0, xs, ys, torch.full_like(px0, alt))
        out.index_add_(0, (i_ * 128 + j_)[ok], torch.ones(int(ok.sum()), device=device))
    return out.clamp(max=3).reshape(128, 128).to(torch.uint8).cpu().numpy()


# Diffraction map: for each square, the smallest bending angle of a path antenna -> building corner -> square
# (signal bending around a vertical building edge). 1 = path almost straight, 0 = bend of 90 degrees or more / no path.
def corners_of_town(H):
    """convex building corners: position (x, y), outward direction, building height"""
    lab, nb = cc_label(H > 1.0)
    out = []
    for b in range(1, nb + 1):
        m = np.pad(lab == b, 1).astype(float)
        hb = H[lab == b].max()
        for c in find_contours(m, 0.5):
            poly = approximate_polygon(c, tolerance=0.8)[:-1]          # closed contour, drop the repeated point
            n = len(poly)
            if n < 3: continue
            for i in range(n):
                p, q, r = poly[i - 1], poly[i], poly[(i + 1) % n]
                cx, cy = q[1] - 64.5, q[0] - 64.5
                u = np.array([q[1] - p[1], q[0] - p[0]]); v = np.array([r[1] - q[1], r[0] - q[0]])
                if np.hypot(*u) < 1.5 or np.hypot(*v) < 1.5: continue
                d = -(u / np.hypot(*u)) + (v / np.hypot(*v))            # points along the corner bisector
                if np.hypot(*d) < 1e-3: continue
                d = d / np.hypot(*d)
                for sgn in (1, -1):                                    # make it point OUT of the building
                    ox, oy = cx + sgn * 1.0 * d[0], cy + sgn * 1.0 * d[1]
                    i_, j_ = int(np.clip(round(oy + 63.5), 0, 127)), int(np.clip(round(ox + 63.5), 0, 127))
                    if lab[i_, j_] != b:
                        ix, iy = cx - sgn * 1.0 * d[0], cy - sgn * 1.0 * d[1]
                        i2, j2 = int(np.clip(round(iy + 63.5), 0, 127)), int(np.clip(round(ix + 63.5), 0, 127))
                        if lab[i2, j2] == b:                           # inside on the other side = convex corner
                            out.append((cx + sgn * 0.7 * d[0], cy + sgn * 0.7 * d[1], hb))
                        break
    return np.array(out, np.float32).reshape(-1, 3)

@torch.no_grad()
def diffraction_one(H, corners, sx, sy, sz, alt, steps=64):
    Ht = torch.as_tensor(H, device=device).float().reshape(-1)
    def hat(px, py):
        ci = (py + 63.5).round().clamp(0, 127).long(); cj = (px + 63.5).round().clamp(0, 127).long()
        return Ht[ci * 128 + cj]
    C = torch.as_tensor(corners, device=device)
    cx, cy, hc = C[:, 0], C[:, 1], C[:, 2]
    # leg 1 (antenna -> corner): lowest corner height zmin that clears every obstacle on the way
    s = torch.linspace(0.02, 0.98, steps, device=device)[:, None]
    h1 = hat(sx + s * (cx - sx), sy + s * (cy - sy))                   # (steps, K)
    zmin = (sz + (h1 - sz) / s).max(0).values                          # line height sz + s (z - sz) >= h
    ok_c = zmin <= hc
    out = torch.zeros(128 * 128, device=device)
    if not ok_c.any(): return out.reshape(128, 128).cpu().numpy().astype(np.uint8)
    cx, cy, hc, zmin = cx[ok_c], cy[ok_c], hc[ok_c], zmin[ok_c]
    ii, jj = torch.meshgrid(torch.arange(128, device=device), torch.arange(128, device=device), indexing="ij")
    X, Y = (jj - 63.5).float().reshape(-1), (ii - 63.5).float().reshape(-1)
    valid = torch.as_tensor(H < alt - 0.5, device=device).reshape(-1)
    d1 = torch.hypot(cx - sx, cy - sy)[:, None]                        # (K, 1)
    d2 = torch.hypot(X[None] - cx[:, None], Y[None] - cy[:, None])     # (K, N)
    zc = sz + d1 / (d1 + d2 + 1e-6) * (alt - sz)                       # height where the path touches the corner
    # bending angle in the top view between antenna -> corner and corner -> square
    ax_, ay = (cx - sx)[:, None] / (d1 + 1e-6), (cy - sy)[:, None] / (d1 + 1e-6)
    bx, by = (X[None] - cx[:, None]) / (d2 + 1e-6), (Y[None] - cy[:, None]) / (d2 + 1e-6)
    bend = torch.rad2deg(torch.acos((ax_ * bx + ay * by).clamp(-1, 1)))
    cand = (zc <= hc[:, None]) & (zc >= zmin[:, None]) & valid[None] & (d2 > 1.0) & (bend < 90)
    k_, n_ = cand.nonzero(as_tuple=True)
    score = torch.zeros_like(bend)
    if len(k_):
        x0, y0, z0 = cx[k_], cy[k_], zc[k_, n_]                        # leg 2 (corner -> square) must be free
        x1, y1 = X[n_], Y[n_]
        free = torch.ones_like(x0, dtype=torch.bool)
        for t in torch.linspace(0.03, 0.97, steps, device=device):
            free &= ~(hat(x0 + t * (x1 - x0), y0 + t * (y1 - y0)) > z0 + t * (alt - z0))
        score[k_[free], n_[free]] = 1 - bend[k_[free], n_[free]] / 90
    out = score.max(0).values                                          # best (straightest) corner path
    return (out * 255).round().reshape(128, 128).to(torch.uint8).cpu().numpy()


def make_geometry_file(split, path, chunk=500):
    """Reflection and diffraction maps of every map of a split, in split order; saved in parts so a stop loses little."""
    path = Path(path)
    if path.exists():
        print(f"{path.name}: already computed")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    N, heights = len(split), split.heights.numpy()
    scene, station, alt = split.scene_idx.numpy(), split.station.numpy(), split.altitude.numpy()
    walls, corners, parts, t0, done_new = {}, {}, [], time.time(), 0
    print(f"{path.name}: computing {N} maps")
    for c0 in range(0, N, chunk):
        part = path.with_name(f"{path.stem}_part{c0}.npz")
        if part.exists():
            with np.load(part) as p:
                parts.append((p["reflection"], p["diffraction"]))
            continue
        n = min(chunk, N - c0)
        refl = np.zeros((n, 128, 128), np.uint8)
        diff = np.zeros((n, 128, 128), np.uint8)
        for k in range(c0, c0 + n):
            s = int(scene[k])
            if s not in walls:
                walls[s], corners[s] = walls_of_town(heights[s]), corners_of_town(heights[s])
            sx, sy, sz = (float(v) for v in station[k])
            refl[k - c0] = reflection_one(heights[s], walls[s], sx, sy, sz, float(alt[k]))
            diff[k - c0] = diffraction_one(heights[s], corners[s], sx, sy, sz, float(alt[k]))
        np.savez(part, reflection=refl, diffraction=diff)
        parts.append((refl, diff)); done_new += n
        el = time.time() - t0
        print(f"  {c0 + n}/{N} maps | {el / 60:.1f} min | about {el / done_new * (N - c0 - n) / 60:.0f} min left", flush=True)
    np.savez(path, altitude=alt, reflection=np.concatenate([p[0] for p in parts]),
             diffraction=np.concatenate([p[1] for p in parts]))
    for c0 in range(0, N, chunk):
        path.with_name(f"{path.stem}_part{c0}.npz").unlink(missing_ok=True)
    print(f"{path.name}: done in {(time.time() - t0) / 60:.1f} min")


GEOMETRY_DIR = Path(CFG["geometry_dir"])
for s, d in data.items():
    make_geometry_file(d, GEOMETRY_DIR / f"geometry_{s}.npz")
load_geometry_maps([(GEOMETRY_DIR / f"geometry_{s}.npz", d) for s, d in data.items()])
print(f"{len(GEOMETRY_MAPS['index'])} maps registered")


# ====================================================================================================
# notebook section: 5. Models  (cell 14)
# ====================================================================================================
def drop_path(x, p, training):
    """Stochastic depth: drop the residual branch of whole samples."""
    if p == 0.0 or not training:
        return x
    keep = 1.0 - p
    mask = x.new_empty((x.shape[0],) + (1,) * (x.ndim - 1)).bernoulli_(keep)
    return x * mask / keep


class DropPath(nn.Module):
    def __init__(self, p=0.0):
        super().__init__()
        self.p = p

    def forward(self, x):
        return drop_path(x, self.p, self.training)


def conv_bn_act(cin, cout, k=3, stride=1):
    return nn.Sequential(nn.Conv2d(cin, cout, k, stride, k // 2, bias=False), nn.BatchNorm2d(cout), nn.GELU())


class SqueezeExcite(nn.Module):
    def __init__(self, ch, reduced):
        super().__init__()
        self.fc1 = nn.Conv2d(ch, reduced, 1)
        self.fc2 = nn.Conv2d(reduced, ch, 1)

    def forward(self, x):
        s = x.mean((2, 3), keepdim=True)
        return x * torch.sigmoid(self.fc2(F.silu(self.fc1(s))))


class MBConv(nn.Module):
    """MaxViT's inverted residual: pre-norm, 1x1 expand, 3x3 depthwise (stride s), SE, 1x1 project, residual."""

    def __init__(self, cin, cout, stride=1, expand=4, se_ratio=0.25, drop_path=0.0):
        super().__init__()
        hid = cout * expand
        self.norm = nn.BatchNorm2d(cin)
        self.expand = nn.Sequential(nn.Conv2d(cin, hid, 1, bias=False), nn.BatchNorm2d(hid), nn.GELU())
        self.dw = nn.Sequential(nn.Conv2d(hid, hid, 3, stride, 1, groups=hid, bias=False), nn.BatchNorm2d(hid),
                                nn.GELU())
        self.se = SqueezeExcite(hid, max(8, int(cout * se_ratio)))
        self.project = nn.Conv2d(hid, cout, 1)
        if stride == 1 and cin == cout:
            self.shortcut = nn.Identity()
        else:
            self.shortcut = nn.Sequential(nn.AvgPool2d(stride) if stride > 1 else nn.Identity(), nn.Conv2d(cin, cout, 1))
        self.drop_path = DropPath(drop_path)

    def forward(self, x):
        return self.shortcut(x) + self.drop_path(self.project(self.se(self.dw(self.expand(self.norm(x))))))


class RelPosAttention(nn.Module):
    """Multi-head self-attention over the size x size tokens of one partition, with a learned relative position bias."""

    def __init__(self, dim, size, head_dim=32):
        super().__init__()
        assert dim % head_dim == 0, f"dim {dim} is not a multiple of head_dim {head_dim}"
        self.heads, self.head_dim = dim // head_dim, head_dim
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)
        self.rel_bias = nn.Parameter(torch.zeros(self.heads, (2 * size - 1) ** 2))
        nn.init.trunc_normal_(self.rel_bias, std=0.02)
        c = torch.stack(torch.meshgrid(torch.arange(size), torch.arange(size), indexing="ij")).flatten(1)  # 2, N
        rel = c[:, :, None] - c[:, None, :] + size - 1                                                    # 2, N, N
        self.register_buffer("rel_index", rel[0] * (2 * size - 1) + rel[1], persistent=False)

    def forward(self, x):                                     # (B', N, C)
        Bp, N, C = x.shape
        q, k, v = self.qkv(x).view(Bp, N, 3, self.heads, self.head_dim).permute(2, 0, 3, 1, 4).unbind(0)
        bias = self.rel_bias[:, self.rel_index].unsqueeze(0).to(q.dtype)    # 1, heads, N, N
        x = F.scaled_dot_product_attention(q, k, v, attn_mask=bias)
        return self.proj(x.transpose(1, 2).reshape(Bp, N, C))


def window_partition(x, p):          # (B,H,W,C) -> (B*H/p*W/p, p*p, C): local p x p windows
    B, H, W, C = x.shape
    return x.view(B, H // p, p, W // p, p, C).permute(0, 1, 3, 2, 4, 5).reshape(-1, p * p, C)


def window_reverse(t, p, B, H, W):
    return t.view(B, H // p, W // p, p, p, -1).permute(0, 1, 3, 2, 4, 5).reshape(B, H, W, -1)


def grid_partition(x, g):            # (B,H,W,C) -> (B*H/g*W/g, g*g, C): g x g cells spaced H/g apart
    B, H, W, C = x.shape
    return x.view(B, g, H // g, g, W // g, C).permute(0, 2, 4, 1, 3, 5).reshape(-1, g * g, C)


def grid_reverse(t, g, B, H, W):
    return t.view(B, H // g, W // g, g, g, -1).permute(0, 3, 1, 4, 2, 5).reshape(B, H, W, -1)


class PartitionAttention(nn.Module):
    """Pre-norm transformer layer (attention + MLP) on local windows ("block") or on a sparse global grid ("grid")."""

    def __init__(self, dim, mode, size, head_dim=32, mlp_ratio=4, drop_path=0.0):
        super().__init__()
        assert mode in ("block", "grid")
        self.mode, self.size = mode, size
        self.norm1 = nn.LayerNorm(dim)
        self.attn = RelPosAttention(dim, size, head_dim)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, dim * mlp_ratio), nn.GELU(), nn.Linear(dim * mlp_ratio, dim))
        self.drop_path = DropPath(drop_path)

    def forward(self, x):                                     # (B, H, W, C)
        B, H, W, _ = x.shape
        s = self.size
        assert H % s == 0 and W % s == 0, f"feature map {H}x{W} is not divisible by the window / grid size {s}"
        part, rev = (window_partition, window_reverse) if self.mode == "block" else (grid_partition, grid_reverse)
        x = x + self.drop_path(rev(self.attn(part(self.norm1(x), s)), s, B, H, W))
        return x + self.drop_path(self.mlp(self.norm2(x)))


class MaxViTBlock(nn.Module):
    """MBConv -> block attention -> grid attention."""

    def __init__(self, cin, cout, stride, window, head_dim, expand, drop_path):
        super().__init__()
        self.mbconv = MBConv(cin, cout, stride, expand, drop_path=drop_path)
        self.block_attn = PartitionAttention(cout, "block", window, head_dim, drop_path=drop_path)
        self.grid_attn = PartitionAttention(cout, "grid", window, head_dim, drop_path=drop_path)

    def forward(self, x):
        x = self.mbconv(x).permute(0, 2, 3, 1)                # channels last for the attention layers
        x = self.grid_attn(self.block_attn(x))
        return x.permute(0, 3, 1, 2).contiguous()


class DecoderBlock(nn.Module):
    """ConvTranspose2d x2 upsampling, concatenation with the encoder skip (Eq. 6 of the paper), two 3x3 convs."""

    def __init__(self, cin, cskip, cout):
        super().__init__()
        self.up = nn.ConvTranspose2d(cin, cout, 2, stride=2)
        self.fuse = nn.Sequential(conv_bn_act(cout + cskip, cout), conv_bn_act(cout, cout))

    def forward(self, x, skip):
        return self.fuse(torch.cat([self.up(x), skip], dim=1))


class RMTransformer(nn.Module):
    """CNN stem -> 4 MaxViT stages (each /2) -> 4 ConvTranspose2d decoder blocks with skips -> conv head.
    out_ch = 1: path gain map. out_ch = 2: path gain map and signal / no-signal logit map (section 10)."""

    def __init__(self, in_ch, stem_dim=128, dims=(128, 256, 512, 1024), depths=(1, 1, 1, 1), window=8, head_dim=32,
                 mbconv_expand=4, drop_path=0.1, out_ch=1):
        super().__init__()
        self.out_ch = out_ch
        self.stem = nn.Sequential(conv_bn_act(in_ch, stem_dim), conv_bn_act(stem_dim, stem_dim))
        rates = torch.linspace(0, drop_path, sum(depths)).tolist()
        self.stages, cin, r = nn.ModuleList(), stem_dim, 0
        for dim, depth in zip(dims, depths):
            blocks = []
            for i in range(depth):
                blocks.append(MaxViTBlock(cin if i == 0 else dim, dim, 2 if i == 0 else 1, window, head_dim,
                                          mbconv_expand, rates[r]))
                r += 1
            self.stages.append(nn.Sequential(*blocks))
            cin = dim
        skips = [stem_dim, *dims[:-1]]                        # channels of s0, s1, s2, s3
        self.decoder, c = nn.ModuleList(), dims[-1]
        for cs in reversed(skips):
            self.decoder.append(DecoderBlock(c, cs, cs))
            c = cs
        self.head = nn.Sequential(conv_bn_act(c, c // 2), nn.Conv2d(c // 2, out_ch, 1))
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(m):
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)

    def forward(self, x):
        feats = [self.stem(x)]
        for stage in self.stages:
            feats.append(stage(feats[-1]))
        y = feats[-1]
        for block, skip in zip(self.decoder, reversed(feats[:-1])):
            y = block(y, skip)
        out = self.head(y)
        return out.squeeze(1) if self.out_ch == 1 else out    # (B, H, W) path gain on the [0, 1] scale, or (B, 2, H, W)


# ====================================================================================================
# notebook section: 5. Models  (cell 15)
# ====================================================================================================
"""
PMNetSlim: PMNet with a channel-width multiplier and a configurable number of input channels.

Adapted from PMNet (Ju-Hyung Lee et al., https://github.com/abman23/PMNet, MIT license): pmnet_v1.py and pmnet_v3.py,
which differ only in the output stride (16 and 8) and in one decoder layer. This file merges them, replaces the
hard-coded channel numbers by multiples of `width`, and takes the number of input channels as an argument.
If you redistribute this file, keep the MIT license notice of the PMNet repository with it.

    width = 1.0   same network as PMNet (33.4 M parameters with 5 input channels, blocks 3 3 27 3)
    width = 0.5   every layer has half the channels: about 8.4 M parameters and a quarter of the computation

The structure (encoder with atrous convolutions, ASPP, decoder with skip connections) is unchanged.
Use it through train_pmnet.py:  --width 0.5
"""


_BOTTLENECK_EXPANSION = 4


class _ConvBnReLU(nn.Sequential):
    """Convolution, batch norm, ReLU: the basic building block."""

    def __init__(self, in_ch, out_ch, kernel_size, stride, padding, dilation, relu=True):
        super(_ConvBnReLU, self).__init__()
        self.add_module("conv", nn.Conv2d(in_ch, out_ch, kernel_size, stride, padding, dilation, bias=False))
        self.add_module("bn", nn.BatchNorm2d(out_ch, eps=1e-5, momentum=0.1))
        if relu:
            self.add_module("relu", nn.ReLU())


class _Bottleneck(nn.Module):
    """ResNet bottleneck block built from _ConvBnReLU."""

    def __init__(self, in_ch, out_ch, stride, dilation, downsample):
        super(_Bottleneck, self).__init__()
        mid_ch = out_ch // _BOTTLENECK_EXPANSION
        self.reduce = _ConvBnReLU(in_ch, mid_ch, 1, stride, 0, 1, True)
        self.conv3x3 = _ConvBnReLU(mid_ch, mid_ch, 3, 1, dilation, dilation, True)
        self.increase = _ConvBnReLU(mid_ch, out_ch, 1, 1, 0, 1, False)
        self.shortcut = _ConvBnReLU(in_ch, out_ch, 1, stride, 0, 1, False) if downsample else nn.Identity()

    def forward(self, x):
        h = self.reduce(x)
        h = self.conv3x3(h)
        h = self.increase(h)
        h += self.shortcut(x)
        return F.relu(h)


class _ResLayer(nn.Sequential):
    def __init__(self, n_layers, in_ch, out_ch, stride, dilation, multi_grids=None):
        super(_ResLayer, self).__init__()
        if multi_grids is None:
            multi_grids = [1 for _ in range(n_layers)]
        else:
            assert n_layers == len(multi_grids)
        for i in range(n_layers):          # downsampling only in the first block
            self.add_module("block{}".format(i + 1), _Bottleneck(
                in_ch=(in_ch if i == 0 else out_ch), out_ch=out_ch, stride=(stride if i == 0 else 1),
                dilation=dilation * multi_grids[i], downsample=(i == 0)))


class _Stem(nn.Sequential):
    """First layer: 7x7 convolution with stride 2, then max pooling (kernel 2, stride 2, padding 1, as in PMNet)."""

    def __init__(self, out_ch, in_ch):
        super(_Stem, self).__init__()
        self.add_module("conv1", _ConvBnReLU(in_ch, out_ch, 7, 2, 3, 1))
        self.add_module("pool", nn.MaxPool2d(2, 2, 1, ceil_mode=True))


class _ImagePool(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.conv = _ConvBnReLU(in_ch, out_ch, 1, 1, 0, 1)

    def forward(self, x):
        _, _, H, W = x.shape
        h = self.conv(self.pool(x))
        return F.interpolate(h, size=(H, W), mode="bilinear", align_corners=False)


class _ASPP(nn.Module):
    """Atrous spatial pyramid pooling: parallel convolutions with different dilation rates."""

    def __init__(self, in_ch, out_ch, rates):
        super(_ASPP, self).__init__()
        self.stages = nn.Module()
        self.stages.add_module("c0", _ConvBnReLU(in_ch, out_ch, 1, 1, 0, 1))
        for i, rate in enumerate(rates):
            self.stages.add_module("c{}".format(i + 1), _ConvBnReLU(in_ch, out_ch, 3, 1, padding=rate, dilation=rate))
        self.stages.add_module("imagepool", _ImagePool(in_ch, out_ch))

    def forward(self, x):
        return torch.cat([stage(x) for stage in self.stages.children()], dim=1)


def ConRu(in_channels, out_channels, kernel, padding):
    return nn.Sequential(nn.Conv2d(in_channels, out_channels, kernel, padding=padding), nn.ReLU(inplace=True))


def ConRuT(in_channels, out_channels, kernel, padding):
    return nn.Sequential(nn.ConvTranspose2d(in_channels, out_channels, kernel, stride=2, padding=padding),
                         nn.ReLU(inplace=True))


class PMNetSlim(nn.Module):

    def __init__(self, n_blocks, atrous_rates, multi_grids, output_stride, in_channels=5, width=1.0, bn_momentum=0.1):
        super(PMNetSlim, self).__init__()
        if output_stride == 8:          # "v3"
            s, d = [1, 2, 1, 1], [1, 1, 2, 4]
        elif output_stride == 16:       # "v1"
            s, d = [1, 2, 2, 1], [1, 1, 1, 2]
        else:
            raise ValueError("output_stride must be 8 or 16")

        def c(n):                       # scaled channel number, a multiple of 4 (the bottleneck divides by 4)
            return max(8, int(round(n * width / 4.0)) * 4)

        C64, C128, C256, C512, C1024 = c(64), c(128), c(256), c(512), c(1024)

        # Encoder
        self.layer1 = _Stem(C64, in_channels)
        self.layer2 = _ResLayer(n_blocks[0], C64, C256, s[0], d[0])
        self.layer3 = _ResLayer(n_blocks[1], C256, C512, s[1], d[1])
        self.layer4 = _ResLayer(n_blocks[2], C512, C512, s[2], d[2])
        self.layer5 = _ResLayer(n_blocks[3], C512, C1024, s[3], d[3], multi_grids)
        self.aspp = _ASPP(C1024, C256, atrous_rates)
        self.add_module("fc1", _ConvBnReLU(C256 * (len(atrous_rates) + 2), C512, 1, 1, 0, 1))
        self.reduce = _ConvBnReLU(C256, C256, 1, 1, 0, 1)

        # Decoder
        self.conv_up5 = ConRu(C512, C512, 3, 1)
        self.conv_up4 = (ConRu if output_stride == 8 else ConRuT)(C512 + C512, C512, 3, 1)
        self.conv_up3 = ConRuT(C512 + C512, C256, 3, 1)
        self.conv_up2 = ConRu(C256 + C256, C256, 3, 1)
        self.conv_up1 = ConRu(C256 + C256, C256, 3, 1)
        self.conv_up0 = ConRu(C256 + C64, C128, 3, 1)
        self.conv_up00 = nn.Sequential(
            nn.Conv2d(C128 + in_channels, C64, kernel_size=3, padding=1), nn.BatchNorm2d(C64), nn.ReLU(),
            nn.Conv2d(C64, C64, kernel_size=3, padding=1), nn.BatchNorm2d(C64), nn.ReLU(),
            nn.Conv2d(C64, 1, kernel_size=3, padding=1))

        for m in self.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.momentum = bn_momentum

    def forward(self, x):
        # Encoder
        x1 = self.layer1(x)
        x2 = self.layer2(x1)
        x3 = self.reduce(x2)
        x4 = self.layer3(x3)
        x5 = self.layer4(x4)
        x6 = self.layer5(x5)
        x7 = self.aspp(x6)
        x8 = self.fc1(x7)

        # Decoder
        xup5 = self.conv_up5(x8)
        xup5 = torch.cat([xup5, x5], dim=1)
        xup4 = self.conv_up4(xup5)
        xup4 = torch.cat([xup4, x4], dim=1)
        xup3 = self.conv_up3(xup4)
        xup3 = torch.cat([xup3, x3], dim=1)
        xup2 = self.conv_up2(xup3)
        xup2 = torch.cat([xup2, x2], dim=1)
        xup1 = self.conv_up1(xup2)
        xup1 = torch.cat([xup1, x1], dim=1)
        xup0 = self.conv_up0(xup1)

        xup0 = F.interpolate(xup0, size=x.shape[2:], mode="bilinear", align_corners=False)
        xup0 = torch.cat([xup0, x], dim=1)
        return self.conv_up00(xup0)


# ====================================================================================================
# notebook section: 5. Models  (cell 16)
# ====================================================================================================
def unet_block(cin, cout):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
                         nn.Conv2d(cout, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class UNet(nn.Module):
    """U-Net of M. Ben Mefteh: 3 poolings, channels c, 2c, 4c, 8c."""

    def __init__(self, in_ch, c=32):
        super().__init__()
        self.down1, self.down2, self.down3 = unet_block(in_ch, c), unet_block(c, 2 * c), unet_block(2 * c, 4 * c)
        self.bottom = unet_block(4 * c, 8 * c)
        self.shrink = nn.MaxPool2d(2)
        self.up3, self.mix3 = nn.ConvTranspose2d(8 * c, 4 * c, 2, stride=2), unet_block(8 * c, 4 * c)
        self.up2, self.mix2 = nn.ConvTranspose2d(4 * c, 2 * c, 2, stride=2), unet_block(4 * c, 2 * c)
        self.up1, self.mix1 = nn.ConvTranspose2d(2 * c, c, 2, stride=2), unet_block(2 * c, c)
        self.out = nn.Conv2d(c, 1, 1)

    def forward(self, x):
        a = self.down1(x); b = self.down2(self.shrink(a)); c = self.down3(self.shrink(b))
        z = self.bottom(self.shrink(c))
        z = self.mix3(torch.cat([self.up3(z), c], 1))
        z = self.mix2(torch.cat([self.up2(z), b], 1))
        z = self.mix1(torch.cat([self.up1(z), a], 1))
        return self.out(z).squeeze(1)


class Squeezed(nn.Module):
    """(B, 1, H, W) -> (B, H, W)."""

    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x):
        return self.net(x).squeeze(1)


def build_model(arch, size, cfg=CFG):
    in_ch, kw = len(cfg["in_channels"]), MODEL_ZOO[(arch, size)]
    if arch == "unet":
        return UNet(in_ch, **kw)
    if arch == "pmnet":
        return Squeezed(PMNetSlim(n_blocks=[3, 3, 27, 3], atrous_rates=[6, 12, 18], multi_grids=[1, 2, 4],
                                  output_stride=8, in_channels=in_ch, **kw))
    if arch == "rmt":
        return RMTransformer(in_ch=in_ch, window=cfg["window"], mbconv_expand=cfg["mbconv_expand"],
                             drop_path=cfg["drop_path"], out_ch=1, **kw)
    raise ValueError(arch)


# ====================================================================================================
# notebook section: 6. Loss  (cell 18)
# ====================================================================================================
def masked_mean(values, m):
    """Mean of `values` over the cells where the mask m is 1."""
    return (values * m).sum() / m.sum().clamp_min(1.0)


SOBEL_X = torch.tensor([[-1.0, 0.0, 1.0],
                        [-2.0, 0.0, 2.0],
                        [-1.0, 0.0, 1.0]]) / 8.0


def sobel(img):
    """Derivatives of a (B, H, W) map along x and y (Sobel filter, borders replicated)."""
    k = torch.stack([SOBEL_X, SOBEL_X.T])[:, None].to(img)                    # (2, 1, 3, 3)
    g = F.conv2d(F.pad(img[:, None], (1, 1, 1, 1), mode="replicate"), k)      # (B, 2, H, W)
    return g[:, 0], g[:, 1]


def gaussian_window(size=11, sigma=1.5, device=None):
    ax = torch.arange(size, dtype=torch.float32, device=device) - (size - 1) / 2
    g = torch.exp(-ax ** 2 / (2 * sigma ** 2))
    g = g / g.sum()
    return (g[:, None] * g[None, :])[None, None]                              # (1, 1, size, size)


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


def masked_loss(pred, y, valid, cfg=CFG, weight=None):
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


# ====================================================================================================
# notebook section: 6. Loss  (cell 19)
# ====================================================================================================
def no_signal(y, cfg=CFG):
    """Cells whose target is at the floor (-150 dB): no ray reached them."""
    return y <= db_to_unit(cfg["floor_db"] + 1e-3, cfg)


def combine(*weights):
    """Product of the per-cell weights that are not None (None when there is none)."""
    weights = [w for w in weights if w is not None]
    out = None
    for w in weights:
        out = w if out is None else out * w
    return out


def training_loss(out, y, valid, cfg=CFG):
    """Loss of one batch with the selected treatment of no-signal cells and the optional edge weighting (5.2).
    y: target on the [0, 1] scale."""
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
    if method == "two_output":                                        # out[:, 0]: path gain, out[:, 1]: signal logit
        gain, logit = out[:, 0], out[:, 1]
        silent = no_signal(y, cfg)
        gain_loss = masked_loss(gain, torch.where(silent, gain.detach(), y), valid, cfg, edge_w)   # signal cells only
        signal_loss = masked_mean(F.binary_cross_entropy_with_logits(logit, (~silent).float(), reduction="none"),
                                  valid.float())
        return gain_loss + cfg["signal_loss_weight"] * signal_loss
    if method == "asymmetric":                                        # overestimating a weak signal costs more
        weak = y < db_to_unit(cfg["weak_db"], cfg)
        over = out.detach() > y
        weight = 1.0 + (cfg["asym_factor"] - 1.0) * (weak & over).float()
        return masked_loss(out, y, valid, cfg, combine(weight, edge_w))
    if method == "reweight":                                          # rare path gain values count more
        table = torch.as_tensor(cfg["reweight_table"], dtype=torch.float32, device=y.device)
        bins = (y * (cfg["max_db"] - cfg["floor_db"]) / cfg["reweight_bin_db"]).long().clamp(0, len(table) - 1)
        return masked_loss(out, y, valid, cfg, combine(table[bins], edge_w))
    raise ValueError(f"unknown floor_method {method!r}")


def reweight_table(split, cfg=CFG, n_maps=2000, smoothing_bins=1.0, power=0.5, max_weight=10.0):
    """Weight of every path gain bin from the training data, by label distribution smoothing (Yang et al., 2021):
    the frequency of each bin is smoothed with a Gaussian kernel, the weight is (smoothed frequency)^-power,
    normalised to a mean of 1 over the valid cells and capped at max_weight."""
    k = torch.as_tensor(np.linspace(0, len(split) - 1, min(n_maps, len(split))).astype(int))
    h = split.heights[split.scene_idx[k]]
    valid = h < split.altitude[k].view(-1, 1, 1) - 0.5
    gain = split.target[k].clamp_min(cfg["floor_db"])[valid].numpy()
    bin_db = cfg["reweight_bin_db"]
    n_bins = int(np.ceil((cfg["max_db"] - cfg["floor_db"]) / bin_db))
    counts = np.bincount(np.clip(((gain - cfg["floor_db"]) // bin_db).astype(int), 0, n_bins - 1),
                         minlength=n_bins).astype(float)
    kernel = np.exp(-0.5 * (np.arange(-3, 4) / smoothing_bins) ** 2)
    smoothed = np.convolve(counts, kernel / kernel.sum(), mode="same")
    weights = np.clip(smoothed, 1.0, None) ** -power
    weights = np.minimum(weights * counts.sum() / (weights * counts).sum(), max_weight)
    lower = cfg["floor_db"] + bin_db * np.arange(n_bins)
    return pd.DataFrame({"bin (dB)": [f"{a:g} to {a + bin_db:g}" for a in lower],
                         "share of valid cells (%)": 100 * counts / counts.sum(), "weight": weights})


# ====================================================================================================
# notebook section: 6. Loss  (cell 20)
# ====================================================================================================
def near_edges(gain_db, valid, cfg=CFG):
    """Valid cells within edge_width cells of a sharp change (>= edge_threshold_db per cell) of a (B, H, W) path gain
    map in dB. The map is clipped at floor_threshold_db first, so the no-signal cells do not create edges."""
    gx, gy = sobel(gain_db.clamp_min(cfg["floor_threshold_db"]))
    inner = -F.max_pool2d(-valid.float()[:, None], 3, 1, 1)[:, 0] > 0           # valid cells with 8 valid neighbours
    edge = inner & (torch.sqrt(gx ** 2 + gy ** 2) >= cfg["edge_threshold_db"])
    w = cfg["edge_width"]
    return valid & (F.max_pool2d(edge.float()[:, None], 2 * w + 1, 1, w)[:, 0] > 0)


def edge_weight_map(y, valid, cfg=CFG):
    """Per-cell weight of the edge-weighted loss (None when edge_weight is 1). y: target on the [0, 1] scale."""
    if cfg.get("edge_weight", 1.0) == 1.0:
        return None
    near = near_edges(unit_to_db(y, cfg), valid, cfg)
    return 1.0 + (cfg["edge_weight"] - 1.0) * near.float()


# ====================================================================================================
# notebook section: 7. Evaluation  (cell 22)
# ====================================================================================================
def amp_autocast(cfg=CFG):
    return torch.autocast(device_type=DEVICE.type, dtype=AMP_DTYPE, enabled=cfg["amp"] and DEVICE.type == "cuda")


def model_predictor(model, cfg=CFG):
    """predict(heights, station, altitude) -> path gain in dB (B, H, W)."""
    method = cfg.get("floor_method", "none")
    low = db_to_unit(cfg["floor_threshold_db"], cfg) if method == "truncate" else 0.0

    @torch.no_grad()
    def predict(heights, station, altitude):
        x, _ = make_inputs(heights, station, altitude, cfg)
        with amp_autocast(cfg):
            out = model(x).float()
        if method == "two_output":                                    # P(signal) < 0.5  ->  -150 dB
            gain = torch.where(out[:, 1] >= 0, out[:, 0].clamp(0.0, 1.0), torch.zeros_like(out[:, 0]))
        else:
            gain = out.clamp(low, 1.0)
        return unit_to_db(gain, cfg)
    return predict


def free_space_predictor(cfg=CFG):
    """Baseline: free space path gain everywhere (no buildings)."""
    @torch.no_grad()
    def predict(heights, station, altitude):
        return free_space_gain_db(plane_geometry(heights, station, altitude)[2]).clamp(cfg["floor_db"], cfg["max_db"])
    return predict


def coverage_boundary(cov, valid, width):
    """Valid cells with both covered and uncovered valid cells within `width` cells (Chebyshev distance)."""
    k = 2 * width + 1
    hi = F.max_pool2d(torch.where(valid, cov, -1.0)[:, None], k, 1, width)[:, 0]      # max over valid neighbours
    lo = -F.max_pool2d(torch.where(valid, -cov, -2.0)[:, None], k, 1, width)[:, 0]    # min over valid neighbours
    return valid & (hi == 1) & (lo == 0)


@torch.no_grad()
def evaluate(predict, split, cfg=CFG, indices=None):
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


def summarize(res, cfg=CFG, mask=None):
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


def group_metrics(res, cfg=CFG):
    """MAE, RMSE (pooled) and RMSE (per map) per city family and per altitude."""
    keep = ("mae_db", "rmse_db_pooled", "rmse_db")
    out = {}
    for name, values in (("family", res["family"]), ("altitude", res["altitude"])):
        out[name] = {}
        for v in np.unique(values):
            s = summarize(res, cfg, mask=values == v)
            out[name][f"{v:g} m" if name == "altitude" else str(v)] = {k: s[k] for k in keep}
    return out


# ====================================================================================================
# notebook section: 8. Training  (cell 24)
# ====================================================================================================
def make_optimizer(model, cfg=CFG):
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        (no_decay if p.ndim < 2 or "rel_bias" in name else decay).append(p)
    return torch.optim.AdamW([dict(params=decay, weight_decay=cfg["weight_decay"]),
                              dict(params=no_decay, weight_decay=0.0)], lr=cfg["lr"])


def warmup_cosine(total_steps, cfg=CFG):
    lr, min_lr, warm = cfg["lr"], cfg["min_lr"], cfg["warmup_steps"]

    def factor(step):
        if step < warm:
            return (step + 1) / warm
        t = min(1.0, (step - warm) / max(1, total_steps - warm))
        return (min_lr + 0.5 * (lr - min_lr) * (1 + math.cos(math.pi * t))) / lr
    return factor


def train(model, model_kwargs, train_set, val_set, cfg, run_dir, resume=True):
    bs = cfg["batch_size"]
    n_train = len(train_set) if cfg.get("max_train_maps") is None else min(len(train_set), cfg["max_train_maps"])
    steps_per_epoch = n_train // bs
    total = steps_per_epoch * cfg["epochs"]
    opt = make_optimizer(model, cfg)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, warmup_cosine(total, cfg))
    scaler = torch.amp.GradScaler("cuda", enabled=cfg["amp"] and DEVICE.type == "cuda" and AMP_DTYPE == torch.float16)
    start, best, history = 0, float("inf"), []
    last, best_path = run_dir / "last.pt", run_dir / "best.pt"
    if resume and last.exists():
        ck = torch.load(last, map_location=DEVICE, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        scaler.load_state_dict(ck["scaler"])
        start, best, history = ck["epoch"], ck["best"], ck["history"]
        print(f"resumed from {last} after epoch {start} (best validation {cfg.get('select_metric', 'rmse_db')} "
              f"{best:.3f} dB)")
    (run_dir / "config.json").write_text(json.dumps(dict(cfg=cfg, model_kwargs=model_kwargs), indent=2, default=list))
    val_idx = None if cfg["max_val_maps"] is None else np.linspace(0, len(val_set) - 1, cfg["max_val_maps"]).astype(int)
    span = cfg["max_db"] - cfg["floor_db"]
    print(f"{n_train} training maps, {steps_per_epoch} steps per epoch, {total} steps in total")

    for epoch in range(start, cfg["epochs"]):
        t0 = time.time()
        seed_everything(cfg["seed"] + epoch)                   # same order and augmentation when resuming
        perm = torch.randperm(n_train)
        model.train()
        loss_sum = torch.zeros((), device=DEVICE)
        steps = range(steps_per_epoch)
        if tqdm is not None:
            steps = tqdm(steps, desc=f"epoch {epoch + 1}/{cfg['epochs']}", leave=False)
        for b in steps:
            x, y, valid = prepare_batch(*train_set.batch(perm[b * bs:(b + 1) * bs], DEVICE),
                                        augment=cfg["augment"], cfg=cfg)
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
        select = cfg.get("select_metric", "rmse_db")
        if val[select] < best:
            best = val[select]
            torch.save(dict(model=model.state_dict(), model_kwargs=model_kwargs, cfg=cfg, epoch=epoch + 1,
                            val=val), best_path)
        torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(),
                        scaler=scaler.state_dict(), epoch=epoch + 1, best=best, history=history,
                        model_kwargs=model_kwargs, cfg=cfg), last)
        (run_dir / "history.json").write_text(json.dumps(history, indent=2))
        t_cov = cfg["coverage_thresholds_db"][-1]
        cov = val[f"cov_err@{t_cov:g}"]
        print(f"epoch {epoch + 1:3d}/{cfg['epochs']} | train loss {train_loss:.3e} | val RMSE {val['rmse_db']:.3f} dB "
              f"(MAE {val['mae_db']:.3f}, cov err@{t_cov:g} {cov:.3%}) | lr {entry['lr']:.1e} | "
              f"{entry['time_s']:.0f} s" + ("  *best*" if val[select] == best else ""))
    return history


# ====================================================================================================
# notebook section: 9. One run  (cell 26)
# ====================================================================================================
EVAL_SPLITS = {"val": val_set, "test": test_set, "ood": ood_set}


def to_json(obj):
    return obj.item() if hasattr(obj, "item") else list(obj)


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


def run_name(arch, size, seed):
    return f"{arch}_{size}_s{seed}"


def run_experiment(arch, size, seed):
    name = run_name(arch, size, seed)
    run_dir = STUDY_DIR / name
    result_file = run_dir / "results.json"
    if result_file.exists():
        print(f"{name}: finished earlier, results loaded")
        return json.loads(result_file.read_text())
    run_dir.mkdir(parents=True, exist_ok=True)
    cfg = {**CFG, **ARCH_SETTINGS[arch], "seed": seed, "arch": arch, "size": size}
    model_kwargs = dict(arch=arch, size=size, **MODEL_ZOO[(arch, size)])
    seed_everything(seed)                                  # same initial weights for every run with this seed
    model = build_model(arch, size, cfg).to(DEVICE)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"=== {name}: {n_params / 1e6:.2f} M parameters, lr {cfg['lr']:g}, {cfg['epochs']} epochs, loss {cfg['loss']}")
    history = train(model, model_kwargs, train_set, val_set, cfg, run_dir)

    ck = torch.load(run_dir / "best.pt", map_location=DEVICE, weights_only=False)
    model.load_state_dict(ck["model"])
    model.eval()
    predict = model_predictor(model, cfg)
    summary, groups = {}, {}
    for split, ds in EVAL_SPLITS.items():
        res = evaluate(predict, ds, cfg)
        summary[split] = summarize(res, cfg)
        groups[split] = group_metrics(res, cfg)
    result = dict(name=name, arch=arch, size=size, seed=seed, parameters=n_params, best_epoch=ck["epoch"],
                  train_time_min=sum(h["time_s"] for h in history) / 60,
                  epoch_time_s=float(np.median([h["time_s"] for h in history])),
                  ms_per_map=prediction_time_ms(predict, test_set), summary=summary, groups=groups,
                  history=history, cfg=cfg, model_kwargs=model_kwargs)
    result_file.write_text(json.dumps(result, indent=2, default=to_json))
    del model, predict
    if DEVICE.type == "cuda":
        torch.cuda.empty_cache()
    return result
