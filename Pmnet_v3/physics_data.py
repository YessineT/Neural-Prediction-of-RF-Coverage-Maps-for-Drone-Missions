"""physics_data.py — Dataset loader, physics channels, and geometry precomputation for AIRWISE.

Provides:
  - Hugging Face / local NPZ dataset loading (CoverageSplit) with D4 augmentation.
  - Base physics & geometry input channels:
      height, rel_height, valid, tx, fspl, tx_z, altitude
  - Optional analytical propagation & edge channels:
      distance, los, los_cont, height_edge, reflection, diffraction
  - Precomputation & caching CLI (`python physics_data.py --out geom_cache --check`):
      * Saves `geom_<split>.npz` (los, reflection, diffraction) for fast GPU training.
      * Saves bit-packed `los_<split>.npz` for discrete visibility dataset deliverables.
      * Runs physics sanity checks (LoS vs NLoS dB, reflection-lit shadows, diffraction).
"""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

HF_REPO = "TYessine/airwise-rf-coverage-maps"
WAVELENGTH = 299_792_458.0 / 2.4e9  # 2.4 GHz carrier

BASE_CFG: Dict[str, Any] = {
    # Dataset & Normalization
    "hf_repo": HF_REPO,
    "floor_db": -150.0,
    "max_db": -50.0,
    "height_scale": 50.0,
    "dist_scale": 180.0,
    "tx_sigma": 2.0,
    # Optional input channels
    "use_distance": False,
    "use_los": False,
    "use_los_cont": False,
    "use_height_edge": False,
    "use_reflection": False,
    "use_diffraction": False,
    # Physics channel parameters
    "los_samples": 64,
    "los_cont_scale": 5.0,
    "height_edge_scale": 20.0,
    "geom_samples": 48,
    # Training & loss defaults
    "epochs": 40,
    "batch_size": 16,
    "lr": 1e-3,
    "weight_decay": 1e-4,
    "loss": "mse",
    "huber_delta": 5.0,
    "combo_weights": [0.4, 0.1, 0.2, 0.3],
    "grad_weight": 0.0,
    "edge_weight": 1.0,
    "edge_thresh_db": 3.0,
    "floor_method": "none",
    "floor_clip": None,
    "asymmetric_weight": 3.0,
    "reweight_floor": 0.25,
    "two_output_bce_weight": 0.02,
    "link_thresh_db": -140.0,
    "no_signal_db": -149.5,
    "eval_every": 1,
    "seed": 42,
}

BASE_CHANNELS = ["height", "rel_height", "valid", "tx", "fspl", "tx_z", "altitude"]
OPTIONAL_CHANNEL_FLAGS = [
    ("use_distance", "distance"),
    ("use_los", "los"),
    ("use_los_cont", "los_cont"),
    ("use_height_edge", "height_edge"),
    ("use_reflection", "reflection"),
    ("use_diffraction", "diffraction"),
]


def resolve_channel_names(cfg: Dict[str, Any]) -> List[str]:
    """Return the exact ordered list of input channel names enabled in cfg."""
    names = list(BASE_CHANNELS)
    for flag, ch_name in OPTIONAL_CHANNEL_FLAGS:
        if cfg.get(flag, False):
            names.append(ch_name)
    return names


def db_to_unit(db: torch.Tensor, cfg: Dict[str, Any]) -> torch.Tensor:
    lo, hi = float(cfg["floor_db"]), float(cfg["max_db"])
    return ((db - lo) / (hi - lo)).clamp(0.0, 1.0)


def unit_to_db(u: torch.Tensor, cfg: Dict[str, Any]) -> torch.Tensor:
    lo, hi = float(cfg["floor_db"]), float(cfg["max_db"])
    return lo + u * (hi - lo)


def free_space_gain_db(d: torch.Tensor) -> torch.Tensor:
    return 20.0 * torch.log10(WAVELENGTH / (4.0 * math.pi * d.clamp_min(1.0)))


def plane_geometry(
    heights: torch.Tensor,
    station: torch.Tensor,
    altitude: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return (dx, dy, d3) of shape (B, H, W) on a 1 m grid centred on (0, 0)."""
    B, H, W = heights.shape
    dev = heights.device
    xs = torch.arange(W, device=dev, dtype=torch.float32) - (W - 1) / 2.0
    ys = torch.arange(H, device=dev, dtype=torch.float32) - (H - 1) / 2.0
    dx = xs[None, None, :] - station[:, 0][:, None, None]
    dy = ys[None, :, None] - station[:, 1][:, None, None]
    dz = altitude[:, None, None] - station[:, 2][:, None, None]
    d3 = torch.sqrt(dx * dx + dy * dy + dz * dz)
    return dx, dy, d3


def line_of_sight(
    heights: torch.Tensor,
    station: torch.Tensor,
    altitude: torch.Tensor,
    n_samples: int = 64,
    chunk_size: int = 16,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute binary LoS (B, H, W) and minimum ray clearance (B, H, W) in metres."""
    B, H, W = heights.shape
    dev = heights.device
    xs = (torch.arange(W, device=dev, dtype=torch.float32) - (W - 1) / 2.0).view(1, 1, W, 1)
    ys = (torch.arange(H, device=dev, dtype=torch.float32) - (H - 1) / 2.0).view(1, H, 1, 1)
    t = torch.linspace(0.0, 1.0, n_samples + 2, device=dev)[1:-1].view(1, 1, 1, -1)

    los_chunks: List[torch.Tensor] = []
    clr_chunks: List[torch.Tensor] = []
    for s in range(0, B, chunk_size):
        e = min(s + chunk_size, B)
        st = station[s:e]
        al = altitude[s:e]
        hm = heights[s:e]
        sx = st[:, 0].view(-1, 1, 1, 1)
        sy = st[:, 1].view(-1, 1, 1, 1)
        sz = st[:, 2].view(-1, 1, 1, 1)
        az = al.view(-1, 1, 1, 1)

        px, py = torch.broadcast_tensors(sx + t * (xs - sx), sy + t * (ys - sy))
        pz = sz + t * (az - sz)
        grid = torch.stack([px / (W / 2.0), py / (H / 2.0)], dim=-1)
        surf = F.grid_sample(
            hm[:, None],
            grid.reshape(e - s, H, W * n_samples, 2),
            mode="bilinear",
            padding_mode="border",
            align_corners=False,
        ).reshape(e - s, H, W, n_samples)
        min_clr = (pz - surf).min(dim=-1).values
        clr_chunks.append(min_clr)
        los_chunks.append((min_clr > 0.0).float())

    return torch.cat(los_chunks, dim=0), torch.cat(clr_chunks, dim=0)


def height_edge_map(heights: torch.Tensor, scale: float = 20.0) -> torch.Tensor:
    """Normalized Sobel gradient magnitude of the building height map in [0, 1]."""
    kx = torch.tensor(
        [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]],
        device=heights.device,
        dtype=torch.float32,
    ).view(1, 1, 3, 3) / 4.0
    ky = kx.transpose(2, 3)
    h4 = heights[:, None]
    gx = F.conv2d(h4, kx, padding=1)[:, 0]
    gy = F.conv2d(h4, ky, padding=1)[:, 0]
    return (torch.sqrt(gx * gx + gy * gy) / scale).clamp(0.0, 1.0)


# ---------------------------------------------------------------------------
# Building polygon extraction + 1-bounce Reflection & Corner Diffraction
# ---------------------------------------------------------------------------


def _rdp(pts: np.ndarray, eps: float = 0.75) -> np.ndarray:
    """Ramer-Douglas-Peucker simplification on an open polyline (N, 2)."""
    if len(pts) <= 2:
        return pts
    start, end = pts[0], pts[-1]
    vec = end - start
    norm = float(np.hypot(vec[0], vec[1]))
    if norm < 1e-8:
        dists = np.hypot(pts[:, 0] - start[0], pts[:, 1] - start[1])
    else:
        dists = np.abs(vec[0] * (pts[:, 1] - start[1]) - vec[1] * (pts[:, 0] - start[0])) / norm
    idx = int(np.argmax(dists))
    if dists[idx] > eps:
        left = _rdp(pts[: idx + 1], eps)
        right = _rdp(pts[idx:], eps)
        return np.vstack([left[:-1], right])
    return np.vstack([start, end])


def _simplify_closed_polygon(pts: np.ndarray, eps: float = 0.75) -> np.ndarray:
    """Simplify a closed polygon loop (N, 2) without duplicating the start vertex."""
    if len(pts) <= 3:
        return pts
    d2 = ((pts[:, None, :] - pts[None, :, :]) ** 2).sum(-1)
    i, j = np.unravel_index(int(np.argmax(d2)), d2.shape)
    if i > j:
        i, j = j, i
    if j - i < 2 or len(pts) - (j - i) < 2:
        return pts
    p1 = _rdp(pts[i : j + 1], eps)
    p2 = _rdp(np.vstack([pts[j:], pts[: i + 1]]), eps)
    poly = np.vstack([p1[:-1], p2[:-1]])
    return poly if len(poly) >= 3 else pts


def extract_scene_geometry(
    height_np: np.ndarray,
    min_height: float = 0.5,
    height_bin: float = 0.5,
    eps: float = 0.75,
) -> Tuple[np.ndarray, np.ndarray]:
    """Extract straight building wall segments and convex corners from a (H, W) height map.

    Returns:
        walls:   (M, 7) float32 [x1, y1, x2, y2, nx, ny, h_wall]
        corners: (C, 3) float32 [cx, cy, h_corner]
    """
    H, W = height_np.shape
    x0, y0 = -W / 2.0, -H / 2.0
    quant = np.where(height_np > min_height, np.round(height_np / height_bin) * height_bin, 0.0)
    visited = np.zeros((H, W), dtype=bool)
    walls_list: List[List[float]] = []
    corners_list: List[List[float]] = []

    for r in range(H):
        for c in range(W):
            h_val = float(quant[r, c])
            if h_val <= min_height or visited[r, c]:
                continue
            comp: List[Tuple[int, int]] = []
            q = [(r, c)]
            visited[r, c] = True
            while q:
                cr, cc = q.pop()
                comp.append((cr, cc))
                for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    nr, nc = cr + dr, cc + dc
                    if 0 <= nr < H and 0 <= nc < W and not visited[nr, nc] and quant[nr, nc] == h_val:
                        visited[nr, nc] = True
                        q.append((nr, nc))

            comp_set = set(comp)
            next_edge: Dict[Tuple[int, int], List[Tuple[int, int]]] = {}
            for cr, cc in comp:
                if (cr - 1, cc) not in comp_set:
                    next_edge.setdefault((cc, cr), []).append((cc + 1, cr))
                if (cr, cc + 1) not in comp_set:
                    next_edge.setdefault((cc + 1, cr), []).append((cc + 1, cr + 1))
                if (cr + 1, cc) not in comp_set:
                    next_edge.setdefault((cc + 1, cr + 1), []).append((cc, cr + 1))
                if (cr, cc - 1) not in comp_set:
                    next_edge.setdefault((cc, cr + 1), []).append((cc, cr))

            while next_edge:
                start_v = next(iter(next_edge))
                loop = [start_v]
                curr = start_v
                while True:
                    nbrs = next_edge.get(curr)
                    if not nbrs:
                        break
                    nxt = nbrs.pop()
                    if not nbrs:
                        del next_edge[curr]
                    if nxt == start_v:
                        break
                    loop.append(nxt)
                    curr = nxt
                if len(loop) < 4:
                    continue
                pts = np.asarray(loop, dtype=np.float32)
                pts[:, 0] += x0
                pts[:, 1] += y0
                area2 = float(
                    np.sum(pts[:, 0] * np.roll(pts[:, 1], -1) - np.roll(pts[:, 0], -1) * pts[:, 1])
                )
                if area2 < 0.0:
                    pts = pts[::-1]
                poly = _simplify_closed_polygon(pts, eps=eps)
                n_v = len(poly)
                for k in range(n_v):
                    p1 = poly[k]
                    p2 = poly[(k + 1) % n_v]
                    seg = p2 - p1
                    length = float(np.hypot(seg[0], seg[1]))
                    if length < 1.0:
                        continue
                    nx, ny = float(seg[1] / length), float(-seg[0] / length)
                    walls_list.append([p1[0], p1[1], p2[0], p2[1], nx, ny, h_val])

                    p0 = poly[(k - 1) % n_v]
                    e_in = p1 - p0
                    e_out = p2 - p1
                    len_in = float(np.hypot(e_in[0], e_in[1]))
                    if len_in > 0.5:
                        cross = (e_in[0] * e_out[1] - e_in[1] * e_out[0]) / (len_in * length)
                        if cross > 0.15:
                            corners_list.append([p1[0], p1[1], h_val])

    walls = (
        np.asarray(walls_list, dtype=np.float32)
        if walls_list
        else np.zeros((0, 7), dtype=np.float32)
    )
    corners = (
        np.asarray(corners_list, dtype=np.float32)
        if corners_list
        else np.zeros((0, 3), dtype=np.float32)
    )
    return walls, corners


def compute_reflection_map(
    height_t: torch.Tensor,
    station_t: torch.Tensor,
    altitude_val: float,
    walls_np: np.ndarray,
    n_samples: int = 48,
) -> torch.Tensor:
    """Compute 1-bounce image reflection map (H, W) with values in {0, 1/3, 2/3, 1}."""
    H, W = height_t.shape
    dev = height_t.device
    if len(walls_np) == 0:
        return torch.zeros((H, W), device=dev, dtype=torch.float32)

    walls = torch.from_numpy(walls_np).to(dev)
    x1, y1, x2, y2, nx, ny, hw = walls.unbind(dim=1)
    sx, sy, sz = float(station_t[0]), float(station_t[1]), float(station_t[2])
    alt = float(altitude_val)

    d_tx = (sx - x1) * nx + (sy - y1) * ny
    keep_w = d_tx > 0.25
    if not keep_w.any():
        return torch.zeros((H, W), device=dev, dtype=torch.float32)
    x1, y1, x2, y2, nx, ny, hw, d_tx = [t[keep_w] for t in (x1, y1, x2, y2, nx, ny, hw, d_tx)]

    mx = sx - 2.0 * d_tx * nx
    my = sy - 2.0 * d_tx * ny

    xs = (torch.arange(W, device=dev, dtype=torch.float32) - (W - 1) / 2.0).view(1, 1, W)
    ys = (torch.arange(H, device=dev, dtype=torch.float32) - (H - 1) / 2.0).view(1, H, 1)

    d_cell = (xs - x1[:, None, None]) * nx[:, None, None] + (ys - y1[:, None, None]) * ny[:, None, None]
    u = d_tx[:, None, None] / (d_tx[:, None, None] + d_cell.clamp_min(1e-4))
    hx = mx[:, None, None] + u * (xs - mx[:, None, None])
    hy = my[:, None, None] + u * (ys - my[:, None, None])
    hz = sz + u * (alt - sz)

    tx_seg = x2 - x1
    ty_seg = y2 - y1
    len2 = (tx_seg ** 2 + ty_seg ** 2).clamp_min(1e-6)
    s_proj = (
        (hx - x1[:, None, None]) * tx_seg[:, None, None]
        + (hy - y1[:, None, None]) * ty_seg[:, None, None]
    ) / len2[:, None, None]

    valid_cell = (height_t < alt - 0.5).unsqueeze(0)
    cand = (
        valid_cell
        & (d_cell > 0.25)
        & (s_proj >= 0.0)
        & (s_proj <= 1.0)
        & (hz >= 0.0)
        & (hz <= hw[:, None, None])
    )
    if not cand.any():
        return torch.zeros((H, W), device=dev, dtype=torch.float32)

    w_idx, r_idx, c_idx = torch.where(cand)
    hit_x = hx[w_idx, r_idx, c_idx] + 0.55 * nx[w_idx]
    hit_y = hy[w_idx, r_idx, c_idx] + 0.55 * ny[w_idx]
    hit_z = hz[w_idx, r_idx, c_idx]
    dst_x = xs[0, 0, c_idx]
    dst_y = ys[0, r_idx, 0]

    t = torch.linspace(0.0, 1.0, n_samples + 2, device=dev)[1:-1].view(1, -1)
    h_img = height_t[None, None]

    p1x = sx + t * (hit_x[:, None] - sx)
    p1y = sy + t * (hit_y[:, None] - sy)
    p1z = sz + t * (hit_z[:, None] - sz)
    g1 = torch.stack([p1x / (W / 2.0), p1y / (H / 2.0)], dim=-1).unsqueeze(0)
    surf1 = F.grid_sample(h_img, g1, mode="bilinear", padding_mode="border", align_corners=False)[0, 0]
    ok1 = (p1z > surf1).all(dim=1)

    p2x = hit_x[:, None] + t * (dst_x[:, None] - hit_x[:, None])
    p2y = hit_y[:, None] + t * (dst_y[:, None] - hit_y[:, None])
    p2z = hit_z[:, None] + t * (alt - hit_z[:, None])
    g2 = torch.stack([p2x / (W / 2.0), p2y / (H / 2.0)], dim=-1).unsqueeze(0)
    surf2 = F.grid_sample(h_img, g2, mode="bilinear", padding_mode="border", align_corners=False)[0, 0]
    ok2 = (p2z > surf2).all(dim=1)

    ok = ok1 & ok2
    counts = torch.zeros((H, W), device=dev, dtype=torch.float32)
    counts.index_put_((r_idx[ok], c_idx[ok]), torch.ones(int(ok.sum()), device=dev), accumulate=True)
    return counts.clamp_max(3.0) / 3.0


def compute_diffraction_map(
    height_t: torch.Tensor,
    station_t: torch.Tensor,
    altitude_val: float,
    corners_np: np.ndarray,
    n_samples: int = 48,
) -> torch.Tensor:
    """Compute single-corner horizontal diffraction straightness map (H, W) in [0, 1]."""
    H, W = height_t.shape
    dev = height_t.device
    if len(corners_np) == 0:
        return torch.zeros((H, W), device=dev, dtype=torch.float32)

    corners = torch.from_numpy(corners_np).to(dev)
    cx, cy, hc = corners.unbind(dim=1)
    sx, sy, sz = float(station_t[0]), float(station_t[1]), float(station_t[2])
    alt = float(altitude_val)

    dx1 = cx - sx
    dy1 = cy - sy
    d1 = torch.hypot(dx1, dy1).clamp_min(1e-4)

    t = torch.linspace(0.0, 1.0, n_samples + 2, device=dev)[1:-1].view(1, -1)
    p1x = sx + t * dx1[:, None]
    p1y = sy + t * dy1[:, None]
    near_corner = torch.hypot(p1x - cx[:, None], p1y - cy[:, None]) < 1.2
    g1 = torch.stack([p1x / (W / 2.0), p1y / (H / 2.0)], dim=-1).unsqueeze(0)
    surf1 = F.grid_sample(
        height_t[None, None], g1, mode="bilinear", padding_mode="border", align_corners=False
    )[0, 0]
    surf1 = torch.where(near_corner, torch.zeros_like(surf1), surf1)
    req_zc = sz + (surf1 - sz) / t
    z_min = req_zc.max(dim=1).values.clamp_min(0.0) + 0.05
    vis_c = z_min <= hc
    if not vis_c.any():
        return torch.zeros((H, W), device=dev, dtype=torch.float32)
    cx, cy, hc, dx1, dy1, d1, z_min = [v[vis_c] for v in (cx, cy, hc, dx1, dy1, d1, z_min)]

    xs = (torch.arange(W, device=dev, dtype=torch.float32) - (W - 1) / 2.0).view(1, 1, W)
    ys = (torch.arange(H, device=dev, dtype=torch.float32) - (H - 1) / 2.0).view(1, H, 1)

    dx2 = xs - cx[:, None, None]
    dy2 = ys - cy[:, None, None]
    d2 = torch.hypot(dx2, dy2)

    z_touch = sz + (d1[:, None, None] / (d1[:, None, None] + d2.clamp_min(1e-4))) * (alt - sz)
    u1x = (dx1 / d1)[:, None, None]
    u1y = (dy1 / d1)[:, None, None]
    u2x = dx2 / d2.clamp_min(1e-4)
    u2y = dy2 / d2.clamp_min(1e-4)
    cos_theta = (u1x * u2x + u1y * u2y).clamp(-1.0, 1.0)
    theta = torch.acos(cos_theta)
    straightness = (1.0 - theta / (math.pi / 2.0)).clamp_min(0.0)

    valid_cell = (height_t < alt - 0.5).unsqueeze(0)
    cand = (
        valid_cell
        & (d2 > 0.5)
        & (z_touch >= z_min[:, None, None])
        & (z_touch <= hc[:, None, None])
        & (straightness > 0.0)
    )
    if not cand.any():
        return torch.zeros((H, W), device=dev, dtype=torch.float32)

    c_idx, r_idx, col_idx = torch.where(cand)
    src_x = cx[c_idx]
    src_y = cy[c_idx]
    src_z = z_touch[c_idx, r_idx, col_idx]
    dst_x = xs[0, 0, col_idx]
    dst_y = ys[0, r_idx, 0]
    scores = straightness[c_idx, r_idx, col_idx]

    p2x = src_x[:, None] + t * (dst_x[:, None] - src_x[:, None])
    p2y = src_y[:, None] + t * (dst_y[:, None] - src_y[:, None])
    p2z = src_z[:, None] + t * (alt - src_z[:, None])
    near_src = torch.hypot(p2x - src_x[:, None], p2y - src_y[:, None]) < 1.2
    g2 = torch.stack([p2x / (W / 2.0), p2y / (H / 2.0)], dim=-1).unsqueeze(0)
    surf2 = F.grid_sample(
        height_t[None, None], g2, mode="bilinear", padding_mode="border", align_corners=False
    )[0, 0]
    surf2 = torch.where(near_src, torch.zeros_like(surf2), surf2)
    ok = (p2z > surf2).all(dim=1)

    diff_map = torch.zeros((H, W), device=dev, dtype=torch.float32)
    if ok.any():
        flat_idx = r_idx[ok] * W + col_idx[ok]
        flat_out = torch.zeros(H * W, device=dev, dtype=torch.float32)
        flat_out.scatter_reduce_(0, flat_idx, scores[ok], reduce="amax", include_self=True)
        diff_map = flat_out.view(H, W)
    return diff_map


class GeometryEngine:
    """Caches extracted building walls/corners per unique height map for fast batch computation."""

    def __init__(self) -> None:
        self._cache: Dict[bytes, Tuple[np.ndarray, np.ndarray]] = {}

    def get_scene_geom(self, height_t: torch.Tensor) -> Tuple[np.ndarray, np.ndarray]:
        h_np = height_t.detach().cpu().numpy().astype(np.float32)
        key = h_np.tobytes()
        if key not in self._cache:
            self._cache[key] = extract_scene_geometry(h_np)
        return self._cache[key]

    def compute_batch(
        self,
        heights: torch.Tensor,
        stations: torch.Tensor,
        altitudes: torch.Tensor,
        need_reflection: bool,
        need_diffraction: bool,
        n_samples: int = 48,
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        B, H, W = heights.shape
        dev = heights.device
        refl_out = torch.zeros((B, H, W), device=dev, dtype=torch.float32) if need_reflection else None
        diff_out = torch.zeros((B, H, W), device=dev, dtype=torch.float32) if need_diffraction else None
        for b in range(B):
            walls, corners = self.get_scene_geom(heights[b])
            if refl_out is not None:
                refl_out[b] = compute_reflection_map(
                    heights[b], stations[b], float(altitudes[b]), walls, n_samples=n_samples
                )
            if diff_out is not None:
                diff_out[b] = compute_diffraction_map(
                    heights[b], stations[b], float(altitudes[b]), corners, n_samples=n_samples
                )
        return refl_out, diff_out


_GLOBAL_GEOM_ENGINE = GeometryEngine()


def make_inputs(
    heights: torch.Tensor,
    stations: torch.Tensor,
    altitudes: torch.Tensor,
    cfg: Dict[str, Any],
    precomputed: Optional[Dict[str, torch.Tensor]] = None,
) -> torch.Tensor:
    """Build normalized input tensor (B, C, H, W) matching resolve_channel_names(cfg)."""
    B, H, W = heights.shape
    dx, dy, d3 = plane_geometry(heights, stations, altitudes)
    valid = (heights < altitudes[:, None, None] - 0.5).float()
    tx_blob = torch.exp(-(dx * dx + dy * dy) / (2.0 * float(cfg["tx_sigma"]) ** 2))
    fspl = db_to_unit(free_space_gain_db(d3), cfg)
    tx_z = (stations[:, 2] / float(cfg["height_scale"]))[:, None, None].expand(B, H, W)
    alt = (altitudes / float(cfg["height_scale"]))[:, None, None].expand(B, H, W)

    chans: List[torch.Tensor] = [
        heights / float(cfg["height_scale"]),
        (altitudes[:, None, None] - heights) / float(cfg["height_scale"]),
        valid,
        tx_blob,
        fspl,
        tx_z,
        alt,
    ]

    if cfg.get("use_distance", False):
        chans.append(d3 / float(cfg["dist_scale"]))

    need_los = bool(cfg.get("use_los", False))
    need_los_cont = bool(cfg.get("use_los_cont", False))
    if need_los or need_los_cont:
        if precomputed is not None and "los" in precomputed and not need_los_cont:
            los_bin = precomputed["los"]
            min_clr = None
        else:
            los_bin, min_clr = line_of_sight(
                heights, stations, altitudes, n_samples=int(cfg.get("los_samples", 64))
            )
            if precomputed is not None and "los" in precomputed:
                los_bin = precomputed["los"]
        if need_los:
            chans.append(los_bin)
        if need_los_cont:
            assert min_clr is not None
            chans.append(0.5 + 0.5 * torch.tanh(min_clr / float(cfg.get("los_cont_scale", 5.0))))

    if cfg.get("use_height_edge", False):
        chans.append(height_edge_map(heights, scale=float(cfg.get("height_edge_scale", 20.0))))

    need_refl = bool(cfg.get("use_reflection", False))
    need_diff = bool(cfg.get("use_diffraction", False))
    if need_refl or need_diff:
        refl_t = precomputed.get("reflection") if precomputed is not None else None
        diff_t = precomputed.get("diffraction") if precomputed is not None else None
        if (need_refl and refl_t is None) or (need_diff and diff_t is None):
            comp_refl, comp_diff = _GLOBAL_GEOM_ENGINE.compute_batch(
                heights,
                stations,
                altitudes,
                need_reflection=(need_refl and refl_t is None),
                need_diffraction=(need_diff and diff_t is None),
                n_samples=int(cfg.get("geom_samples", 48)),
            )
            if refl_t is None:
                refl_t = comp_refl
            if diff_t is None:
                diff_t = comp_diff
        if need_refl:
            assert refl_t is not None
            chans.append(refl_t)
        if need_diff:
            assert diff_t is not None
            chans.append(diff_t)

    return torch.stack(chans, dim=1)


def augment_d4(
    x: torch.Tensor,
    y: torch.Tensor,
    valid: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Random dihedral D4 transformation (4 rotations x 2 reflections) per batch element."""
    B = x.shape[0]
    xo = torch.empty_like(x)
    yo = torch.empty_like(y)
    vo = torch.empty_like(valid)
    for b in range(B):
        k = int(torch.randint(0, 4, ()).item())
        flip = bool(torch.randint(0, 2, ()).item())
        xb, yb, vb = x[b], y[b], valid[b]
        if k:
            xb = torch.rot90(xb, k, (-2, -1))
            yb = torch.rot90(yb, k, (-2, -1))
            vb = torch.rot90(vb, k, (-2, -1))
        if flip:
            xb = torch.flip(xb, (-1,))
            yb = torch.flip(yb, (-1,))
            vb = torch.flip(vb, (-1,))
        xo[b], yo[b], vo[b] = xb, yb, vb
    return xo, yo, vo


class CoverageSplit:
    """In-memory split of the AIRWISE dataset with optional precomputed geometry cache."""

    def __init__(
        self,
        repo_id: str,
        split: str,
        cfg: Dict[str, Any],
        local_dir: Optional[str] = None,
        geom_cache: Optional[str] = None,
    ) -> None:
        if local_dir is not None and (Path(local_dir) / f"{split}.npz").is_file():
            path = str(Path(local_dir) / f"{split}.npz")
        else:
            from huggingface_hub import hf_hub_download

            path = hf_hub_download(repo_id, f"{split}.npz", repo_type="dataset")

        z = np.load(path, allow_pickle=False)
        self.heights = torch.from_numpy(z["heights"]).float()
        self.scene_idx = torch.from_numpy(z["scene_idx"]).long()
        self.station = torch.from_numpy(z["station_pos"]).float()
        self.altitude = torch.from_numpy(z["drone_altitude"]).float()
        self.gain = torch.from_numpy(z["path_gain_db"]).float()
        self.height_mode = z["height_mode"].astype(str) if "height_mode" in z else None
        self.cfg = cfg

        self.cached_geom: Dict[str, torch.Tensor] = {}
        if geom_cache:
            gpath = Path(geom_cache) / f"geom_{split}.npz"
            if gpath.is_file():
                gz = np.load(gpath, allow_pickle=False)
                for key in ("los", "reflection", "diffraction"):
                    if key in gz:
                        self.cached_geom[key] = torch.from_numpy(gz[key]).float()

    def __len__(self) -> int:
        return len(self.gain)

    def get_batch(
        self,
        idx: torch.Tensor,
        device: torch.device,
        augment: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        idx_cpu = idx.cpu()
        h = self.heights[self.scene_idx[idx_cpu]].to(device)
        st = self.station[idx_cpu].to(device)
        al = self.altitude[idx_cpu].to(device)
        y_db = self.gain[idx_cpu].to(device)

        precomp = (
            {k: v[idx_cpu].to(device) for k, v in self.cached_geom.items()}
            if self.cached_geom
            else None
        )
        x = make_inputs(h, st, al, self.cfg, precomputed=precomp)
        valid = x[:, 2] > 0.5
        if augment:
            x, y_db, valid = augment_d4(x, y_db, valid)
        return x, y_db, valid


# ---------------------------------------------------------------------------
# Precomputation & Sanity-Check CLI
# ---------------------------------------------------------------------------


def _run_sanity_checks(
    split: str,
    ds: CoverageSplit,
    los: np.ndarray,
    refl: np.ndarray,
    diff: np.ndarray,
    floor_db: float = -150.0,
) -> None:
    gain = ds.gain.numpy()
    h = ds.heights[ds.scene_idx].numpy()
    valid = h < ds.altitude.numpy()[:, None, None] - 0.5
    nosig = gain <= floor_db + 0.5

    seen = valid & (los > 0.5)
    hidden = valid & (los <= 0.5)
    print(f"[{split}] LoS check:")
    print(
        f"  seen:   {seen.mean()*100:5.1f}% of valid | mean gain {gain[seen].mean():6.1f} dB "
        f"| no-signal {nosig[seen].mean()*100:4.1f}%"
    )
    print(
        f"  hidden: {hidden.mean()*100:5.1f}% of valid | mean gain {gain[hidden].mean():6.1f} dB "
        f"| no-signal {nosig[hidden].mean()*100:4.1f}%"
    )

    shadow_refl = hidden & (refl > 0.0)
    shadow_norefl = hidden & (refl == 0.0)
    if shadow_refl.any() and shadow_norefl.any():
        print(
            f"[{split}] Reflection in NLoS shadow: "
            f"lit={shadow_refl.mean()*100:4.1f}% (mean {gain[shadow_refl].mean():6.1f} dB, "
            f"no-sig {nosig[shadow_refl].mean()*100:4.1f}%) vs "
            f"unlit (mean {gain[shadow_norefl].mean():6.1f} dB, "
            f"no-sig {nosig[shadow_norefl].mean()*100:4.1f}%)"
        )

    shadow_diff = hidden & (diff > 0.0)
    if shadow_diff.any():
        high_s = hidden & (diff >= 0.67)
        low_s = hidden & (diff > 0.0) & (diff < 0.34)
        if high_s.any() and low_s.any():
            print(
                f"[{split}] Diffraction in NLoS shadow: "
                f"high straightness no-sig={nosig[high_s].mean()*100:4.1f}% vs "
                f"sharp bend no-sig={nosig[low_s].mean()*100:4.1f}%"
            )


def precompute_geometry_cache(
    out_dir: str | Path,
    repo_id: str = HF_REPO,
    local_dir: Optional[str] = None,
    splits: Sequence[str] = ("train", "val", "test", "ood"),
    n_samples: int = 64,
    geom_samples: int = 48,
    mask_valid_los: bool = False,
    run_checks: bool = False,
    device_str: str = "auto",
) -> None:
    """Precompute and save los, reflection, and diffraction maps for all splits."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if device_str == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_str)

    engine = GeometryEngine()
    print(f"Precomputing geometry cache on {device} -> {out.resolve()}")

    for split in splits:
        t0 = time.perf_counter()
        ds = CoverageSplit(repo_id, split, BASE_CFG, local_dir=local_dir)
        N = len(ds)
        H, W = ds.heights.shape[1:]

        # Pre-extract unique scenes first
        for s_idx in range(len(ds.heights)):
            engine.get_scene_geom(ds.heights[s_idx])

        los_arr = np.zeros((N, H, W), dtype=np.uint8)
        refl_arr = np.zeros((N, H, W), dtype=np.float16)
        diff_arr = np.zeros((N, H, W), dtype=np.float16)

        # Compute LoS in batches
        for s in range(0, N, 64):
            e = min(s + 64, N)
            h_b = ds.heights[ds.scene_idx[s:e]].to(device)
            st_b = ds.station[s:e].to(device)
            al_b = ds.altitude[s:e].to(device)
            los_b, _ = line_of_sight(h_b, st_b, al_b, n_samples=n_samples)
            if mask_valid_los:
                valid_b = h_b < al_b[:, None, None] - 0.5
                los_b = los_b * valid_b.float()
            los_arr[s:e] = (los_b.cpu().numpy() > 0.5).astype(np.uint8)

        # Compute Reflection & Diffraction per map using cached scene polygons
        for i in range(N):
            s_idx = int(ds.scene_idx[i].item())
            h_t = ds.heights[s_idx].to(device)
            st_t = ds.station[i].to(device)
            alt_v = float(ds.altitude[i].item())
            walls, corners = engine.get_scene_geom(ds.heights[s_idx])
            r_map = compute_reflection_map(h_t, st_t, alt_v, walls, n_samples=geom_samples)
            d_map = compute_diffraction_map(h_t, st_t, alt_v, corners, n_samples=geom_samples)
            refl_arr[i] = r_map.cpu().numpy().astype(np.float16)
            diff_arr[i] = d_map.cpu().numpy().astype(np.float16)

        # Save combined training cache
        geom_path = out / f"geom_{split}.npz"
        np.savez_compressed(geom_path, los=los_arr, reflection=refl_arr, diffraction=diff_arr)

        # Also save bit-packed LoS archive for discrete visibility dataset deliverable
        los_path = out / f"los_{split}.npz"
        np.savez_compressed(
            los_path,
            los_packed=np.packbits(los_arr.reshape(-1)),
            shape=np.asarray(los_arr.shape, dtype=np.int32),
            valid_masked=np.bool_(mask_valid_los),
        )

        dt = time.perf_counter() - t0
        print(
            f"[{split:5s}] N={N:4d} | saved {geom_path.name} ({geom_path.stat().st_size/1e6:.2f} MB) "
            f"& {los_path.name} in {dt:.1f}s"
        )
        if run_checks:
            _run_sanity_checks(
                split, ds, los_arr.astype(np.float32), refl_arr.astype(np.float32), diff_arr.astype(np.float32)
            )


def main() -> None:
    p = argparse.ArgumentParser(description="Precompute AIRWISE geometry channels (LoS, reflection, diffraction)")
    p.add_argument("--repo", default=HF_REPO)
    p.add_argument("--local-dir", default=None, help="Optional local directory with <split>.npz")
    p.add_argument("--out", default="geom_cache", help="Output directory for geom_<split>.npz & los_<split>.npz")
    p.add_argument("--splits", nargs="+", default=["train", "val", "test", "ood"])
    p.add_argument("--los-samples", type=int, default=64)
    p.add_argument("--geom-samples", type=int, default=48)
    p.add_argument("--mask-valid-los", action="store_true", help="Zero LoS inside buildings (height >= alt - 0.5)")
    p.add_argument("--check", action="store_true", help="Print LoS, reflection, and diffraction sanity checks")
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    args = p.parse_args()
    precompute_geometry_cache(
        out_dir=args.out,
        repo_id=args.repo,
        local_dir=args.local_dir,
        splits=args.splits,
        n_samples=args.los_samples,
        geom_samples=args.geom_samples,
        mask_valid_los=args.mask_valid_los,
        run_checks=args.check,
        device_str=args.device,
    )


if __name__ == "__main__":
    main()
