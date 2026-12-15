"""
predict_radio_map: building height map + transmitter position + drone altitude -> radio map (path gain, dB).

Runs the frozen RMTransformer (8.24 M parameters, 60 epochs, test / OOD MAE 2.62 / 2.83 dB) of
training/runs/architecture_comparison_60ep/rmt_large_s0/best.pt. All 10 input channels are built here, from the
geometry only, with exactly the code the model was trained with (training/kara/airwise_pipeline.py, sections 3 and 4):

    height, rel_height, valid, tx, fspl, tx_z, altitude, los, reflection, diffraction

The reflection and diffraction maps follow M. Ben Mefteh's method (one wall bounce, image method; bending around a
convex building corner).

Grid and frame (same as the AIRWISE dataset):
    - the map is 128 x 128 cells of 1 m (a 128 m x 128 m tile); cell [i, j] is centred at
      x = j - 63.5 m, y = i - 63.5 m (origin at the tile centre, row i = y, column j = x);
    - heights[i, j] = height of the surface (ground or roof) in m; flat ground = 0;
    - transmitter (x, y, z) in m in the same frame; z in the same vertical frame as the heights
      (the training stations stand 1 to 10 m above the ground, inside the tile);
    - altitude = height of the drone in m, same vertical frame (trained at 15, 30, 45 and 60 m).
Frequency 2.4 GHz. Output: path gain in dB, between -150 dB (no signal) and -50 dB, at the drone altitude.
Received power = transmit power (dBm) + antenna gains + path gain (dB).

Runs on a GPU when there is one, otherwise on the CPU.
"""

import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.ndimage import label as cc_label
from skimage.measure import approximate_polygon, find_contours

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CHECKPOINT = REPO_ROOT / "training/runs/architecture_comparison_60ep/rmt_large_s0/best.pt"
N_CELLS = 128

# settings of the training run (cfg of best.pt); load_model checks that the checkpoint agrees with them
CFG = dict(freq_hz=2.4e9, floor_db=-150.0, max_db=-50.0, height_scale=60.0, tx_sigma=1.0, los_samples=96,
           in_channels=("height", "rel_height", "valid", "tx", "fspl", "tx_z", "altitude", "los", "reflection",
                        "diffraction"),
           window=8, mbconv_expand=4, drop_path=0.1)
WAVELENGTH = 299_792_458.0 / CFG["freq_hz"]


# ================================================================================ inputs (airwise_pipeline section 3)
def db_to_unit(db):
    return (db - CFG["floor_db"]) / (CFG["max_db"] - CFG["floor_db"])


def unit_to_db(u):
    return u * (CFG["max_db"] - CFG["floor_db"]) + CFG["floor_db"]


def free_space_gain_db(d):
    return 20.0 * torch.log10(WAVELENGTH / (4.0 * math.pi * d))


def plane_geometry(heights, station, altitude):
    """dx, dy (B,H,W) from the station to every cell centre, and the 3D distance to the drone plane."""
    B, H, W = heights.shape
    dev = heights.device
    xs = torch.arange(W, device=dev, dtype=torch.float32) - (W - 1) / 2
    ys = torch.arange(H, device=dev, dtype=torch.float32) - (H - 1) / 2
    dx = xs.view(1, 1, W) - station[:, 0].view(B, 1, 1)
    dy = ys.view(1, H, 1) - station[:, 1].view(B, 1, 1)
    dz = (altitude - station[:, 2]).view(B, 1, 1)
    d3 = torch.sqrt(dx ** 2 + dy ** 2 + dz ** 2).clamp_min(1.0)
    return dx.expand(B, H, W), dy.expand(B, H, W), d3


def los_clearance(heights, station, altitude):
    """Smallest height (m) of the segment station -> cell centre (at the drone altitude) above the surface."""
    B, H, W = heights.shape
    dev = heights.device
    t = torch.linspace(0, 1, CFG["los_samples"] + 2, device=dev)[1:-1].view(1, -1, 1, 1)
    xs = (torch.arange(W, device=dev, dtype=torch.float32) - (W - 1) / 2).view(1, 1, 1, W)
    ys = (torch.arange(H, device=dev, dtype=torch.float32) - (H - 1) / 2).view(1, 1, H, 1)
    sx, sy, sz = (station[:, k].view(B, 1, 1, 1) for k in range(3))
    px = sx + t * (xs - sx)
    py = sy + t * (ys - sy)
    pz = sz + t * (altitude.view(B, 1, 1, 1) - sz)
    grid = torch.stack(torch.broadcast_tensors(px / (W / 2), py / (H / 2)), dim=-1)
    K = t.shape[1]
    surface = F.grid_sample(heights[:, None], grid.view(B, K * H, W, 2), mode="bilinear", padding_mode="border",
                            align_corners=False).view(B, K, H, W)
    return (pz - surface).amin(dim=1)


def make_inputs(heights, station, altitude, reflection, diffraction):
    """Model input (B, 10, H, W) and mask of the cells below the drone altitude (B, H, W).
    reflection: uint8 0..3, diffraction: uint8 0..255 (as stored for training)."""
    B, H, W = heights.shape
    dx, dy, d3 = plane_geometry(heights, station, altitude)
    alt = altitude.view(B, 1, 1)
    valid = heights < alt - 0.5
    hs = CFG["height_scale"]
    channels = dict(
        height=heights / hs,
        rel_height=(alt - heights) / hs,
        valid=valid.float(),
        tx=torch.exp(-(dx ** 2 + dy ** 2) / (2 * CFG["tx_sigma"] ** 2)),
        fspl=db_to_unit(free_space_gain_db(d3)),
        tx_z=(station[:, 2] / hs).view(B, 1, 1).expand(B, H, W),
        altitude=(alt / hs).expand(B, H, W),
        los=(los_clearance(heights, station, altitude) > 0).float(),
        reflection=reflection.float() / 3,
        diffraction=diffraction.float() / 255,
    )
    return torch.stack([channels[c] for c in CFG["in_channels"]], dim=1), valid


# ===================================================== reflection and diffraction maps (airwise_pipeline section 4)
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
                if L < 2: continue
                nx, ny = -(by - ay) / L, (bx - ax_) / L
                mx, my = (ax_ + bx) / 2, (ay + by) / 2
                i, j = int(np.clip(round(my + 0.8 * ny + 63.5), 0, 127)), int(np.clip(round(mx + 0.8 * nx + 63.5), 0, 127))
                if lab[i, j] == b: nx, ny = -nx, -ny
                i, j = int(np.clip(round(my - 0.8 * ny + 63.5), 0, 127)), int(np.clip(round(mx - 0.8 * nx + 63.5), 0, 127))
                hb = H[i, j] if lab[i, j] == b else H[lab == b].max()
                segs.append((ax_, ay, bx, by, nx, ny, hb))
    return np.array(segs, np.float32).reshape(-1, 7)


@torch.no_grad()
def reflection_one(H, segs, sx, sy, sz, alt, steps=64, device="cpu"):
    """one map: number of walls (0, 1, 2, 3+) that send a one-bounce ray to each square"""
    Ht = torch.as_tensor(H, device=device).float().reshape(-1)
    out = torch.zeros(128 * 128, device=device)
    if len(segs) == 0:
        return out.reshape(128, 128).to(torch.uint8).cpu().numpy()

    def blocked(x0, y0, z0, x1, y1, z1):
        hit = torch.zeros_like(x1, dtype=torch.bool)
        for t in torch.linspace(0.01, 0.99, steps, device=device):
            px, py, pz = x0 + t * (x1 - x0), y0 + t * (y1 - y0), z0 + t * (z1 - z0)
            ci = (py + 63.5).round().clamp(0, 127).long(); cj = (px + 63.5).round().clamp(0, 127).long()
            hit |= Ht[ci * 128 + cj] > pz
        return hit
    S = torch.as_tensor(segs, device=device)
    ax_, ay, bx, by, nx, ny, hb = (S[:, c, None, None] for c in range(7))
    ds = (sx - ax_) * nx + (sy - ay) * ny
    ii, jj = torch.meshgrid(torch.arange(128, device=device), torch.arange(128, device=device), indexing="ij")
    X, Y = (jj - 63.5).float(), (ii - 63.5).float()
    dc = (X - ax_) * nx + (Y - ay) * ny
    mx, my = sx - 2 * ds * nx, sy - 2 * ds * ny
    t = ds / (dc + ds + 1e-6)
    Px, Py = mx + t * (X - mx), my + t * (Y - my)
    dx, dy = bx - ax_, by - ay
    u = ((Px - ax_) * dx + (Py - ay) * dy) / (dx ** 2 + dy ** 2)
    zP = sz + t * (alt - sz)
    valid = torch.as_tensor(H < alt - 0.5, device=device)
    cand = (ds > 0.3) & (dc > 0.3) & (u > 0.02) & (u < 0.98) & (zP < hb) & valid
    s_, i_, j_ = cand.nonzero(as_tuple=True)
    if len(s_):
        px0 = Px[s_, i_, j_] + 0.6 * nx[s_, 0, 0]; py0 = Py[s_, i_, j_] + 0.6 * ny[s_, 0, 0]; pz0 = zP[s_, i_, j_]
        xs, ys = X[i_, j_], Y[i_, j_]
        ok = ~blocked(torch.full_like(px0, sx), torch.full_like(px0, sy), torch.full_like(px0, sz), px0, py0, pz0) \
             & ~blocked(px0, py0, pz0, xs, ys, torch.full_like(px0, alt))
        out.index_add_(0, (i_ * 128 + j_)[ok], torch.ones(int(ok.sum()), device=device))
    return out.clamp(max=3).reshape(128, 128).to(torch.uint8).cpu().numpy()


def corners_of_town(H):
    """convex building corners: position (x, y), building height"""
    lab, nb = cc_label(H > 1.0)
    out = []
    for b in range(1, nb + 1):
        m = np.pad(lab == b, 1).astype(float)
        hb = H[lab == b].max()
        for c in find_contours(m, 0.5):
            poly = approximate_polygon(c, tolerance=0.8)[:-1]
            n = len(poly)
            if n < 3: continue
            for i in range(n):
                p, q, r = poly[i - 1], poly[i], poly[(i + 1) % n]
                cx, cy = q[1] - 64.5, q[0] - 64.5
                u = np.array([q[1] - p[1], q[0] - p[0]]); v = np.array([r[1] - q[1], r[0] - q[0]])
                if np.hypot(*u) < 1.5 or np.hypot(*v) < 1.5: continue
                d = -(u / np.hypot(*u)) + (v / np.hypot(*v))
                if np.hypot(*d) < 1e-3: continue
                d = d / np.hypot(*d)
                for sgn in (1, -1):
                    ox, oy = cx + sgn * 1.0 * d[0], cy + sgn * 1.0 * d[1]
                    i_, j_ = int(np.clip(round(oy + 63.5), 0, 127)), int(np.clip(round(ox + 63.5), 0, 127))
                    if lab[i_, j_] != b:
                        ix, iy = cx - sgn * 1.0 * d[0], cy - sgn * 1.0 * d[1]
                        i2, j2 = int(np.clip(round(iy + 63.5), 0, 127)), int(np.clip(round(ix + 63.5), 0, 127))
                        if lab[i2, j2] == b:
                            out.append((cx + sgn * 0.7 * d[0], cy + sgn * 0.7 * d[1], hb))
                        break
    return np.array(out, np.float32).reshape(-1, 3)


@torch.no_grad()
def diffraction_one(H, corners, sx, sy, sz, alt, steps=64, device="cpu"):
    """one map: 255 x (1 - bend / 90 deg) of the straightest antenna -> corner -> square path (uint8)"""
    Ht = torch.as_tensor(H, device=device).float().reshape(-1)
    out = torch.zeros(128 * 128, device=device)
    if len(corners) == 0:
        return out.reshape(128, 128).cpu().numpy().astype(np.uint8)

    def hat(px, py):
        ci = (py + 63.5).round().clamp(0, 127).long(); cj = (px + 63.5).round().clamp(0, 127).long()
        return Ht[ci * 128 + cj]
    C = torch.as_tensor(corners, device=device)
    cx, cy, hc = C[:, 0], C[:, 1], C[:, 2]
    s = torch.linspace(0.02, 0.98, steps, device=device)[:, None]
    h1 = hat(sx + s * (cx - sx), sy + s * (cy - sy))
    zmin = (sz + (h1 - sz) / s).max(0).values
    ok_c = zmin <= hc
    if not ok_c.any(): return out.reshape(128, 128).cpu().numpy().astype(np.uint8)
    cx, cy, hc, zmin = cx[ok_c], cy[ok_c], hc[ok_c], zmin[ok_c]
    ii, jj = torch.meshgrid(torch.arange(128, device=device), torch.arange(128, device=device), indexing="ij")
    X, Y = (jj - 63.5).float().reshape(-1), (ii - 63.5).float().reshape(-1)
    valid = torch.as_tensor(H < alt - 0.5, device=device).reshape(-1)
    d1 = torch.hypot(cx - sx, cy - sy)[:, None]
    d2 = torch.hypot(X[None] - cx[:, None], Y[None] - cy[:, None])
    zc = sz + d1 / (d1 + d2 + 1e-6) * (alt - sz)
    ax_, ay = (cx - sx)[:, None] / (d1 + 1e-6), (cy - sy)[:, None] / (d1 + 1e-6)
    bx, by = (X[None] - cx[:, None]) / (d2 + 1e-6), (Y[None] - cy[:, None]) / (d2 + 1e-6)
    bend = torch.rad2deg(torch.acos((ax_ * bx + ay * by).clamp(-1, 1)))
    cand = (zc <= hc[:, None]) & (zc >= zmin[:, None]) & valid[None] & (d2 > 1.0) & (bend < 90)
    k_, n_ = cand.nonzero(as_tuple=True)
    score = torch.zeros_like(bend)
    if len(k_):
        x0, y0, z0 = cx[k_], cy[k_], zc[k_, n_]
        x1, y1 = X[n_], Y[n_]
        free = torch.ones_like(x0, dtype=torch.bool)
        for t in torch.linspace(0.03, 0.97, steps, device=device):
            free &= ~(hat(x0 + t * (x1 - x0), y0 + t * (y1 - y0)) > z0 + t * (alt - z0))
        score[k_[free], n_[free]] = 1 - bend[k_[free], n_[free]] / 90
    out = score.max(0).values
    return (out * 255).round().reshape(128, 128).to(torch.uint8).cpu().numpy()


# ===================================================================== RMTransformer (airwise_pipeline section 5)
def drop_path(x, p, training):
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
    def __init__(self, dim, size, head_dim=32):
        super().__init__()
        assert dim % head_dim == 0
        self.heads, self.head_dim = dim // head_dim, head_dim
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)
        self.rel_bias = nn.Parameter(torch.zeros(self.heads, (2 * size - 1) ** 2))
        c = torch.stack(torch.meshgrid(torch.arange(size), torch.arange(size), indexing="ij")).flatten(1)
        rel = c[:, :, None] - c[:, None, :] + size - 1
        self.register_buffer("rel_index", rel[0] * (2 * size - 1) + rel[1], persistent=False)

    def forward(self, x):
        Bp, N, C = x.shape
        q, k, v = self.qkv(x).view(Bp, N, 3, self.heads, self.head_dim).permute(2, 0, 3, 1, 4).unbind(0)
        bias = self.rel_bias[:, self.rel_index].unsqueeze(0).to(q.dtype)
        x = F.scaled_dot_product_attention(q, k, v, attn_mask=bias)
        return self.proj(x.transpose(1, 2).reshape(Bp, N, C))


def window_partition(x, p):
    B, H, W, C = x.shape
    return x.view(B, H // p, p, W // p, p, C).permute(0, 1, 3, 2, 4, 5).reshape(-1, p * p, C)


def window_reverse(t, p, B, H, W):
    return t.view(B, H // p, W // p, p, p, -1).permute(0, 1, 3, 2, 4, 5).reshape(B, H, W, -1)


def grid_partition(x, g):
    B, H, W, C = x.shape
    return x.view(B, g, H // g, g, W // g, C).permute(0, 2, 4, 1, 3, 5).reshape(-1, g * g, C)


def grid_reverse(t, g, B, H, W):
    return t.view(B, H // g, W // g, g, g, -1).permute(0, 3, 1, 4, 2, 5).reshape(B, H, W, -1)


class PartitionAttention(nn.Module):
    def __init__(self, dim, mode, size, head_dim=32, mlp_ratio=4, drop_path=0.0):
        super().__init__()
        self.mode, self.size = mode, size
        self.norm1 = nn.LayerNorm(dim)
        self.attn = RelPosAttention(dim, size, head_dim)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, dim * mlp_ratio), nn.GELU(), nn.Linear(dim * mlp_ratio, dim))
        self.drop_path = DropPath(drop_path)

    def forward(self, x):
        B, H, W, _ = x.shape
        s = self.size
        part, rev = (window_partition, window_reverse) if self.mode == "block" else (grid_partition, grid_reverse)
        x = x + self.drop_path(rev(self.attn(part(self.norm1(x), s)), s, B, H, W))
        return x + self.drop_path(self.mlp(self.norm2(x)))


class MaxViTBlock(nn.Module):
    def __init__(self, cin, cout, stride, window, head_dim, expand, drop_path):
        super().__init__()
        self.mbconv = MBConv(cin, cout, stride, expand, drop_path=drop_path)
        self.block_attn = PartitionAttention(cout, "block", window, head_dim, drop_path=drop_path)
        self.grid_attn = PartitionAttention(cout, "grid", window, head_dim, drop_path=drop_path)

    def forward(self, x):
        x = self.mbconv(x).permute(0, 2, 3, 1)
        x = self.grid_attn(self.block_attn(x))
        return x.permute(0, 3, 1, 2).contiguous()


class DecoderBlock(nn.Module):
    def __init__(self, cin, cskip, cout):
        super().__init__()
        self.up = nn.ConvTranspose2d(cin, cout, 2, stride=2)
        self.fuse = nn.Sequential(conv_bn_act(cout + cskip, cout), conv_bn_act(cout, cout))

    def forward(self, x, skip):
        return self.fuse(torch.cat([self.up(x), skip], dim=1))


class RMTransformer(nn.Module):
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
        skips = [stem_dim, *dims[:-1]]
        self.decoder, c = nn.ModuleList(), dims[-1]
        for cs in reversed(skips):
            self.decoder.append(DecoderBlock(c, cs, cs))
            c = cs
        self.head = nn.Sequential(conv_bn_act(c, c // 2), nn.Conv2d(c // 2, out_ch, 1))

    def forward(self, x):
        feats = [self.stem(x)]
        for stage in self.stages:
            feats.append(stage(feats[-1]))
        y = feats[-1]
        for block, skip in zip(self.decoder, reversed(feats[:-1])):
            y = block(y, skip)
        out = self.head(y)
        return out.squeeze(1) if self.out_ch == 1 else out


# ========================================================================================================= public API
def default_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_model(checkpoint=DEFAULT_CHECKPOINT, device=None):
    """The frozen RMTransformer, in eval mode, on `device` (default: GPU if available, else CPU)."""
    device = torch.device(device) if device is not None else default_device()
    ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
    cfg = ck["cfg"]
    for k in ("freq_hz", "floor_db", "max_db", "height_scale", "tx_sigma", "los_samples", "window", "mbconv_expand"):
        assert cfg[k] == CFG[k], f"checkpoint {k}={cfg[k]} differs from this code ({CFG[k]})"
    assert tuple(cfg["in_channels"]) == CFG["in_channels"], cfg["in_channels"]
    assert cfg.get("floor_method", "none") == "none"
    kw = {k: v for k, v in ck["model_kwargs"].items() if k not in ("arch", "size")}
    model = RMTransformer(in_ch=len(CFG["in_channels"]), window=cfg["window"], mbconv_expand=cfg["mbconv_expand"],
                          drop_path=cfg["drop_path"], out_ch=1, **kw)
    model.load_state_dict(ck["model"])
    return model.to(device).eval()


def reflection_diffraction_maps(heights, tx_position, altitude, normalized=True, device="cpu"):
    """Reflection and diffraction input maps of a 128 m x 128 m tile, exactly as the model was trained with.

    heights      (128, 128) array, surface height in m, cell [i, j] at x = j - 63.5, y = i - 63.5.
    tx_position  (x, y, z) in m, or an (N, 3) array of N transmitters.
    altitude     drone altitude in m: one number, or N numbers.
    normalized   True (default): float32 maps ready to feed the model, the 9th and 10th input channels
                 (reflection = count / 3, diffraction = value / 255, both in [0, 1]).
                 False: the stored form, reflection uint8 0..3 (walls giving a one-bounce path, 3 = 3 or more),
                 diffraction uint8 0..255 (255 x (1 - bend / 90 deg) of the straightest path around a building corner).

    Returns (reflection, diffraction), each (128, 128), or (N, 128, 128) for N transmitters."""
    h = _check_heights(heights)
    tx = np.asarray(tx_position, dtype=np.float32)
    single = tx.ndim == 1
    tx = tx.reshape(-1, 3)
    alt = np.broadcast_to(np.asarray(altitude, dtype=np.float32).reshape(-1), (len(tx),))
    walls, corners = walls_of_town(h), corners_of_town(h)          # once per tile
    refl = np.stack([reflection_one(h, walls, *map(float, t), float(a), device=device) for t, a in zip(tx, alt)])
    diff = np.stack([diffraction_one(h, corners, *map(float, t), float(a), device=device) for t, a in zip(tx, alt)])
    if normalized:
        refl, diff = refl.astype(np.float32) / 3, diff.astype(np.float32) / 255
    return (refl[0], diff[0]) if single else (refl, diff)


_MODEL_CACHE = {}


def _check_heights(heights):
    h = np.asarray(heights, dtype=np.float32)
    if h.shape != (N_CELLS, N_CELLS):
        raise ValueError(f"heights must be a {N_CELLS} x {N_CELLS} map of 1 m cells (got {h.shape})")
    return h


@torch.no_grad()
def predict_radio_map(heights, tx_position, altitude, model=None, device=None, batch_size=16,
                      mask_buildings=False, return_inputs=False):
    """Radio map (path gain, dB) of a 128 m x 128 m tile.

    heights      (128, 128) array, surface height in m (ground or roof), cell [i, j] at x = j - 63.5, y = i - 63.5.
    tx_position  (x, y, z) in m, or an (N, 3) array of N transmitters (one map each).
    altitude     drone altitude in m: one number, or N numbers (one per transmitter).
    model        from load_model(); loaded (and cached) on the first call if None.
    mask_buildings  True: cells where the drone cannot be (surface less than 0.5 m below the drone) are NaN.
                 The model was never scored there, so do not use those values.
    return_inputs   True: also return the (N, 10, 128, 128) model inputs.

    Returns (128, 128) for one transmitter, (N, 128, 128) for N transmitters, float32, in dB
    (-150 dB = no signal, at most -50 dB).
    """
    h = _check_heights(heights)
    tx = np.asarray(tx_position, dtype=np.float32)
    single = tx.ndim == 1
    tx = tx.reshape(-1, 3)
    n = len(tx)
    alt = np.broadcast_to(np.asarray(altitude, dtype=np.float32).reshape(-1), (n,)).copy()

    if model is None:
        dev = torch.device(device) if device is not None else default_device()
        if dev not in _MODEL_CACHE:
            _MODEL_CACHE[dev] = load_model(device=dev)
        model = _MODEL_CACHE[dev]
    dev = next(model.parameters()).device

    walls, corners = walls_of_town(h), corners_of_town(h)          # once per tile
    refl = np.stack([reflection_one(h, walls, *map(float, tx[k]), float(alt[k]), device=dev) for k in range(n)])
    diff = np.stack([diffraction_one(h, corners, *map(float, tx[k]), float(alt[k]), device=dev) for k in range(n)])

    ht = torch.as_tensor(h, device=dev)
    out, xs = [], []
    for s in range(0, n, batch_size):
        e = min(s + batch_size, n)
        heights_b = ht.expand(e - s, N_CELLS, N_CELLS).contiguous()
        x, valid = make_inputs(heights_b, torch.as_tensor(tx[s:e], device=dev), torch.as_tensor(alt[s:e], device=dev),
                               torch.as_tensor(refl[s:e], device=dev), torch.as_tensor(diff[s:e], device=dev))
        use_amp = dev.type == "cuda"
        amp_dtype = torch.bfloat16 if use_amp and torch.cuda.is_bf16_supported() else torch.float16
        with torch.autocast(device_type=dev.type, dtype=amp_dtype, enabled=use_amp):
            y = model(x).float()
        db = unit_to_db(y.clamp(0.0, 1.0))
        if mask_buildings:
            db = torch.where(valid, db, torch.full_like(db, float("nan")))
        out.append(db.cpu().numpy())
        if return_inputs:
            xs.append(x.cpu().numpy())
    db = np.concatenate(out).astype(np.float32)
    if single:
        db = db[0]
    if return_inputs:
        x = np.concatenate(xs)
        return db, (x[0] if single else x)
    return db
