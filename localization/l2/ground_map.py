"""
Improved Level 2 network: put the received signal on the map first, then let a CNN read that map.

Step 1, fixed geometry (project): for every 3 m square of the ground, collect the power that arrives with the delay
and the direction a direct path from that square would have at the current drone position. With line of sight the
brightest square is the user. When the direct path is blocked, the reflected and diffracted paths appear as bright
squares elsewhere.
Step 2, learnt (U-Net): from this picture, the building heights and the drone position, score every square of free
ground. The estimate is the average position weighted by the scores, as for the grid head.

The delay and direction no longer have to be learnt for every drone position, only how blocked signals bend and
bounce on this map.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from core import Trainer
from straight_path import BW, C, L_MIN, steering

CONV = (1, 1, -1)           # antenna numbering of the dataset (found by straight_path.py)


def block(a, b):
    return nn.Sequential(nn.Conv2d(a, b, 3, padding=1, bias=False), nn.BatchNorm2d(b), nn.GELU(),
                         nn.Conv2d(b, b, 3, padding=1, bias=False), nn.BatchNorm2d(b), nn.GELU())


class UNet(nn.Module):
    def __init__(self, cin, w=32, dropout=0.1):
        super().__init__()
        self.e1, self.e2, self.e3, self.e4 = block(cin, w), block(w, 2 * w), block(2 * w, 4 * w), block(4 * w, 4 * w)
        self.d3, self.d2, self.d1 = block(8 * w, 2 * w), block(4 * w, w), block(2 * w, w)
        self.drop, self.out = nn.Dropout2d(dropout), nn.Conv2d(w, 1, 1)

    def forward(self, x):
        a = self.e1(x)
        b = self.e2(F.max_pool2d(a, 2))
        c = self.e3(F.max_pool2d(b, 2))
        d = self.drop(self.e4(F.max_pool2d(c, 2)))
        up = lambda t: F.interpolate(t, scale_factor=2, mode="bilinear", align_corners=False)  # noqa: E731
        y = self.d3(torch.cat([up(d), c], 1))
        y = self.d2(torch.cat([up(y), b], 1))
        return self.out(self.d1(torch.cat([up(y), a], 1)))[:, 0]


class MapTrainer(Trainer):
    N, CELL = 64, 3.0       # 64 x 64 squares of 3 m: 32 m more than the map on each side, for reflected paths

    def __init__(self, cfg, data, dev):
        super().__init__(cfg, data, dev)
        assert cfg["data"]["timing"] == "abs" and cfg["model"]["head"] == "grid"
        n, half = self.N, self.N * self.CELL / 2
        c = (np.arange(n) + 0.5) * self.CELL - half
        gx, gy = np.meshgrid(c, c)
        z = float(np.median(data.grid[:, 2]))
        cells = np.column_stack([gx.ravel(), gy.ravel(), np.full(n * n, z)]).astype(np.float32)
        inside = ((data.grid[:, :2] + half) // self.CELL).astype(int)
        flat = inside[:, 1] * n + inside[:, 0]
        ground, fit = np.zeros(n * n, bool), np.zeros(n * n, bool)
        ground[flat], fit[flat[data.g_fit]] = True, True
        self.cand = torch.from_numpy(cells).to(dev)
        self.cand_fit, self.ground = torch.from_numpy(fit).to(dev), torch.from_numpy(ground).to(dev)
        # building heights on the squares (0 outside the map)
        h = np.zeros((n, n), np.float32)
        hh = data.heights.shape[0] / 2
        i, j = ((v.reshape(n, n) + hh) for v in (gy, gx))
        ok = (i >= 0) & (i < 2 * hh) & (j >= 0) & (j < 2 * hh)
        h[ok] = data.heights[i[ok].astype(int), j[ok].astype(int)]
        self.height = torch.from_numpy(h / 60).to(dev)
        # per drone: phases of each square, delay window (4 taps around the expected delay) and its weights
        self.steer, self.tap, self.w, geo = [], [], [], []
        first = cfg["data"]["abs_taps"][0]
        nt = data.csi.shape[-1]
        for p in data.drone_pos:
            rel = cells - p
            r = np.linalg.norm(rel, axis=1)
            t = r / C * BW - L_MIN - first
            t0 = np.clip(np.floor(t).astype(int) - 1, 0, nt - 4)
            k = t0[:, None] + np.arange(4)
            w = np.sinc(k - t[:, None])
            w[t > nt - 1] = 0
            self.steer.append(torch.from_numpy(steering(rel / r[:, None], CONV).conj().astype(np.complex64)))
            self.tap.append(torch.from_numpy(k)); self.w.append(torch.from_numpy(w.astype(np.float32)))
            geo.append(np.stack([rel[:, 0] / 64, rel[:, 1] / 64, r / 64]).reshape(3, n, n))
        self.steer, self.tap, self.w = (torch.stack(v).to(dev) for v in (self.steer, self.tap, self.w))
        self.geo = torch.from_numpy(np.stack(geo).astype(np.float32)).to(dev)

    def build(self):
        torch.cuda.empty_cache()
        return UNet(2 + 3 + 3, self.cfg["model"]["dim"] // 4, self.cfg["model"]["dropout"]).to(self.dev)

    def project(self, csi, d):
        """(B, 2, N, N) power per square in dB below the brightest one, scaled to [0, 1]; one map per polarisation."""
        b, m, t = csi.shape
        out = torch.zeros(b, 2, self.N ** 2, device=csi.device)
        for k in torch.unique(d):
            i = torch.where(d == k)[0]
            h = csi[i].reshape(-1, 16, t)
            z = torch.einsum("nmt,sm->nst", h, self.steer[k])
            z = (z.gather(2, self.tap[k].expand(len(h), -1, -1)) * self.w[k]).sum(-1)
            out[i] = (z.real ** 2 + z.imag ** 2).view(len(i), 2, -1)
        fl = float(self.cfg["features"]["floor_db"])
        db = 10 * torch.log10(out / out.flatten(1).amax(1).view(-1, 1, 1).clamp_min(1e-30) + 1e-12)
        return ((db.clamp(min=-fl) + fl) / fl).view(b, 2, self.N, self.N)

    def forward(self, model, csi, d):
        with torch.no_grad():
            b = len(csi)
            p = ((self.power_db(csi) - self.p_mu) / self.p_sd).view(b, 1, 1, 1).expand(b, 1, self.N, self.N)
            fixed = torch.stack([self.height, self.ground.view(self.N, self.N).float()]).expand(b, 2, self.N, self.N)
            x = torch.cat([self.project(csi, d), self.geo[d], fixed, p], 1)
        return model(x).flatten(1).masked_fill(~self.ground, -1e4)
