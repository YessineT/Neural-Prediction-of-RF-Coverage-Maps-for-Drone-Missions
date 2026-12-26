"""
Data for the ADP CNN: load the CSI dataset, choose a tap window, build angle-delay power (ADP) images.

The ADP of a sample is the 2D FFT of its CSI across the 4 x 4 drone array (one FFT per polarisation), squared:
a (polarisation, beam row, beam column, delay tap) power image. It is computed on the fly in torch, so the
training noise augmentation is added to the complex CSI before the FFT, as a real receiver would see it.

Timing (same two cases as knn_baseline.py):
    abs   taps as stored, the tap index carries the time of flight (needs a synced clock); the tap window is
          chosen on the training spots only
    rel   every sample shifted so that its first arrival sits on tap `lead` (no clock sync needed)
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch

LOC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LOC))
from knn_baseline import add_noise, align, first_arrival  # noqa: E402  (same rules as the baseline)


def block_ids(xy, half=64.0, block=32.0):
    nb = int(round(2 * half / block))
    bx = np.clip(((xy[:, 0] + half) // block).astype(int), 0, nb - 1)
    by = np.clip(((xy[:, 1] + half) // block).astype(int), 0, nb - 1)
    return by * nb + bx


def validation_split(xy, split, n_val_blocks, gap, seed, block=32.0):
    """Hold out whole training blocks for model selection (never the test area). Returns fit / val masks."""
    train = split == "train"
    bid = block_ids(xy, block=block)
    cand = np.unique(bid[train])
    val_blocks = np.sort(np.random.default_rng(seed).choice(cand, size=n_val_blocks, replace=False))
    val = train & np.isin(bid, val_blocks)
    fit = train & ~val
    if gap > 0:
        d = np.sqrt(((xy[fit][:, None] - xy[val][None]) ** 2).sum(-1)).min(1)     # small sets: brute force
        idx = np.where(fit)[0]
        fit[idx[d < gap]] = False
    return fit, val, val_blocks


class CSIData:
    """Everything the training and the analysis need, already windowed. csi: (N, M, T) complex64."""

    def __init__(self, cfg):
        d = np.load(LOC / cfg["data"]["file"])
        self.cfg = cfg
        self.dcfg = json.loads(str(d["config"]))
        self.rows, self.cols = self.dcfg["rows"], self.dcfg["cols"]
        self.scene = str(d["scene_name"])
        self.heights = d["heights"]
        self.csi_raw = d["csi"][:, 0]                               # first (only) drone
        self.pos = d["positions"][:, :2].astype(np.float32)
        self.los = d["los"][:, 0]
        self.split = d["split"]
        self.train, self.test = self.split == "train", self.split == "test"
        v = cfg["data"]["val"]
        self.fit, self.val, self.val_blocks = validation_split(self.pos, self.split, v["blocks"], v["gap"], v["seed"])
        t = cfg["data"]["timing"]
        if t == "abs":
            peak = (np.abs(self.csi_raw[self.train]) ** 2).sum(1).argmax(1)
            self.start = max(0, int(np.quantile(peak, 0.01)) - 3)
            self.stop = min(self.csi_raw.shape[-1], int(np.quantile(peak, 0.99)) + 10)
        elif t == "rel":
            self.start, self.stop = 0, cfg["data"]["rel_taps"]
        else:
            raise ValueError(t)
        self.csi = self.window(self.csi_raw)
        self.half = 64.0

    def window(self, csi):
        if self.cfg["data"]["timing"] == "rel":
            csi = align(csi, first_arrival(csi), self.cfg["data"]["rel_lead"])
        return np.ascontiguousarray(csi[..., self.start:self.stop], dtype=np.complex64)

    def noisy(self, snr_db, seed=0):
        """Windowed CSI with white noise at snr_db added before the alignment (same rule as the kNN baseline)."""
        if snr_db is None:
            return self.csi
        return self.window(add_noise(self.csi_raw, snr_db, np.random.default_rng(seed)))


def adp_images(csi, rows, cols, floor_db, pol_sum, power_ref=None):
    """csi (B, M, T) complex torch -> (B, C, rows, cols, T) float in [0, 1]: log ADP relative to each sample's
    strongest bin (or power_ref), clipped floor_db below it. C = 1 (polarisations summed) or 2."""
    b, m, t = csi.shape
    npol = m // (rows * cols)
    h = csi.reshape(b, npol, rows, cols, t)
    a = torch.fft.fft2(h, dim=(2, 3), norm="ortho")
    a = torch.fft.fftshift(a, dim=(2, 3))                          # broadside beam in the middle
    p = a.real ** 2 + a.imag ** 2
    if pol_sum:
        p = p.sum(1, keepdim=True)
    ref = p.flatten(1).amax(1).view(b, 1, 1, 1, 1) if power_ref is None else power_ref
    db = 10 * torch.log10(p / ref + 1e-12)
    return (db.clamp(min=-floor_db) + floor_db) / floor_db


def torch_noise(csi, snr_db):
    """Per-sample white noise at the given SNR (dB tensor of shape (B,)), like knn_baseline.add_noise."""
    pw = (csi.real ** 2 + csi.imag ** 2).mean((1, 2), keepdim=True)
    var = pw / 10 ** (snr_db.view(-1, 1, 1) / 10)
    n = torch.complex(torch.randn_like(csi.real), torch.randn_like(csi.real)) * torch.sqrt(var / 2)
    return csi + n
