"""
AIRWISE coverage-map dataset: one <split>.npz per split (train, val, test, ood), held in CPU memory as torch tensors,
and the batch preparation (inputs, target on the [0, 1] scale, validity mask, augmentation).

Each map is (scene height map 128 x 128, station position (x, y, z), drone altitude) -> ray traced path gain in dB on
the drone plane. Cells are 1 m, centred on (0, 0); array index [row, col] = [y, x].
"""
from pathlib import Path

import numpy as np
import torch

from channels import db_to_unit, make_inputs


def split_path(split, cfg):
    """Path of <split>.npz: from cfg["data_dir"] if set, otherwise downloaded once from the Hugging Face dataset
    cfg["repo_id"] (private: run `hf auth login` first) and cached by huggingface_hub."""
    if cfg.get("data_dir"):
        path = Path(cfg["data_dir"]) / f"{split}.npz"
        if not path.exists():
            raise FileNotFoundError(path)
        return path
    from huggingface_hub import hf_hub_download
    return Path(hf_hub_download(cfg["repo_id"], f"{split}.npz", repo_type="dataset", revision=cfg.get("revision"),
                                cache_dir=cfg.get("cache_dir")))


class CoverageSplit:
    """One split held in CPU memory as torch tensors. Height maps are stored once per scene and paired with the
    maps through scene_idx, so the train split takes about 0.9 GB."""

    def __init__(self, path, name, max_maps=None):
        self.name = name
        with np.load(path, allow_pickle=True) as d:
            self.heights = torch.from_numpy(np.ascontiguousarray(d["heights"], dtype=np.float32))
            self.scene_idx = torch.from_numpy(np.ascontiguousarray(d["scene_idx"], dtype=np.int64))
            self.station = torch.from_numpy(np.ascontiguousarray(d["station_pos"], dtype=np.float32))
            self.altitude = torch.from_numpy(np.ascontiguousarray(d["altitude"], dtype=np.float32))
            self.target = torch.from_numpy(np.ascontiguousarray(d["target_db"], dtype=np.float32))
            self.rt_time = np.asarray(d["rt_time"], dtype=np.float32)
            self.scene_names = d["scene_names"].astype(str)
            self.scene_source = (d["scene_source"].astype(str) if "scene_source" in d.files
                                 else np.full(len(self.scene_names), "unknown"))
        if max_maps:                                                 # quick tests: the first maps only
            n = max_maps
            self.scene_idx, self.station, self.altitude = self.scene_idx[:n], self.station[:n], self.altitude[:n]
            self.target, self.rt_time = self.target[:n], self.rt_time[:n]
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


def load_split(split, cfg, max_maps=None):
    return CoverageSplit(split_path(split, cfg), split, max_maps)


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


def prepare_batch(heights, station, altitude, target_db, cfg, augment=False):
    """Input x (B, C, H, W), target y (B, H, W) on the [0, 1] scale and validity mask (B, H, W)."""
    x, valid = make_inputs(heights, station, altitude, cfg)
    y = db_to_unit(target_db.clamp_min(cfg["floor_db"]), cfg)
    if augment:
        x, y, valid = augment_d4(x, y, valid)
    return x, y, valid
