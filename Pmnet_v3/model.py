"""model.py — Unified PMNet architecture & checkpoint utilities for AIRWISE.

Supports:
  - PMNetSlim (output_stride=8 for v3, output_stride=16 for v1) with configurable
    channel width multiplier (--width), block layout (--n-blocks), batch-norm
    momentum, and output channels (1 for standard regression, 2 for two_output).
  - Optional loading of original PMNet reference modules (pmnet_v1.py / pmnet_v3.py).
  - Unified checkpoint builder & loader compatible with both train_eval.py runs
    and legacy checkpoints.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class _ConvBnReLU(nn.Sequential):
    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        kernel_size: int,
        stride: int,
        padding: int,
        dilation: int = 1,
        relu: bool = True,
        bn_momentum: float = 0.1,
    ) -> None:
        super().__init__()
        self.add_module(
            "conv",
            nn.Conv2d(
                in_ch,
                out_ch,
                kernel_size,
                stride=stride,
                padding=padding,
                dilation=dilation,
                bias=False,
            ),
        )
        self.add_module("bn", nn.BatchNorm2d(out_ch, eps=1e-5, momentum=bn_momentum))
        if relu:
            self.add_module("relu", nn.ReLU())


class _Bottleneck(nn.Module):
    EXPANSION = 4

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        stride: int,
        dilation: int,
        downsample: bool,
        bn_momentum: float = 0.1,
    ) -> None:
        super().__init__()
        mid = out_ch // self.EXPANSION
        self.reduce = _ConvBnReLU(in_ch, mid, 1, stride, 0, 1, True, bn_momentum)
        self.conv3x3 = _ConvBnReLU(mid, mid, 3, 1, dilation, dilation, True, bn_momentum)
        self.increase = _ConvBnReLU(mid, out_ch, 1, 1, 0, 1, False, bn_momentum)
        self.shortcut = (
            _ConvBnReLU(in_ch, out_ch, 1, stride, 0, 1, False, bn_momentum)
            if downsample
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.reduce(x)
        h = self.conv3x3(h)
        h = self.increase(h)
        return F.relu(h + self.shortcut(x))


class _ResLayer(nn.Sequential):
    def __init__(
        self,
        n_layers: int,
        in_ch: int,
        out_ch: int,
        stride: int,
        dilation: int,
        multi_grids: Optional[Sequence[int]] = None,
        bn_momentum: float = 0.1,
    ) -> None:
        super().__init__()
        grids = list(multi_grids) if multi_grids is not None else [1] * n_layers
        for i in range(n_layers):
            self.add_module(
                f"block{i + 1}",
                _Bottleneck(
                    in_ch=in_ch if i == 0 else out_ch,
                    out_ch=out_ch,
                    stride=stride if i == 0 else 1,
                    dilation=dilation * grids[i],
                    downsample=(i == 0),
                    bn_momentum=bn_momentum,
                ),
            )


class _Stem(nn.Sequential):
    def __init__(self, in_ch: int, out_ch: int, bn_momentum: float = 0.1) -> None:
        super().__init__()
        self.add_module("conv1", _ConvBnReLU(in_ch, out_ch, 7, 2, 3, 1, True, bn_momentum))
        self.add_module("pool", nn.MaxPool2d(3, 2, 1, ceil_mode=True))


class _ImagePool(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, bn_momentum: float = 0.1) -> None:
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.conv = _ConvBnReLU(in_ch, out_ch, 1, 1, 0, 1, True, bn_momentum)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, _, H, W = x.shape
        h = self.conv(self.pool(x))
        return F.interpolate(h, size=(H, W), mode="bilinear", align_corners=False)


class _ASPP(nn.Module):
    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        rates: Sequence[int],
        bn_momentum: float = 0.1,
    ) -> None:
        super().__init__()
        self.add_module("c0", _ConvBnReLU(in_ch, out_ch, 1, 1, 0, 1, True, bn_momentum))
        for i, r in enumerate(rates):
            self.add_module(f"c{i + 1}", _ConvBnReLU(in_ch, out_ch, 3, 1, r, r, True, bn_momentum))
        self.add_module("imagepool", _ImagePool(in_ch, out_ch, bn_momentum))
        n_branches = len(rates) + 2
        self.add_module(
            "conv1",
            _ConvBnReLU(out_ch * n_branches, out_ch, 1, 1, 0, 1, True, bn_momentum),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        branches = [m(x) for name, m in self.named_children() if name != "conv1"]
        return self.conv1(torch.cat(branches, dim=1))


def _scale_channels(base: int, width: float) -> int:
    return max(8, int(round(base * width / 4.0)) * 4)


class PMNetSlim(nn.Module):
    """PMNet encoder-decoder with configurable width multiplier and input/output channels."""

    def __init__(
        self,
        n_blocks: Sequence[int] = (3, 3, 27, 3),
        atrous_rates: Sequence[int] = (6, 12, 18),
        multi_grids: Sequence[int] = (1, 2, 4),
        output_stride: int = 8,
        in_channels: int = 7,
        out_channels: int = 1,
        width: float = 1.0,
        bn_momentum: float = 0.1,
    ) -> None:
        super().__init__()
        if output_stride == 8:
            s = [1, 2, 1, 1]
            d = [1, 1, 2, 4]
        elif output_stride == 16:
            s = [1, 2, 2, 1]
            d = [1, 1, 1, 2]
        else:
            raise ValueError(f"output_stride must be 8 or 16, got {output_stride}")

        c0 = _scale_channels(64, width)
        c1 = _scale_channels(128, width)
        c2 = _scale_channels(256, width)
        c3 = _scale_channels(512, width)
        c4 = _scale_channels(1024, width)
        c_mid = _scale_channels(128, width)
        c_low = _scale_channels(24, width)

        self.layer1 = _Stem(in_channels, c0, bn_momentum)
        self.layer2 = _ResLayer(n_blocks[0], c0, c1, s[0], d[0], bn_momentum=bn_momentum)
        self.layer3 = _ResLayer(n_blocks[1], c1, c2, s[1], d[1], bn_momentum=bn_momentum)
        self.layer4 = _ResLayer(n_blocks[2], c2, c3, s[2], d[2], bn_momentum=bn_momentum)
        self.layer5 = _ResLayer(
            n_blocks[3], c3, c4, s[3], d[3], multi_grids=multi_grids, bn_momentum=bn_momentum
        )
        self.aspp = _ASPP(c4, c_mid, atrous_rates, bn_momentum)

        self.fc1 = _ConvBnReLU(c_mid, c_mid, 1, 1, 0, 1, True, bn_momentum)
        self.reduce = _ConvBnReLU(c1, c_low, 1, 1, 0, 1, True, bn_momentum)
        self.fc2 = nn.Sequential(
            _ConvBnReLU(c_mid + c_low, c_mid, 3, 1, 1, 1, True, bn_momentum),
            _ConvBnReLU(c_mid, c_mid, 3, 1, 1, 1, True, bn_momentum),
            nn.Conv2d(c_mid, out_channels, kernel_size=1),
        )

        self.conv_up5 = _up_stage(c4, c3, 2, 2, bn_momentum)
        self.conv_up4 = _up_stage(c3 + c3, c2, 2, 2, bn_momentum)
        self.conv_up3 = _up_stage(c2 + c2, c1, 2, 2, bn_momentum)
        self.conv_up2 = _up_stage(c1 + c1, c0, 2, 2, bn_momentum)
        self.conv_up1 = _up_stage(c0 + c0, c_low, 2, 2, bn_momentum)

        self.conv_up0 = nn.Sequential(
            nn.Conv2d(c_low + c_low, c_low, 3, padding=1, bias=False),
            nn.BatchNorm2d(c_low, momentum=bn_momentum),
            nn.ReLU(inplace=True),
            nn.Conv2d(c_low, c_low, 3, padding=1, bias=False),
            nn.BatchNorm2d(c_low, momentum=bn_momentum),
            nn.ReLU(inplace=True),
        )
        self.conv_up00 = nn.Sequential(
            nn.Conv2d(in_channels + c_low, c_low, 3, padding=1, bias=False),
            nn.BatchNorm2d(c_low, momentum=bn_momentum),
            nn.ReLU(inplace=True),
            nn.Conv2d(c_low, c_low, 3, padding=1, bias=False),
            nn.BatchNorm2d(c_low, momentum=bn_momentum),
            nn.ReLU(inplace=True),
            nn.Conv2d(c_low, out_channels, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h1 = self.layer1(x)
        h2 = self.layer2(h1)
        h3 = self.layer3(h2)
        h4 = self.layer4(h3)
        h5 = self.layer5(h4)

        ha = self.fc1(self.aspp(h5))
        ha = F.interpolate(ha, size=h2.shape[2:], mode="bilinear", align_corners=False)
        ha = self.fc2(torch.cat([ha, self.reduce(h2)], dim=1))
        ha = F.interpolate(ha, size=x.shape[2:], mode="bilinear", align_corners=False)

        hu5 = self.conv_up5(h5)
        hu5 = F.interpolate(hu5, size=h4.shape[2:], mode="bilinear", align_corners=False)
        hu4 = self.conv_up4(torch.cat([hu5, h4], dim=1))
        hu4 = F.interpolate(hu4, size=h3.shape[2:], mode="bilinear", align_corners=False)
        hu3 = self.conv_up3(torch.cat([hu4, h3], dim=1))
        hu3 = F.interpolate(hu3, size=h2.shape[2:], mode="bilinear", align_corners=False)
        hu2 = self.conv_up2(torch.cat([hu3, h2], dim=1))
        hu2 = F.interpolate(hu2, size=h1.shape[2:], mode="bilinear", align_corners=False)
        hu1 = self.conv_up1(torch.cat([hu2, h1], dim=1))
        hu1 = F.interpolate(hu1, size=x.shape[2:], mode="bilinear", align_corners=False)

        hu0 = self.conv_up0(torch.cat([hu1, hu1], dim=1))
        hu00 = self.conv_up00(torch.cat([hu0, x], dim=1))
        return ha + hu00


def _up_stage(in_ch: int, out_ch: int, kernel: int, stride: int, bn_momentum: float) -> nn.Sequential:
    return nn.Sequential(
        nn.ConvTranspose2d(in_ch, out_ch, kernel, stride=stride, bias=False),
        nn.BatchNorm2d(out_ch, momentum=bn_momentum),
        nn.ReLU(inplace=True),
    )


class Squeezed(nn.Module):
    """Squeezes channel dimension when out_channels == 1 so output is (B, H, W)."""

    def __init__(self, inner: nn.Module) -> None:
        super().__init__()
        self.inner = inner

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.inner(x)
        return y.squeeze(1) if y.ndim == 4 and y.shape[1] == 1 else y


def load_pmnet_module(pmnet_dir: str, variant: str):
    path = Path(pmnet_dir) / f"pmnet_{variant}.py"
    if not path.is_file():
        raise FileNotFoundError(f"Expected {path}; pass --pmnet-dir pointing to PMNet/models")
    spec = importlib.util.spec_from_file_location(f"pmnet_{variant}", path)
    mod = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def build_model(
    in_channels: int,
    variant: str = "v3",
    n_blocks: Sequence[int] = (3, 3, 27, 3),
    width: Optional[float] = 0.5,
    bn_momentum: float = 0.1,
    pmnet_dir: str = "",
    out_channels: int = 1,
    squeeze: bool = True,
) -> nn.Module:
    """Construct PMNetSlim (default) or external reference PMNet with matching channels."""
    if width is not None or not pmnet_dir:
        m: nn.Module = PMNetSlim(
            n_blocks=list(n_blocks),
            atrous_rates=[6, 12, 18],
            multi_grids=[1, 2, 4],
            output_stride=8 if variant == "v3" else 16,
            in_channels=in_channels,
            out_channels=out_channels,
            width=1.0 if width is None else float(width),
            bn_momentum=bn_momentum,
        )
    else:
        mod = load_pmnet_module(pmnet_dir, variant)
        m = mod.PMNet(
            n_blocks=list(n_blocks),
            atrous_rates=[6, 12, 18],
            multi_grids=[1, 2, 4],
            output_stride=8 if variant == "v3" else 16,
        )
        old = m.layer1.conv1.conv
        m.layer1.conv1.conv = nn.Conv2d(
            in_channels,
            old.out_channels,
            kernel_size=old.kernel_size,
            stride=old.stride,
            padding=old.padding,
            bias=False,
        )
        old_up = m.conv_up00[0]
        m.conv_up00[0] = nn.Conv2d(
            in_channels + (old_up.in_channels - 2),
            old_up.out_channels,
            kernel_size=old_up.kernel_size,
            padding=old_up.padding,
            bias=False,
        )
        if out_channels != 1:
            old_fc = m.fc2[-1]
            m.fc2[-1] = nn.Conv2d(old_fc.in_channels, out_channels, kernel_size=1)
            old_last = m.conv_up00[-1]
            m.conv_up00[-1] = nn.Conv2d(old_last.in_channels, out_channels, kernel_size=1)

    return Squeezed(m) if (squeeze and out_channels == 1) else m


def load_checkpoint(
    ckpt_path: str | Path,
    device: torch.device,
    pmnet_dir: str = "",
) -> Tuple[nn.Module, Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
    """Load any AIRWISE checkpoint (train_eval.py or legacy train_yessine_setup / train_pmnet_2).

    Returns (model_in_eval_mode, model_kwargs, cfg, raw_checkpoint_dict).
    """
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg: Dict[str, Any] = dict(ck.get("cfg", {}))

    if "model_kwargs" in ck:
        mk = dict(ck["model_kwargs"])
    else:
        # Legacy checkpoint compatibility
        args = ck.get("args", {})
        channels = ck.get("channels", [])
        in_ch = len(channels) if channels else 7
        mk = {
            "in_channels": in_ch,
            "variant": args.get("variant", "v3"),
            "n_blocks": args.get("n_blocks", [3, 3, 27, 3]),
            "width": args.get("width", None),
            "bn_momentum": args.get("bn_momentum", 0.1),
            "out_channels": 2 if cfg.get("floor_method") == "two_output" else 1,
        }
        if "floor_db" not in cfg:
            cfg["floor_db"] = -150.0
            cfg["max_db"] = 0.0 if channels else -50.0

    model = build_model(
        in_channels=mk["in_channels"],
        variant=mk.get("variant", "v3"),
        n_blocks=mk.get("n_blocks", (3, 3, 27, 3)),
        width=mk.get("width", 0.5),
        bn_momentum=mk.get("bn_momentum", 0.1),
        pmnet_dir=pmnet_dir,
        out_channels=mk.get("out_channels", 1),
        squeeze=(mk.get("out_channels", 1) == 1),
    ).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    return model, mk, cfg, ck
