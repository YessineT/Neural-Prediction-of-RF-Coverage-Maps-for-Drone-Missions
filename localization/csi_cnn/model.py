"""
CNN on the angle-delay power image: input (B, C, beam rows, beam cols, delay taps), output (x, y).

3D convolutions slide over the two beam axes and the delay axis. The beam axes are DFT bins, which wrap around
(the last beam is next to the first), so they are padded circularly; the delay axis is zero padded. Pooling only
shortens the delay axis (the beam grid is just 4 x 4). The features are flattened, not globally pooled, so
the head still knows *which* beam and *which* delay a path arrived in: that is where the position lives.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class Conv(nn.Module):
    def __init__(self, cin, cout, k_angle, k_delay):
        super().__init__()
        self.pa, self.pd = k_angle // 2, k_delay // 2
        self.conv = nn.Conv3d(cin, cout, (k_angle, k_angle, k_delay), bias=False)
        self.bn = nn.BatchNorm3d(cout)

    def forward(self, x):
        x = F.pad(x, (0, 0, self.pa, self.pa, self.pa, self.pa), mode="circular")   # beam axes wrap
        x = F.pad(x, (self.pd, self.pd))                                              # delay axis: zeros
        return F.gelu(self.bn(self.conv(x)))


class ADPNet(nn.Module):
    def __init__(self, in_ch, rows, cols, taps, channels=(32, 64, 128), k_angle=3, k_delay=5,
                 pool_every=1, hidden=256, dropout=0.3, head_channels=0, n_extra=0):
        super().__init__()
        layers, c, t = [], in_ch, taps
        for i, co in enumerate(channels):
            layers.append(Conv(c, co, k_angle, k_delay))
            c = co
            if (i + 1) % pool_every == 0 and t >= 4:
                layers.append(nn.MaxPool3d((1, 1, 2)))
                t //= 2
        if head_channels:   # 1x1x1 bottleneck: shrinks the flattened features (and the dense layer) before the head
            layers += [nn.Conv3d(c, head_channels, 1, bias=False), nn.BatchNorm3d(head_channels), nn.GELU()]
            c = head_channels
        self.features = nn.Sequential(*layers, nn.Flatten())
        self.n_extra = n_extra
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(c * rows * cols * t + n_extra, hidden),
                                  nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, 2))

    def forward(self, x, extra=None):
        """x: ADP images; extra: (B, n_extra) scalars added to the flattened features (e.g. received power)."""
        f = self.features(x)
        if self.n_extra:
            f = torch.cat([f, extra], 1)
        return self.head(f)
