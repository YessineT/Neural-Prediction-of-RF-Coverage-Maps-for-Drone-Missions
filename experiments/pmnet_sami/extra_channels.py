"""
Extra physics- and geometry-informed input channels for the PMNet runs, added WITHOUT touching yessine_port.py:

    los_cont     continuous line of sight. For every cell, the smallest clearance (metres) of the straight segment
                 station -> cell above the surface, over the los_samples points that the binary "los" channel
                 already checks. Positive = the ray passes above everything, negative = it goes through a building,
                 and the size says by how much. It is squashed to [0, 1] with 0.5 + 0.5 * tanh(clearance / scale),
                 so 0.5 is a grazing ray, the binary "los" channel is exactly (los_cont > 0.5).
    height_edge  edges of the height map. Length of the Sobel gradient of the building heights (metres per cell),
                 divided by height_edge_scale and clipped to [0, 1]. With the default scale of 5 a step of 10 m or
                 more between neighbouring cells gives 1, a flat roof or flat ground gives 0.
    diffraction  rooftop / knife-edge diffraction path-gain channel in [0, 1]. Evaluates the dominant Fresnel-Kirchhoff
                 diffraction parameter nu along each station -> cell vertical plane over the los_samples points,
                 applies the ITU-R P.526 single knife-edge diffraction loss J(nu) on top of free-space path gain,
                 and normalizes to [0, 1] with yessine_port.db_to_unit. Equals fspl in unobstructed LoS and decays
                 smoothly into shadow zones behind buildings.
    reflection   single-bounce specular building-facade reflection channel in [0, 1]. Identifies vertical building walls
                 illuminated by the transmitter (direct LoS from Tx to wall), reflects the incident ray across the
                 outward wall normal (law of reflection in 2D and vertical bounce height check on the facade),
                 verifies wall -> cell clearance against intervening buildings, and maps the reflected path gain
                 (unfolded 3D path FSPL minus wall reflection loss) to [0, 1] via yessine_port.db_to_unit.

Importing this module replaces yessine_port.make_inputs by a version that also knows these names. When none of
them is in cfg["in_channels"] the original function is called unchanged, so the earlier runs are not affected.
If any subset of ("los", "los_cont", "diffraction") is asked for, the ray sampling is done once and shared.

    python extra_channels.py        # self-test on a small synthetic scene (CPU, a few seconds)
"""
import math

import torch
import torch.nn.functional as F

import yessine_port as Y

EXTRA = ("los_cont", "height_edge", "reflection", "diffraction")
_SPECIAL = ("los", "los_cont", "height_edge", "reflection", "diffraction")
_original_make_inputs = Y.make_inputs


def ray_clearance_profile(heights, station, altitude, cfg):
    """(B, K, H, W): (ray height - surface height) in metres at each of the K = los_samples points along the
    segment from the station to each cell centre at the drone altitude. Same bilinear sampling as
    yessine_port.line_of_sight, where binary LoS is (clearance.amin(dim=1) > 0)."""
    B, H, W = heights.shape
    dev = heights.device
    t = torch.linspace(0, 1, cfg["los_samples"] + 2, device=dev)[1:-1].view(1, -1, 1, 1)
    xs = (torch.arange(W, device=dev, dtype=torch.float32) - (W - 1) / 2).view(1, 1, 1, W)
    ys = (torch.arange(H, device=dev, dtype=torch.float32) - (H - 1) / 2).view(1, 1, H, 1)
    sx, sy, sz = (station[:, k].view(B, 1, 1, 1) for k in range(3))
    px = sx + t * (xs - sx)
    py = sy + t * (ys - sy)
    pz = sz + t * (altitude.view(B, 1, 1, 1) - sz)
    grid = torch.stack(torch.broadcast_tensors(px / (W / 2), py / (H / 2)), dim=-1)
    K = t.shape[1]
    surface = F.grid_sample(
        heights[:, None], grid.view(B, K * H, W, 2), mode="bilinear", padding_mode="border", align_corners=False
    ).view(B, K, H, W)
    return pz - surface, t


def min_clearance(heights, station, altitude, cfg):
    """(B, H, W): smallest (ray height - surface height) in metres along the segment from the station to each cell
    centre at the drone altitude. Same sampling as yessine_port.line_of_sight, which is (clearance > 0)."""
    clearance, _ = ray_clearance_profile(heights, station, altitude, cfg)
    return clearance.amin(dim=1)


def height_edge(heights, cfg):
    """(B, H, W) edge strength of the height map in [0, 1] (Sobel gradient magnitude / height_edge_scale)."""
    gx, gy = Y.sobel(heights)
    return (torch.sqrt(gx ** 2 + gy ** 2) / cfg.get("height_edge_scale", 5.0)).clamp(0.0, 1.0)


def diffraction_channel(heights, station, altitude, cfg, clearance_profile=None):
    """(B, H, W) single knife-edge (ITU-R P.526) diffraction path gain normalized to [0, 1]."""
    if clearance_profile is None:
        clearance, t = ray_clearance_profile(heights, station, altitude, cfg)
    else:
        clearance, t = clearance_profile

    _, _, d3 = Y.plane_geometry(heights, station, altitude)       # (B, H, W), clamped >= 1.0 m
    wavelength = 299_792_458.0 / cfg.get("freq_hz", 2.4e9)
    t_factor = (t * (1.0 - t)).clamp_min(1e-4)                   # (1, K, 1, 1)
    r1 = torch.sqrt(wavelength * d3.unsqueeze(1) * t_factor)     # first Fresnel zone radius (B, K, H, W)
    nu = (-clearance) * math.sqrt(2.0) / r1
    nu_max = nu.amax(dim=1)                                      # dominant knife-edge along path (B, H, W)

    # ITU-R P.526 knife-edge diffraction loss J(nu) in dB (0 dB for nu <= -0.78)
    v = nu_max - 0.1
    j_db = torch.where(
        nu_max > -0.78,
        6.9 + 20.0 * torch.log10((torch.sqrt(v ** 2 + 1.0) + v).clamp_min(1e-6)),
        torch.zeros_like(nu_max),
    ).clamp_min(0.0)

    gain_db = (Y.free_space_gain_db(d3) - j_db).clamp_min(cfg["floor_db"])
    return Y.db_to_unit(gain_db, cfg)


def _segment_clear(heights, p0_xy, p0_z, p1_xy, p1_z, n_samples=32):
    """Check whether straight segments from p0 (B, N, 2)/(B, N) to p1 (B, M, 2)/(B, M) stay above `heights`.
    Returns boolean tensor (B, N, M)."""
    B, H, W = heights.shape
    dev = heights.device
    t = torch.linspace(0, 1, n_samples + 2, device=dev)[1:-1].view(1, 1, 1, n_samples)
    px = p0_xy[:, :, None, 0:1] + t * (p1_xy[:, None, :, 0:1] - p0_xy[:, :, None, 0:1])
    py = p0_xy[:, :, None, 1:2] + t * (p1_xy[:, None, :, 1:2] - p0_xy[:, :, None, 1:2])
    pz = p0_z[:, :, None, None] + t * (p1_z[:, None, :, None] - p0_z[:, :, None, None])
    N, M = p0_xy.shape[1], p1_xy.shape[1]
    grid = torch.stack([px / (W / 2), py / (H / 2)], dim=-1).view(B, N * M, n_samples, 2)
    surf = F.grid_sample(
        heights[:, None], grid, mode="bilinear", padding_mode="border", align_corners=False
    ).view(B, N, M, n_samples)
    return (pz > surf).all(dim=-1)


def reflection_channel(heights, station, altitude, cfg):
    """(B, H, W) single-bounce specular wall reflection path gain normalized to [0, 1]."""
    B, H, W = heights.shape
    dev = heights.device
    floor_db = cfg["floor_db"]
    max_db = cfg["max_db"]
    refl_loss_db = cfg.get("reflection_loss_db", 6.0)
    wall_grad_min = cfg.get("wall_grad_min", 2.0)
    max_walls = cfg.get("reflection_max_walls", 256)
    beam_sigma = cfg.get("reflection_beam_sigma", 0.12)

    # 1. Detect vertical facades and their outward horizontal unit normals
    gx, gy = Y.sobel(heights)
    grad_mag = torch.sqrt(gx ** 2 + gy ** 2)
    nx = -gx / grad_mag.clamp_min(1e-6)
    ny = -gy / grad_mag.clamp_min(1e-6)
    h_top = F.max_pool2d(heights[:, None], 3, 1, 1)[:, 0]
    h_base = -F.max_pool2d(-heights[:, None], 3, 1, 1)[:, 0]
    is_wall = (grad_mag >= wall_grad_min) & ((h_top - h_base) >= 2.0)

    xs_1d = torch.arange(W, device=dev, dtype=torch.float32) - (W - 1) / 2
    ys_1d = torch.arange(H, device=dev, dtype=torch.float32) - (H - 1) / 2
    grid_y, grid_x = torch.meshgrid(ys_1d, xs_1d, indexing="ij")

    # Score candidate walls by Tx-facing orientation and wall gradient strength
    sx, sy, sz = station[:, 0].view(B, 1, 1), station[:, 1].view(B, 1, 1), station[:, 2]
    vx_in = grid_x.unsqueeze(0) - sx
    vy_in = grid_y.unsqueeze(0) - sy
    r1_all = torch.sqrt(vx_in ** 2 + vy_in ** 2).clamp_min(1.0)
    ux_in = vx_in / r1_all
    uy_in = vy_in / r1_all
    facing = -(ux_in * nx + uy_in * ny)
    wall_score = torch.where(is_wall & (facing > 0.05), grad_mag * facing, torch.zeros_like(grad_mag))

    M = min(max_walls, H * W)
    top_scores, top_idx = torch.topk(wall_score.view(B, -1), k=M, dim=1)
    valid_wall = top_scores > 0

    wx = grid_x.reshape(-1)[top_idx]
    wy = grid_y.reshape(-1)[top_idx]
    wnx = nx.view(B, -1).gather(1, top_idx)
    wny = ny.view(B, -1).gather(1, top_idx)
    w_base = h_base.view(B, -1).gather(1, top_idx)
    w_top = h_top.view(B, -1).gather(1, top_idx)
    w_r1 = r1_all.view(B, -1).gather(1, top_idx)
    w_ux = ux_in.view(B, -1).gather(1, top_idx)
    w_uy = uy_in.view(B, -1).gather(1, top_idx)

    # 2. Check direct LoS from Tx to the candidate wall bounce points at mid-wall height
    w_z_mid = 0.5 * (w_base + w_top)
    tx_to_wall_ok = _segment_clear(
        heights,
        station[:, :2].unsqueeze(1),
        sz.unsqueeze(1),
        torch.stack([wx, wy], dim=-1),
        w_z_mid,
        n_samples=min(48, cfg["los_samples"]),
    ).squeeze(1)
    active_wall = valid_wall & tx_to_wall_ok

    # Reflected horizontal unit direction: u_ref = u_in - 2 (u_in . n) n
    dot_in = w_ux * wnx + w_uy * wny
    rx_dir = w_ux - 2.0 * dot_in * wnx
    ry_dir = w_uy - 2.0 * dot_in * wny

    # 3. Evaluate specular reflection candidates across the (H, W) grid in chunks
    best_gain_db = torch.full((B, H, W), floor_db, device=dev, dtype=torch.float32)
    best_wx = torch.zeros((B, H, W), device=dev, dtype=torch.float32)
    best_wy = torch.zeros((B, H, W), device=dev, dtype=torch.float32)
    best_wz = torch.zeros((B, H, W), device=dev, dtype=torch.float32)

    dz_total = (altitude - sz).view(B, 1, 1, 1)
    sz_4d = sz.view(B, 1, 1, 1)
    gx_4d = grid_x.view(1, 1, H, W)
    gy_4d = grid_y.view(1, 1, H, W)

    chunk = 64
    for m0 in range(0, M, chunk):
        m1 = min(m0 + chunk, M)
        act = active_wall[:, m0:m1].view(B, m1 - m0, 1, 1)
        if not act.any():
            continue
        c_wx = wx[:, m0:m1].view(B, m1 - m0, 1, 1)
        c_wy = wy[:, m0:m1].view(B, m1 - m0, 1, 1)
        c_wnx = wnx[:, m0:m1].view(B, m1 - m0, 1, 1)
        c_wny = wny[:, m0:m1].view(B, m1 - m0, 1, 1)
        c_rx = rx_dir[:, m0:m1].view(B, m1 - m0, 1, 1)
        c_ry = ry_dir[:, m0:m1].view(B, m1 - m0, 1, 1)
        c_r1 = w_r1[:, m0:m1].view(B, m1 - m0, 1, 1)
        c_base = w_base[:, m0:m1].view(B, m1 - m0, 1, 1)
        c_top = w_top[:, m0:m1].view(B, m1 - m0, 1, 1)

        dx_out = gx_4d - c_wx
        dy_out = gy_4d - c_wy
        r2 = torch.sqrt(dx_out ** 2 + dy_out ** 2).clamp_min(1.0)
        ux_out = dx_out / r2
        uy_out = dy_out / r2

        front = (ux_out * c_wnx + uy_out * c_wny) > 0.05
        cos_ang = (ux_out * c_rx + uy_out * c_ry).clamp(-1.0, 1.0)
        ang_err_sq = 2.0 * (1.0 - cos_ang)
        beam_loss_db = 4.3429448 * (ang_err_sq / (beam_sigma ** 2))

        z_bounce = sz_4d + (c_r1 / (c_r1 + r2)) * dz_total
        vert_excess = F.relu(c_base - z_bounce) + F.relu(z_bounce - c_top)
        vert_loss_db = 10.0 * vert_excess

        d_unfolded = torch.sqrt((c_r1 + r2) ** 2 + dz_total ** 2).clamp_min(1.0)
        cand_db = Y.free_space_gain_db(d_unfolded) - refl_loss_db - beam_loss_db - vert_loss_db
        cand_db = torch.where(
            act & front & (ang_err_sq < 9.0 * (beam_sigma ** 2)), cand_db, torch.full_like(cand_db, floor_db)
        )

        chunk_max, chunk_idx = cand_db.max(dim=1)
        better = chunk_max > best_gain_db
        if better.any():
            idx_exp = chunk_idx.unsqueeze(1)
            best_gain_db = torch.where(better, chunk_max, best_gain_db)
            best_wx = torch.where(better, c_wx.expand_as(cand_db).gather(1, idx_exp).squeeze(1), best_wx)
            best_wy = torch.where(better, c_wy.expand_as(cand_db).gather(1, idx_exp).squeeze(1), best_wy)
            best_wz = torch.where(better, z_bounce.gather(1, idx_exp).squeeze(1), best_wz)

    # 4. Verify wall -> Rx segment clearance for the strongest specular bounce at each cell
    has_refl = best_gain_db > floor_db + 1e-3
    if has_refl.any():
        k_wall = min(32, cfg["los_samples"])
        t_w = torch.linspace(0, 1, k_wall + 2, device=dev)[1:-1].view(1, -1, 1, 1)
        px_w = best_wx.unsqueeze(1) + t_w * (grid_x.view(1, 1, H, W) - best_wx.unsqueeze(1))
        py_w = best_wy.unsqueeze(1) + t_w * (grid_y.view(1, 1, H, W) - best_wy.unsqueeze(1))
        pz_w = best_wz.unsqueeze(1) + t_w * (altitude.view(B, 1, 1, 1) - best_wz.unsqueeze(1))
        grid_w = torch.stack([px_w / (W / 2), py_w / (H / 2)], dim=-1).view(B, k_wall * H, W, 2)
        surf_w = F.grid_sample(
            heights[:, None], grid_w, mode="bilinear", padding_mode="border", align_corners=False
        ).view(B, k_wall, H, W)
        wall_to_rx_ok = (pz_w > surf_w).all(dim=1)
        best_gain_db = torch.where(has_refl & wall_to_rx_ok, best_gain_db, torch.full_like(best_gain_db, floor_db))

    return Y.db_to_unit(best_gain_db.clamp(floor_db, max_db), cfg).clamp(0.0, 1.0)


def make_inputs_ext(heights, station, altitude, cfg=Y.CFG):
    """Drop-in replacement of yessine_port.make_inputs that also builds "los_cont", "height_edge", "reflection",
    and "diffraction"."""
    names = list(cfg["in_channels"])
    if not any(n in EXTRA for n in names):
        return _original_make_inputs(heights, station, altitude, cfg)          # earlier runs: untouched path
    base = [n for n in names if n not in _SPECIAL]
    x_base, valid = _original_make_inputs(heights, station, altitude, {**cfg, "in_channels": tuple(base)})
    cols = {n: x_base[:, i] for i, n in enumerate(base)}
    if any(n in names for n in ("los", "los_cont", "diffraction")):
        profile = ray_clearance_profile(heights, station, altitude, cfg)
        clearance = profile[0].amin(dim=1)
        if "los" in names:
            cols["los"] = (clearance > 0).float()
        if "los_cont" in names:
            cols["los_cont"] = 0.5 + 0.5 * torch.tanh(clearance / cfg.get("los_cont_scale", 10.0))
        if "diffraction" in names:
            cols["diffraction"] = diffraction_channel(heights, station, altitude, cfg, clearance_profile=profile)
    if "height_edge" in names:
        cols["height_edge"] = height_edge(heights, cfg)
    if "reflection" in names:
        cols["reflection"] = reflection_channel(heights, station, altitude, cfg)
    return torch.stack([cols[n] for n in names], dim=1), valid


Y.make_inputs = make_inputs_ext      # prepare_batch and model_predictor look make_inputs up in Y at call time


def selftest():
    B, H, W = 2, 128, 128
    heights = torch.zeros(B, H, W)
    heights[:, 40:60, 60:90] = 30.0
    heights[:, 90:100, 20:40] = 12.0
    station = torch.tensor([[-30.0, 0.0, 10.0], [-40.0, -30.0, 5.0]])
    altitude = torch.tensor([30.0, 60.0])
    base = list(Y.CFG["in_channels"])
    cfg = {
        **Y.CFG,
        "in_channels": base + ["los", "los_cont", "height_edge", "reflection", "diffraction"],
        "los_cont_scale": 10.0,
        "height_edge_scale": 5.0,
    }
    x, valid = Y.make_inputs(heights, station, altitude, cfg)
    n = len(base)
    assert x.shape == (B, n + 5, H, W), x.shape
    ref_cfg = {**Y.CFG, "in_channels": base + ["los"]}
    xr, vr = Y.make_inputs(heights, station, altitude, ref_cfg)               # original path
    assert torch.equal(x[:, :n + 1], xr) and torch.equal(valid, vr), "old channels changed"
    assert torch.equal(xr[:, n], Y.line_of_sight(heights, station, altitude, cfg)), "los differs from the original"
    los, cont, edge, refl, diff = x[:, n], x[:, n + 1], x[:, n + 2], x[:, n + 3], x[:, n + 4]
    assert torch.equal(los > 0.5, cont > 0.5), "los_cont and los disagree on the sign"
    for name_ch, ch in [("los_cont", cont), ("height_edge", edge), ("reflection", refl)]:
        assert not torch.isnan(ch).any(), f"{name_ch} contains NaN"
        assert 0.0 <= ch.min() and ch.max() <= 1.0, f"{name_ch} out of [0, 1]: [{ch.min()}, {ch.max()}]"
    assert not torch.isnan(diff).any() and diff.min() >= 0.0
    assert (edge[:, 50, 70] == 0).all() and (edge[:, 50, 59] == 1.0).all(), "edge only at the building outline"
    fspl = x[:, base.index("fspl")]
    assert (diff <= fspl + 1e-5).all(), "diffraction cannot exceed free-space path gain"
    assert torch.allclose(diff[1, :70, :45], fspl[1, :70, :45], atol=1e-4), "diffraction should match fspl in open sky"
    assert (diff[los < 0.5] < fspl[los < 0.5]).all(), "diffraction should be attenuated in NLoS shadow"
    assert (refl > 0).any(), "reflection channel should detect specular bounces off building walls"
    print(f"self-test passed. channels: {cfg['in_channels']}")
    print(
        f"  cells with line of sight: {100 * los.mean():.1f}%   los_cont mean {cont.mean():.3f}   "
        f"height_edge > 0 on {100 * (edge > 0).float().mean():.1f}% of the cells"
    )
    print(
        f"  reflection > 0 on {100 * (refl > 0).float().mean():.1f}% of cells (max {refl.max():.3f})   "
        f"diffraction mean {diff.mean():.3f}"
    )


if __name__ == "__main__":
    selftest()