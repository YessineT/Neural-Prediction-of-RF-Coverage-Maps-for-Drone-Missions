"""
Input channels of the network, computed on the GPU from the height map, the station position and the drone altitude.
make_inputs(heights, station, altitude, cfg) stacks the channels named in cfg["in_channels"], in that order.

Base channels (Yessine's RMTransformer setup, so that PMNet sees exactly the same inputs):
    height       building / terrain height / height_scale
    rel_height   (drone altitude - height) / height_scale
    valid        1 where the drone plane is above the surface
    tx           Gaussian marker at the station (tx_sigma cells wide)
    fspl         free-space path gain from the station to the drone plane, on the [0, 1] scale
    tx_z         station height / height_scale (constant image)
    altitude     drone altitude / height_scale (constant image)

Physics channels:
    los          1 where the straight segment station -> cell (at the drone altitude) stays above the surface.
                 The single most useful extra input: about 20 % lower RMSE (7.09 -> 5.68 dB with MSE).
    los_cont     continuous line of sight: 0.5 + 0.5 tanh(clearance / los_cont_scale), clearance = smallest height of
                 the segment above the surface (m). los == (los_cont > 0.5).
    height_edge  Sobel gradient magnitude of the height map / height_edge_scale, clipped to [0, 1] (building outlines).
    diffraction  free-space path gain minus the ITU-R P.526 single knife-edge loss of the dominant obstacle, [0, 1].
                 Equal to fspl in line of sight, decays smoothly into the shadow of buildings.
    reflection   strongest single-bounce specular reflection on a building wall (unfolded free-space path minus
                 reflection_loss_db, with a check of both legs against the buildings), [0, 1].

    python channels.py      # self-test on a small synthetic scene (CPU, a few seconds)
"""
import math

import torch
import torch.nn.functional as F

C = 299_792_458.0


def db_to_unit(db, cfg):
    return (db - cfg["floor_db"]) / (cfg["max_db"] - cfg["floor_db"])


def unit_to_db(u, cfg):
    return u * (cfg["max_db"] - cfg["floor_db"]) + cfg["floor_db"]


def free_space_gain_db(d, cfg):
    return 20.0 * torch.log10((C / cfg["freq_hz"]) / (4.0 * math.pi * d))


SOBEL_X = torch.tensor([[-1.0, 0.0, 1.0],
                        [-2.0, 0.0, 2.0],
                        [-1.0, 0.0, 1.0]]) / 8.0


def sobel(img):
    """Derivatives of a (B, H, W) map along x and y (Sobel filter, borders replicated)."""
    k = torch.stack([SOBEL_X, SOBEL_X.T])[:, None].to(img)                    # (2, 1, 3, 3)
    g = F.conv2d(F.pad(img[:, None], (1, 1, 1, 1), mode="replicate"), k)      # (B, 2, H, W)
    return g[:, 0], g[:, 1]


def cell_coords(H, W, device):
    """x of every column and y of every row: cell centres of the 1 m grid, centred on (0, 0)."""
    xs = torch.arange(W, device=device, dtype=torch.float32) - (W - 1) / 2     # x of column j = j - 63.5
    ys = torch.arange(H, device=device, dtype=torch.float32) - (H - 1) / 2     # y of row i    = i - 63.5
    return xs, ys


def plane_geometry(heights, station, altitude):
    """dx, dy (B,H,W) from the station to every cell centre, and the 3D distance to the drone plane."""
    B, H, W = heights.shape
    xs, ys = cell_coords(H, W, heights.device)
    dx = xs.view(1, 1, W) - station[:, 0].view(B, 1, 1)
    dy = ys.view(1, H, 1) - station[:, 1].view(B, 1, 1)
    dz = (altitude - station[:, 2]).view(B, 1, 1)
    d3 = torch.sqrt(dx ** 2 + dy ** 2 + dz ** 2).clamp_min(1.0)
    return dx.expand(B, H, W), dy.expand(B, H, W), d3


def ray_clearance_profile(heights, station, altitude, cfg):
    """(B, K, H, W): height (m) of the segment station -> cell centre at the drone altitude above the surface, at
    K = los_samples points along it (surface read bilinearly), and the positions t (1, K, 1, 1) of those points."""
    B, H, W = heights.shape
    dev = heights.device
    t = torch.linspace(0, 1, cfg["los_samples"] + 2, device=dev)[1:-1].view(1, -1, 1, 1)     # (1, K, 1, 1)
    xs, ys = cell_coords(H, W, dev)
    xs, ys = xs.view(1, 1, 1, W), ys.view(1, 1, H, 1)
    sx, sy, sz = (station[:, k].view(B, 1, 1, 1) for k in range(3))
    px = sx + t * (xs - sx)                                                 # (B, K, 1, W)
    py = sy + t * (ys - sy)                                                 # (B, K, H, 1)
    pz = sz + t * (altitude.view(B, 1, 1, 1) - sz)                         # (B, K, 1, 1)
    grid = torch.stack(torch.broadcast_tensors(px / (W / 2), py / (H / 2)), dim=-1)    # (B, K, H, W, 2) in [-1, 1]
    K = t.shape[1]
    surface = F.grid_sample(heights[:, None], grid.view(B, K * H, W, 2), mode="bilinear", padding_mode="border",
                            align_corners=False).view(B, K, H, W)
    return pz - surface, t


def line_of_sight(heights, station, altitude, cfg):
    """(B, H, W): 1 where the segment from the station to the cell centre at the drone altitude stays above the
    surface at all los_samples points."""
    return (ray_clearance_profile(heights, station, altitude, cfg)[0].amin(dim=1) > 0).float()


def height_edge(heights, cfg):
    """(B, H, W) edge strength of the height map in [0, 1] (Sobel gradient magnitude / height_edge_scale)."""
    gx, gy = sobel(heights)
    return (torch.sqrt(gx ** 2 + gy ** 2) / cfg["height_edge_scale"]).clamp(0.0, 1.0)


def diffraction_channel(heights, station, altitude, cfg, profile=None):
    """(B, H, W) single knife-edge (ITU-R P.526) diffraction path gain on the [0, 1] scale."""
    clearance, t = profile if profile is not None else ray_clearance_profile(heights, station, altitude, cfg)
    _, _, d3 = plane_geometry(heights, station, altitude)        # (B, H, W), >= 1 m
    wavelength = C / cfg["freq_hz"]
    t_factor = (t * (1.0 - t)).clamp_min(1e-4)                   # (1, K, 1, 1)
    r1 = torch.sqrt(wavelength * d3.unsqueeze(1) * t_factor)     # first Fresnel zone radius (B, K, H, W)
    nu_max = ((-clearance) * math.sqrt(2.0) / r1).amax(dim=1)    # dominant knife edge along the path (B, H, W)
    v = nu_max - 0.1                                             # J(nu) in dB, 0 dB for nu <= -0.78
    j_db = torch.where(nu_max > -0.78, 6.9 + 20.0 * torch.log10((torch.sqrt(v ** 2 + 1.0) + v).clamp_min(1e-6)),
                       torch.zeros_like(nu_max)).clamp_min(0.0)
    gain_db = (free_space_gain_db(d3, cfg) - j_db).clamp_min(cfg["floor_db"])
    return db_to_unit(gain_db, cfg)


def _segments_clear(heights, p0_xy, p0_z, p1_xy, p1_z, n_samples=32):
    """(B, N, M): True where the segments from p0 (B, N, 2) / (B, N) to p1 (B, M, 2) / (B, M) stay above heights."""
    B, H, W = heights.shape
    t = torch.linspace(0, 1, n_samples + 2, device=heights.device)[1:-1].view(1, 1, 1, n_samples)
    px = p0_xy[:, :, None, 0:1] + t * (p1_xy[:, None, :, 0:1] - p0_xy[:, :, None, 0:1])
    py = p0_xy[:, :, None, 1:2] + t * (p1_xy[:, None, :, 1:2] - p0_xy[:, :, None, 1:2])
    pz = p0_z[:, :, None, None] + t * (p1_z[:, None, :, None] - p0_z[:, :, None, None])
    N, M = p0_xy.shape[1], p1_xy.shape[1]
    grid = torch.stack([px / (W / 2), py / (H / 2)], dim=-1).view(B, N * M, n_samples, 2)
    surf = F.grid_sample(heights[:, None], grid, mode="bilinear", padding_mode="border",
                         align_corners=False).view(B, N, M, n_samples)
    return (pz > surf).all(dim=-1)


def reflection_channel(heights, station, altitude, cfg):
    """(B, H, W) single-bounce specular wall reflection path gain on the [0, 1] scale."""
    B, H, W = heights.shape
    dev = heights.device
    floor_db, max_db = cfg["floor_db"], cfg["max_db"]
    beam_sigma = cfg["reflection_beam_sigma"]

    # 1. Building walls (steep height steps) and their outward horizontal unit normals
    gx, gy = sobel(heights)
    grad_mag = torch.sqrt(gx ** 2 + gy ** 2)
    nx, ny = -gx / grad_mag.clamp_min(1e-6), -gy / grad_mag.clamp_min(1e-6)
    h_top = F.max_pool2d(heights[:, None], 3, 1, 1)[:, 0]
    h_base = -F.max_pool2d(-heights[:, None], 3, 1, 1)[:, 0]
    is_wall = (grad_mag >= cfg["wall_grad_min"]) & ((h_top - h_base) >= 2.0)

    xs, ys = cell_coords(H, W, dev)
    grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")

    # Keep the walls that face the station, strongest first
    sx, sy, sz = station[:, 0].view(B, 1, 1), station[:, 1].view(B, 1, 1), station[:, 2]
    vx_in, vy_in = grid_x.unsqueeze(0) - sx, grid_y.unsqueeze(0) - sy
    r1_all = torch.sqrt(vx_in ** 2 + vy_in ** 2).clamp_min(1.0)
    ux_in, uy_in = vx_in / r1_all, vy_in / r1_all
    facing = -(ux_in * nx + uy_in * ny)
    wall_score = torch.where(is_wall & (facing > 0.05), grad_mag * facing, torch.zeros_like(grad_mag))
    M = min(cfg["reflection_max_walls"], H * W)
    top_scores, top_idx = torch.topk(wall_score.view(B, -1), k=M, dim=1)
    valid_wall = top_scores > 0
    pick = lambda m: m.reshape(B, -1).gather(1, top_idx)
    wx, wy = grid_x.reshape(-1)[top_idx], grid_y.reshape(-1)[top_idx]
    wnx, wny, w_base, w_top, w_r1, w_ux, w_uy = map(pick, (nx, ny, h_base, h_top, r1_all, ux_in, uy_in))

    # 2. Direct line of sight from the station to the middle of each wall
    tx_to_wall_ok = _segments_clear(heights, station[:, :2].unsqueeze(1), sz.unsqueeze(1),
                                    torch.stack([wx, wy], dim=-1), 0.5 * (w_base + w_top),
                                    n_samples=min(48, cfg["los_samples"])).squeeze(1)
    active_wall = valid_wall & tx_to_wall_ok

    # Reflected horizontal direction: u_ref = u_in - 2 (u_in . n) n
    dot_in = w_ux * wnx + w_uy * wny
    rx_dir, ry_dir = w_ux - 2.0 * dot_in * wnx, w_uy - 2.0 * dot_in * wny

    # 3. Best specular bounce for every cell, walls processed in chunks
    best_gain_db = torch.full((B, H, W), floor_db, device=dev, dtype=torch.float32)
    best_wx, best_wy, best_wz = (torch.zeros((B, H, W), device=dev, dtype=torch.float32) for _ in range(3))
    dz_total = (altitude - sz).view(B, 1, 1, 1)
    sz_4d = sz.view(B, 1, 1, 1)
    gx_4d, gy_4d = grid_x.view(1, 1, H, W), grid_y.view(1, 1, H, W)
    chunk = 64
    for m0 in range(0, M, chunk):
        m1 = min(m0 + chunk, M)
        cut = lambda a: a[:, m0:m1].view(B, m1 - m0, 1, 1)
        act = cut(active_wall)
        if not act.any():
            continue
        c_wx, c_wy, c_wnx, c_wny, c_rx, c_ry, c_r1, c_base, c_top = map(
            cut, (wx, wy, wnx, wny, rx_dir, ry_dir, w_r1, w_base, w_top))
        dx_out, dy_out = gx_4d - c_wx, gy_4d - c_wy
        r2 = torch.sqrt(dx_out ** 2 + dy_out ** 2).clamp_min(1.0)
        ux_out, uy_out = dx_out / r2, dy_out / r2
        front = (ux_out * c_wnx + uy_out * c_wny) > 0.05
        ang_err_sq = 2.0 * (1.0 - (ux_out * c_rx + uy_out * c_ry).clamp(-1.0, 1.0))
        beam_loss_db = 4.3429448 * (ang_err_sq / (beam_sigma ** 2))
        z_bounce = sz_4d + (c_r1 / (c_r1 + r2)) * dz_total
        vert_loss_db = 10.0 * (F.relu(c_base - z_bounce) + F.relu(z_bounce - c_top))
        d_unfolded = torch.sqrt((c_r1 + r2) ** 2 + dz_total ** 2).clamp_min(1.0)
        cand_db = free_space_gain_db(d_unfolded, cfg) - cfg["reflection_loss_db"] - beam_loss_db - vert_loss_db
        cand_db = torch.where(act & front & (ang_err_sq < 9.0 * (beam_sigma ** 2)), cand_db,
                              torch.full_like(cand_db, floor_db))
        chunk_max, chunk_idx = cand_db.max(dim=1)
        better = chunk_max > best_gain_db
        if better.any():
            idx = chunk_idx.unsqueeze(1)
            best_gain_db = torch.where(better, chunk_max, best_gain_db)
            best_wx = torch.where(better, c_wx.expand_as(cand_db).gather(1, idx).squeeze(1), best_wx)
            best_wy = torch.where(better, c_wy.expand_as(cand_db).gather(1, idx).squeeze(1), best_wy)
            best_wz = torch.where(better, z_bounce.gather(1, idx).squeeze(1), best_wz)

    # 4. Line of sight from the bounce point to the cell
    has_refl = best_gain_db > floor_db + 1e-3
    if has_refl.any():
        k_wall = min(32, cfg["los_samples"])
        t_w = torch.linspace(0, 1, k_wall + 2, device=dev)[1:-1].view(1, -1, 1, 1)
        px_w = best_wx.unsqueeze(1) + t_w * (grid_x.view(1, 1, H, W) - best_wx.unsqueeze(1))
        py_w = best_wy.unsqueeze(1) + t_w * (grid_y.view(1, 1, H, W) - best_wy.unsqueeze(1))
        pz_w = best_wz.unsqueeze(1) + t_w * (altitude.view(B, 1, 1, 1) - best_wz.unsqueeze(1))
        grid_w = torch.stack([px_w / (W / 2), py_w / (H / 2)], dim=-1).view(B, k_wall * H, W, 2)
        surf_w = F.grid_sample(heights[:, None], grid_w, mode="bilinear", padding_mode="border",
                               align_corners=False).view(B, k_wall, H, W)
        wall_to_rx_ok = (pz_w > surf_w).all(dim=1)
        best_gain_db = torch.where(has_refl & wall_to_rx_ok, best_gain_db, torch.full_like(best_gain_db, floor_db))
    return db_to_unit(best_gain_db.clamp(floor_db, max_db), cfg).clamp(0.0, 1.0)


def make_inputs(heights, station, altitude, cfg):
    """Model input (B, C, H, W) with the channels cfg["in_channels"], and the validity mask (B, H, W).
    heights (B, H, W) in m, station (B, 3) in m (x, y, z), altitude (B,) in m."""
    B, H, W = heights.shape
    names = list(cfg["in_channels"])
    dx, dy, d3 = plane_geometry(heights, station, altitude)
    alt = altitude.view(B, 1, 1)
    valid = heights < alt - 0.5
    hs = cfg["height_scale"]
    cols = {}
    if any(n in names for n in ("los", "los_cont", "diffraction")):     # the ray sampling is done once and shared
        profile = ray_clearance_profile(heights, station, altitude, cfg)
        clearance = profile[0].amin(dim=1)
        cols["los"] = lambda: (clearance > 0).float()
        cols["los_cont"] = lambda: 0.5 + 0.5 * torch.tanh(clearance / cfg["los_cont_scale"])
        cols["diffraction"] = lambda: diffraction_channel(heights, station, altitude, cfg, profile)
    cols.update(
        height=lambda: heights / hs,
        rel_height=lambda: (alt - heights) / hs,
        valid=lambda: valid.float(),
        tx=lambda: torch.exp(-(dx ** 2 + dy ** 2) / (2 * cfg["tx_sigma"] ** 2)),
        fspl=lambda: db_to_unit(free_space_gain_db(d3, cfg), cfg),
        tx_z=lambda: (station[:, 2] / hs).view(B, 1, 1).expand(B, H, W),
        altitude=lambda: (alt / hs).expand(B, H, W),
        height_edge=lambda: height_edge(heights, cfg),
        reflection=lambda: reflection_channel(heights, station, altitude, cfg),
    )
    unknown = [n for n in names if n not in cols]
    if unknown:
        raise ValueError(f"unknown input channel(s) {unknown}; known: {sorted(cols)}")
    return torch.stack([cols[n]() for n in names], dim=1), valid


def selftest():
    from configs import BASE_CFG, BASE_CHANNELS
    B, H, W = 2, 128, 128
    heights = torch.zeros(B, H, W)
    heights[:, 40:60, 60:90] = 30.0
    heights[:, 90:100, 20:40] = 12.0
    station = torch.tensor([[-30.0, 0.0, 10.0], [-40.0, -30.0, 5.0]])
    altitude = torch.tensor([30.0, 60.0])
    base = list(BASE_CHANNELS)
    cfg = {**BASE_CFG, "in_channels": base + ["los", "los_cont", "height_edge", "reflection", "diffraction"]}
    x, valid = make_inputs(heights, station, altitude, cfg)
    n = len(base)
    assert x.shape == (B, n + 5, H, W), x.shape
    los, cont, edge, refl, diff = (x[:, n + k] for k in range(5))
    assert torch.equal(los > 0.5, cont > 0.5), "los_cont and los disagree on the sign"
    for name, ch in [("los_cont", cont), ("height_edge", edge), ("reflection", refl)]:
        assert not torch.isnan(ch).any() and 0.0 <= ch.min() and ch.max() <= 1.0, f"{name} out of [0, 1]"
    assert not torch.isnan(diff).any() and diff.min() >= 0.0
    assert (edge[:, 50, 70] == 0).all() and (edge[:, 50, 59] == 1.0).all(), "edge only at the building outline"
    fspl = x[:, base.index("fspl")]
    assert (diff <= fspl + 1e-5).all(), "diffraction cannot exceed free-space path gain"
    assert torch.allclose(diff[1, :70, :45], fspl[1, :70, :45], atol=1e-4), "diffraction should match fspl in open sky"
    assert (diff[los < 0.5] < fspl[los < 0.5]).all(), "diffraction should be attenuated in NLoS shadow"
    assert (refl > 0).any(), "reflection channel should find specular bounces off building walls"
    print(f"self-test passed. channels: {cfg['in_channels']}")
    print(f"  line of sight on {100 * los.mean():.1f}% of the cells, reflection > 0 on "
          f"{100 * (refl > 0).float().mean():.1f}%, diffraction mean {diff.mean():.3f}")


if __name__ == "__main__":
    selftest()
