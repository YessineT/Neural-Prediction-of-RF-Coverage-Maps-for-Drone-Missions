"""
Multi-bounce reflection map: a geometric ray launcher on the height map (no power, no materials, no diffraction).

Rays are launched from the ground station in all directions (Fibonacci sphere) and followed through the 2.5D city
(vertical walls, flat roofs, terrain) with specular reflections, up to `max_bounces` reflections. Every time a ray
crosses the drone plane, the cell it crosses records the number of reflections of that ray. The result is the
minimum number of reflections needed to reach every cell of the drone plane:

    order[i, j] = 0 (line of sight), 1, 2, ..., max_bounces, or NOT_REACHED (255)

A single launch with max_bounces = 8 also gives the maps for any smaller limit (cells with order <= limit).
Same grid as the AIRWISE dataset: 128 x 128 cells of 1 m, cell [i, j] centred at x = j - 63.5 m, y = i - 63.5 m.
"""

import math

import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage

N_CELLS = 128
HALF = N_CELLS / 2
NOT_REACHED = 255

PARAMS = dict(
    n_rays=200_000,              # rays launched from the station (Fibonacci sphere)
    max_bounces=8,               # reflections followed per ray (Sionna RT max_depth of the dataset)
    step_m=0.75,                 # ray marching step
    max_length_m=350.0,          # a ray is dropped after this distance
    building_min_height_m=2.0,   # as in geometry_maps.py: a building is this much above the local terrain
    terrain_window_cells=61,
    normal_smoothing_cells=1.0,  # Gaussian smoothing of the building mask before taking the wall normals
    fill_holes=True,             # a cell reached by no ray takes the smallest order of its 8 neighbours
)


def fibonacci_directions(n, device):
    """n unit vectors spread evenly over the sphere."""
    k = torch.arange(n, device=device, dtype=torch.float64) + 0.5
    z = 1 - 2 * k / n
    r = torch.sqrt((1 - z * z).clamp_min(0))
    phi = math.pi * (1 + 5 ** 0.5) * k
    return torch.stack([r * torch.cos(phi), r * torch.sin(phi), z], 1).float()


def scene_surfaces(heights, params=PARAMS):
    """Height map, building mask, outward wall normals (from the smoothed building mask) and terrain normals."""
    h = np.asarray(heights, dtype=np.float64)
    w = params["terrain_window_cells"]
    terrain = ndimage.grey_opening(h, size=(w, w))
    building = h > terrain + params["building_min_height_m"]
    smooth = ndimage.gaussian_filter(building.astype(np.float64), params["normal_smoothing_cells"])
    gy, gx = np.gradient(smooth)                                   # rows = y, columns = x (1 m cells)
    norm = np.hypot(gx, gy)
    wall_n = np.where(norm[..., None] > 1e-6, -np.stack([gx, gy], -1) / np.maximum(norm, 1e-6)[..., None], 0.0)
    ty, tx = np.gradient(terrain)
    ground_n = np.stack([-tx, -ty, np.ones_like(tx)], -1)
    ground_n /= np.linalg.norm(ground_n, axis=-1, keepdims=True)
    return dict(surface=h.astype(np.float32), building=building, wall_normal=wall_n.astype(np.float32),
                ground_normal=ground_n.astype(np.float32))


@torch.no_grad()
def bounce_order(scene, station, altitude, params=PARAMS, device="cuda"):
    """Minimum number of reflections needed to reach every cell of the drone plane (uint8, 128 x 128)."""
    return bounce_orders_batch([scene], [station], [[altitude]], params, device)[0][0]


@torch.no_grad()
def bounce_orders(scene, station, altitudes, params=PARAMS, device="cuda"):
    """bounce_order of one station for several drone altitudes (one trace). Returns one map per altitude."""
    return bounce_orders_batch([scene], [station], [altitudes], params, device)[0]


@torch.no_grad()
def bounce_orders_batch(scenes, stations, altitudes, params=PARAMS, device="cuda"):
    """Several stations traced together (one GPU batch). scenes[g], stations[g] and altitudes[g] (a list of drone
    altitudes, the same number for every station) describe group g. The rays of a station are traced once and
    their crossings of every drone plane of the group are recorded. Returns maps[g][k], uint8 (128 x 128)."""
    dev = torch.device(device)
    n_groups, n_alt, n_cells = len(scenes), len(altitudes[0]), N_CELLS * N_CELLS
    surface = torch.stack([torch.as_tensor(sc["surface"]) for sc in scenes]).to(dev)               # (G, H, W)
    building = torch.stack([torch.as_tensor(sc["building"]) for sc in scenes]).to(dev)
    wall_n = torch.stack([torch.as_tensor(sc["wall_normal"]) for sc in scenes]).to(dev)            # (G, H, W, 2)
    ground_n = torch.stack([torch.as_tensor(sc["ground_normal"]) for sc in scenes]).to(dev)        # (G, H, W, 3)
    alts = torch.tensor([[float(a) for a in al] for al in altitudes], device=dev)                  # (G, A)
    step, max_b = params["step_m"], params["max_bounces"]
    up = torch.tensor([0.0, 0.0, 1.0], device=dev)
    ex, ey = torch.tensor([1.0, 0.0], device=dev), torch.tensor([0.0, 1.0], device=dev)
    top = (torch.maximum(surface.amax((1, 2)), alts.amax(1)) + 1.0)                               # (G,)

    d0 = fibonacci_directions(params["n_rays"], dev)
    d = d0.repeat(n_groups, 1)
    g = torch.arange(n_groups, device=dev).repeat_interleave(len(d0))                              # group of each ray
    p = torch.tensor([[float(v) for v in st] for st in stations], device=dev)[g]
    order = torch.zeros(len(d), dtype=torch.int64, device=dev)
    dump = n_groups * n_alt * n_cells
    best = torch.full((dump + 1,), NOT_REACHED, dtype=torch.int64, device=dev)
    a_idx = torch.arange(n_alt, device=dev)[None]

    def cell_of(xy):
        j = torch.floor(xy[..., 0] + HALF).long().clamp(0, N_CELLS - 1)
        i = torch.floor(xy[..., 1] + HALF).long().clamp(0, N_CELLS - 1)
        return i, j

    for it in range(int(params["max_length_m"] / step)):
        q = p + step * d
        # drone plane crossings (every altitude of the group at once, no GPU synchronisation)
        dz = (q[:, 2] - p[:, 2])[:, None]
        t = (alts[g] - p[:, 2:3]) / torch.where(dz == 0, torch.ones_like(dz), dz)                 # (R, A)
        xy = p[:, None, :2] + t[..., None] * (q - p)[:, None, :2]
        ok = (t >= 0) & (t <= 1) & (dz != 0) & (xy.abs() < HALF).all(-1) & (order <= max_b)[:, None]
        ci, cj = cell_of(xy)
        idx = (g[:, None] * n_alt + a_idx) * n_cells + ci * N_CELLS + cj
        best.scatter_reduce_(0, torch.where(ok, idx, dump).view(-1),
                             order[:, None].expand(-1, n_alt).reshape(-1), reduce="amin")
        # obstacles: wall (entering a taller cell sideways) or roof / ground (coming from above)
        qi, qj = cell_of(q[:, :2])
        pi, pj = cell_of(p[:, :2])
        h_q = surface[g, qi, qj]
        hit = (q[:, :2].abs() < HALF).all(1) & (q[:, 2] < h_q)
        from_above = hit & (p[:, 2] >= h_q)
        wall = hit & ~from_above
        # roof (flat) or ground (terrain normal): mirror the direction about the surface normal
        n3 = torch.where(building[g, qi, qj][:, None], up, ground_n[g, qi, qj])
        d_top = d - 2 * (d * n3).sum(1, keepdim=True) * n3
        # wall: mirror the horizontal direction about the outward wall normal (grid face if the normal is unusable)
        n2 = wall_n[g, qi, qj] + wall_n[g, pi, pj]
        nn = torch.linalg.norm(n2, dim=1, keepdim=True)
        n2 = n2 / nn.clamp_min(1e-6)
        axis = torch.where(((pj != qj) & (pi == qi))[:, None], ex, ey)
        n2 = torch.where((nn > 1e-3) & ((d[:, :2] * n2).sum(1, keepdim=True) < 0), n2, axis)
        d_wall = torch.cat([d[:, :2] - 2 * (d[:, :2] * n2).sum(1, keepdim=True) * n2, d[:, 2:]], 1)
        d = torch.where(from_above[:, None], d_top, torch.where(wall[:, None], d_wall, d))
        order = order + hit.long()
        p = torch.where(hit[:, None], p, q)                                                         # stay in front
        # drop the rays that can no longer reach a cell (synchronises only every 16 steps)
        if it % 16 == 15:
            alive = ((p[:, :2].abs() < HALF).all(1) & ~((p[:, 2] > top[g]) & (d[:, 2] >= 0)) & (order <= max_b))
            if not alive.any():
                break
            p, d, order, g = p[alive], d[alive], order[alive], g[alive]
    maps = best[:dump].view(n_groups * n_alt, N_CELLS, N_CELLS)
    if params["fill_holes"]:
        holes = maps == NOT_REACHED
        neigh = -F.max_pool2d(-maps[:, None].float(), 3, 1, 1)[:, 0].long()
        maps = torch.where(holes, neigh, maps)
    maps = maps.clamp(max=NOT_REACHED).to(torch.uint8).cpu().numpy().reshape(n_groups, n_alt, N_CELLS, N_CELLS)
    return [[maps[gi, k] for k in range(n_alt)] for gi in range(n_groups)]
