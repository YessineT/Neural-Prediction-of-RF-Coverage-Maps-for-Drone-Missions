"""
Reflection and diffraction maps, computed from the geometry only (height map, station position, drone altitude).

Reimplementation of the method described in M. Ben Mefteh, "AIRWISE - U-Net: reflection and diffraction map inputs"
(Nov 30, 2026), section 3. Grid of the AIRWISE dataset: 128 x 128 cells of 1 m, cell [i, j] centred at
x = j - 63.5 m, y = i - 63.5 m.

Reflection map (image method, one bounce on a vertical wall):
  1. the building walls are extracted as straight segments (contours of the building mask, simplified);
  2. for each wall facing the station, the station is mirrored across the wall line;
  3. for each cell in front of the wall, the line mirror -> cell must cross the wall segment below the roof;
  4. both legs (station -> wall, wall -> cell) must be free of buildings (ray marching);
  5. value = number of walls that pass, 0, 1, 2, 3+  ->  0, 1/3, 2/3, 1.

Diffraction map (bending around a vertical building edge):
  1. the convex building corners and their heights are extracted;
  2. for each corner, the lowest height at which the line station -> corner is free of buildings;
  3. for each cell, the path touches the corner at the height given by the unfolded path station -> corner -> cell;
     it is kept if this height lies between that minimum and the roof;
  4. the leg corner -> cell must be free of buildings (ray marching);
  5. value = 1 - bend angle / 90 deg of the straightest valid corner (0 if none, or bend >= 90 deg).
"""

import contourpy
import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage

N_CELLS = 128
HALF = N_CELLS / 2
CENTRES = np.arange(N_CELLS) - (N_CELLS - 1) / 2          # x of column j and y of row i

PARAMS = dict(
    building_min_height_m=2.0,     # a cell is a building where the surface is this much above the local terrain
    terrain_window_cells=61,       # grey opening that removes the buildings to estimate the terrain (hilly towns)
    simplify_tolerance_m=0.8,      # Douglas-Peucker tolerance when turning the stepped contours into straight walls
    min_wall_length_m=1.5,         # shorter wall pieces are ignored
    ray_samples=64,                # points checked along each leg (ray marching)
    leg_end_margin_m=0.4,          # distance from a wall / corner not checked (the leg touches the building there)
    corner_offset_m=0.5,           # corners are moved this far outward, into free space
    corner_height_step_m=0.5,      # height step when searching the lowest free height at a corner
    max_reflections=3,             # 3 or more walls -> value 1
)


# ----------------------------------------------------------------------------------------------------- scene geometry
def _simplify_closed(points, tol):
    """Douglas-Peucker simplification of a closed polyline (first point == last point)."""
    pts = points[:-1] if np.allclose(points[0], points[-1]) else points
    if len(pts) < 4:
        return pts

    def dp(p):
        if len(p) < 3:
            return p
        a, b = p[0], p[-1]
        ab = b - a
        n = np.hypot(*ab)
        d = (np.abs(ab[0] * (p[:, 1] - a[1]) - ab[1] * (p[:, 0] - a[0])) / n if n > 1e-9
             else np.hypot(*(p - a).T))
        k = int(np.argmax(d))
        if d[k] <= tol:
            return np.array([a, b])
        return np.vstack([dp(p[:k + 1])[:-1], dp(p[k:])])

    far = int(np.argmax(np.hypot(*(pts - pts[0]).T)))          # split the loop at the farthest point
    first = dp(np.vstack([pts[:far + 1]]))
    second = dp(np.vstack([pts[far:], pts[:1]]))
    return np.vstack([first[:-1], second[:-1]])


def _sample(grid, x, y, outside):
    """Value of a 128 x 128 grid at the cell containing (x, y); `outside` beyond the map."""
    j = np.floor(np.asarray(x) + HALF).astype(int)
    i = np.floor(np.asarray(y) + HALF).astype(int)
    ok = (i >= 0) & (i < N_CELLS) & (j >= 0) & (j < N_CELLS)
    out = np.full(np.shape(x), outside, dtype=grid.dtype)
    out[ok] = grid[i[ok], j[ok]]
    return out


def scene_geometry(heights, params=PARAMS):
    """Walls and convex corners of one scene from its height map (128 x 128, m).

    Returns dict(walls=(W, 7) [ax, ay, bx, by, nx, ny, roof], wall_bottom=(W,),
                 corners=(C, 2) [x, y] (already moved outward), corner_roof=(C,), corner_bottom=(C,))."""
    h = np.asarray(heights, dtype=np.float64)
    w = params["terrain_window_cells"]
    terrain = ndimage.grey_opening(h, size=(w, w))
    mask = h > terrain + params["building_min_height_m"]
    labels, n_buildings = ndimage.label(mask)
    walls, bottoms, corners, c_roof, c_bottom = [], [], [], [], []
    for b in range(1, n_buildings + 1):
        comp = labels == b
        lines = contourpy.contour_generator(x=CENTRES, y=CENTRES, z=comp.astype(np.float64),
                                            name="serial").lines(0.5)
        for line in lines:
            poly = _simplify_closed(np.asarray(line), params["simplify_tolerance_m"])
            if len(poly) < 3:
                continue
            seg_a, seg_b = poly, np.roll(poly, -1, axis=0)
            vec = seg_b - seg_a
            length = np.hypot(vec[:, 0], vec[:, 1])
            normal = np.stack([vec[:, 1], -vec[:, 0]], 1) / np.maximum(length, 1e-9)[:, None]
            mid = (seg_a + seg_b) / 2
            probe = mid + 1.0 * normal
            flip = _sample(comp, probe[:, 0], probe[:, 1], False)           # probe inside the building: flip
            normal[flip] *= -1
            # roof: median height just inside the wall, at 3 points along it; bottom: terrain just outside
            inside = np.concatenate([seg_a + f * vec - 1.0 * normal for f in (0.25, 0.5, 0.75)])
            roof = np.median(_sample(h, inside[:, 0], inside[:, 1], 0.0).reshape(3, -1), axis=0)
            outside = mid + 1.0 * normal
            bottom = _sample(terrain, outside[:, 0], outside[:, 1], 0.0)
            keep = length >= params["min_wall_length_m"]
            for k in np.where(keep)[0]:
                walls.append([*seg_a[k], *seg_b[k], *normal[k], roof[k]])
                bottoms.append(bottom[k])
            # convex corners: vertex k joins wall k-1 (ending at it) and wall k (starting at it)
            for k in range(len(poly)):
                bis = normal[k - 1] + normal[k]
                nb = np.hypot(*bis)
                if nb < 0.2:                                                    # (almost) straight: no corner
                    continue
                bis /= nb
                out_pt = poly[k] + 1.0 * bis
                in_pt = poly[k] - 1.0 * bis
                if _sample(comp, out_pt[:1], out_pt[1:], False)[0] or not _sample(comp, in_pt[:1], in_pt[1:], True)[0]:
                    continue                                                    # concave corner
                p = poly[k] + params["corner_offset_m"] * bis
                corners.append(p)
                c_roof.append(max(roof[k - 1], roof[k]))
                c_bottom.append(_sample(terrain, p[:1], p[1:], 0.0)[0])
    return dict(walls=np.array(walls, np.float32).reshape(-1, 7), wall_bottom=np.array(bottoms, np.float32),
                corners=np.array(corners, np.float32).reshape(-1, 2), corner_roof=np.array(c_roof, np.float32),
                corner_bottom=np.array(c_bottom, np.float32))


# ------------------------------------------------------------------------------------------------------ ray marching
def segments_free(p0, p1, surface, n_samples, skip0, skip1, chunk=200_000):
    """True where the 3D segments p0 -> p1 (M, 3) stay above the surface (1, 1, 128, 128) at every sample.
    skip0 / skip1: lengths (m) at the start / end that are not checked."""
    out = torch.empty(len(p0), dtype=torch.bool, device=p0.device)
    for s in range(0, len(p0), chunk):
        a, b = p0[s:s + chunk], p1[s:s + chunk]
        length = torch.linalg.norm((b - a)[:, :2], dim=1).clamp_min(1e-3)
        t0 = (skip0 / length).clamp(max=0.5)
        t1 = (1 - skip1 / length).clamp(min=0.5)
        u = torch.linspace(0, 1, n_samples, device=p0.device)
        t = t0[:, None] + (t1 - t0)[:, None] * u[None]                          # (m, K)
        pts = a[:, None] + t[..., None] * (b - a)[:, None]                      # (m, K, 3)
        grid = (pts[..., :2] / HALF).view(1, -1, 1, 2)
        surf = F.grid_sample(surface, grid, mode="bilinear", padding_mode="border",
                             align_corners=False).view(len(a), n_samples)
        out[s:s + chunk] = (pts[..., 2] > surf).all(dim=1)
    return out


# ------------------------------------------------------------------------------------------------------ the two maps
@torch.no_grad()
def reflection_diffraction(heights, geometry, station, altitude, params=PARAMS, device="cuda"):
    """Reflection count (0..max_reflections, uint8) and diffraction value ([0, 1], float32) maps (128 x 128)
    of one map: station (x, y, z) in m, drone altitude in m."""
    dev = torch.device(device)
    surface = torch.as_tensor(heights, dtype=torch.float32, device=dev)
    surf4 = surface[None, None]
    xs = torch.as_tensor(CENTRES, dtype=torch.float32, device=dev)
    cell = torch.stack(torch.meshgrid(xs, xs, indexing="xy"), -1).view(-1, 2)    # (P, 2) [x, y], row-major (i, j)
    valid = (surface < altitude - 0.5).view(-1)
    sx, sy, sz = (float(v) for v in station)
    s_xy = torch.tensor([sx, sy], device=dev)
    a = float(altitude)
    K, margin = params["ray_samples"], params["leg_end_margin_m"]
    n_cells = cell.shape[0]

    # ---------------------------------------------------------------- reflection
    reflection = torch.zeros(n_cells, dtype=torch.int32, device=dev)
    walls = torch.as_tensor(geometry["walls"], device=dev)
    if len(walls):
        A, B, n, roof = walls[:, 0:2], walls[:, 2:4], walls[:, 4:6], walls[:, 6]
        bottom = torch.as_tensor(geometry["wall_bottom"], device=dev)
        d_s = ((s_xy - A) * n).sum(1)                                           # station in front of the wall
        mirror = s_xy - 2 * d_s[:, None] * n                                    # (W, 2)
        rel = cell[None] - mirror[:, None]                                      # (W, P, 2)
        den = (rel * n[:, None]).sum(-1)
        num = ((A - mirror) * n).sum(1)[:, None]
        s = num / den.where(den.abs() > 1e-6, torch.full_like(den, 1e-6))
        in_front = ((cell[None] - A[:, None]) * n[:, None]).sum(-1) > margin
        ok = (d_s[:, None] > margin) & in_front & (den > 0) & (s > 0) & (s < 1) & valid[None]
        p_xy = mirror[:, None] + s[..., None] * rel
        ab = B - A
        u = ((p_xy - A[:, None]) * ab[:, None]).sum(-1) / (ab * ab).sum(1)[:, None]
        z_p = sz + s * (a - sz)
        ok &= (u >= 0) & (u <= 1) & (z_p <= roof[:, None]) & (z_p >= bottom[:, None])
        wi, pi = torch.nonzero(ok, as_tuple=True)
        if len(wi):
            p3 = torch.cat([p_xy[wi, pi] + 0.2 * n[wi], z_p[wi, pi, None]], 1)
            st3 = torch.tensor([sx, sy, sz], device=dev).expand(len(wi), 3)
            c3 = torch.cat([cell[pi], torch.full((len(pi), 1), a, device=dev)], 1)
            good = segments_free(st3, p3, surf4, K, 0.3, margin) & segments_free(p3, c3, surf4, K, margin, 0.0)
            reflection.index_add_(0, pi[good], torch.ones_like(pi[good], dtype=torch.int32))

    # ---------------------------------------------------------------- diffraction
    diffraction = torch.zeros(n_cells, dtype=torch.float32, device=dev)
    corners = torch.as_tensor(geometry["corners"], device=dev)
    if len(corners):
        c_roof = torch.as_tensor(geometry["corner_roof"], device=dev)
        c_bot = torch.as_tensor(geometry["corner_bottom"], device=dev)
        step = params["corner_height_step_m"]
        n_levels = int(torch.ceil((c_roof - c_bot).max() / step).item()) + 1
        levels = c_bot[:, None] + step * torch.arange(n_levels, device=dev)[None]          # (C, L)
        in_range = levels <= c_roof[:, None]
        ci, li = torch.nonzero(in_range, as_tuple=True)
        tops = torch.cat([corners[ci], levels[ci, li, None]], 1)
        st3 = torch.tensor([sx, sy, sz], device=dev).expand(len(ci), 3)
        free = segments_free(st3, tops, surf4, K, 0.3, margin)
        z_min = torch.full((len(corners),), float("inf"), device=dev)
        z_min.scatter_reduce_(0, ci[free], levels[ci, li][free], reduce="amin")             # lowest free height
        d1 = torch.linalg.norm(corners - s_xy, dim=1)                                       # (C,)
        v1 = (corners - s_xy) / d1.clamp_min(1e-6)[:, None]
        v2 = cell[None] - corners[:, None]                                                  # (C, P, 2)
        d2 = torch.linalg.norm(v2, dim=-1)
        z_k = sz + (a - sz) * d1[:, None] / (d1[:, None] + d2).clamp_min(1e-6)
        cos = (v2 * v1[:, None]).sum(-1) / d2.clamp_min(1e-6)
        bend = torch.rad2deg(torch.arccos(cos.clamp(-1, 1)))
        value = (1 - bend / 90).clamp(min=0)
        ok = (z_k >= z_min[:, None]) & (z_k <= c_roof[:, None]) & (d2 > margin) & (value > 0) & valid[None]
        ki, pi = torch.nonzero(ok, as_tuple=True)
        if len(ki):
            k3 = torch.cat([corners[ki], z_k[ki, pi, None]], 1)
            c3 = torch.cat([cell[pi], torch.full((len(pi), 1), a, device=dev)], 1)
            good = segments_free(k3, c3, surf4, K, margin, 0.0)
            diffraction.scatter_reduce_(0, pi[good], value[ki[good], pi[good]], reduce="amax")

    refl = reflection.clamp(max=params["max_reflections"]).view(N_CELLS, N_CELLS).to(torch.uint8)
    diff = diffraction.view(N_CELLS, N_CELLS)
    return refl.cpu().numpy(), diff.cpu().numpy()
