"""
CSI dataset for source localization, made with Sionna RT's PathSolver on the city scenes of
dataset-generation/1st batch.

Level 1 setup (supervisor, 1 Dec): one fixed map, one fixed drone position, many ground transmitter positions.
The drone carries an antenna array; the ground sources sit on a regular grid of free ground. By reciprocity the
ground source -> drone channel equals the drone -> ground channel, so the drone is the Sionna transmitter and
all ground positions are receivers: one ray trace gives the CSI of every ground position.

Several drones can be given (--drones); each one is a separate array, like the 4 distributed arrays of
DICHASUS. The CSI is stored in the DICHASUS layout used by the channel charting tutorial:

    csi   (N, B, M, T) complex64    N ground positions, B drones (arrays), M antenna ports per array, T delay taps

The CSI is noise free; channel_charting.load_csi adds noise (--snr or --tx-dbm) when the data is used.

Output: one file per scene, <out>/<scene>.npz, with
    csi            (N, B, M, T)  channel taps (sinc pulse shaping at --bandwidth), absolute delays kept,
                                 so the tap index carries the time of flight (taps l_min .. l_max).
                                 M = rows x cols x 2 with the default dual polarised (VH) array
    positions      (N, 3)        ground source positions x, y, z in m (ground truth, only for evaluation)
    grid_positions (G, 3)        every grid position traced; valid (G,) marks the N kept ones (positions with
                                 no path to any drone have all-zero CSI and are dropped)
    split          (N,)          "train" / "test" / "gap": split by area (see spatial_split); test_blocks are the
                                 held-out block ids (row-major, --split-block m squares from the scene corner)
    drone_pos      (B, 3)        drone positions in m
    los            (N, B)        True when the source has a line of sight path to that drone
    path_gain_db   (N, B)        total received power over all paths and antennas, dB (mean over antennas)
    num_paths      (N, B)        number of valid paths
    heights        (128, 128)    surface height map of the scene (for Level 3 conditioning)
    scene_name, scene_hash, config (json string with every setting)

Usage (from this folder; the scenes come from generate_city_scenes.py):
    python make_csi_dataset.py --scenes "../dataset-generation/1st batch/scenes_city" --names blocks_0000
    python make_csi_dataset.py --scenes ... --names blocks_0000 --drones 0 0 45            # one drone (default)
    python make_csi_dataset.py --scenes ... --names blocks_0000 --drones -30 -30 45 30 30 45  # two arrays
    python make_csi_dataset.py --scenes ... --max-scenes 10 --split train                  # several scenes
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "dataset-generation" / "1st batch"))
from common import RT_DEFAULTS, scene_hash  # noqa: E402

FLOOR_DB = -150.0


def free_grid(scene_dir, spacing, wall_margin, edge_margin, height_agl, jitter, rng):
    """Ground positions on a regular grid, kept only on free ground: at least wall_margin from any building
    cell and edge_margin from the border. jitter (m) moves each point uniformly inside +/- jitter."""
    from scipy.ndimage import distance_transform_edt
    with np.load(scene_dir / "height_map.npz") as f:
        x, y, terrain, surface = f["x"], f["y"], f["terrain"], f["surface"]
    cell = float(x[1] - x[0])
    half = (x[-1] - x[0] + cell) / 2
    built = surface - terrain > 0.5
    dist = distance_transform_edt(~built) * cell          # m from cell centre to nearest built cell centre
    g = np.arange(-half + edge_margin, half - edge_margin + 1e-9, spacing)
    gx, gy = np.meshgrid(g, g)
    pts = np.column_stack([gx.ravel(), gy.ravel()])
    if jitter > 0:
        pts = pts + rng.uniform(-jitter, jitter, pts.shape)
    ix = np.clip(((pts[:, 0] + half) // cell).astype(int), 0, len(x) - 1)
    iy = np.clip(((pts[:, 1] + half) // cell).astype(int), 0, len(y) - 1)
    keep = dist[iy, ix] >= wall_margin + cell / 2
    pts, ix, iy = pts[keep], ix[keep], iy[keep]
    z = terrain[iy, ix] + height_agl
    return np.column_stack([pts, z]).astype(np.float32), surface


def spatial_split(xy, half, block=32.0, n_test=3, gap=4.0, seed=2026):
    """Train / test split by area, so no test spot has a near-identical training neighbour 2 m away.
    The scene is cut into square blocks of `block` m; n_test of them (fixed random choice) are the test area.
    Training spots closer than `gap` m to the test area are "gap" (used for neither). Returns (labels, test_blocks)."""
    nb = int(round(2 * half / block))
    bx = np.clip(((xy[:, 0] + half) // block).astype(int), 0, nb - 1)
    by = np.clip(((xy[:, 1] + half) // block).astype(int), 0, nb - 1)
    bid = by * nb + bx
    present = np.unique(bid)
    test_blocks = np.sort(np.random.default_rng(seed).choice(present, size=min(n_test, len(present)), replace=False))
    test = np.isin(bid, test_blocks)
    labels = np.where(test, "test", "train").astype("<U5")
    if gap > 0 and test.any() and (~test).any():
        from scipy.spatial import cKDTree
        d, _ = cKDTree(xy[test]).query(xy[~test])
        idx = np.where(~test)[0]
        labels[idx[d < gap]] = "gap"
    return labels, test_blocks


def drone_array(rows, cols, polarization="VH"):
    """Planar array facing down (boresight -z), half wavelength spacing, isotropic elements.
    Dual polarised (VH, 2 ports per element) by default: once the array is pitched to face down, a single "V"
    polarisation lies horizontal (along x), so it is mismatched with the vertical ground antenna by an amount
    that depends on the azimuth of the source (a full null towards +-y). That fake direction dependence is
    not in the coverage-map dataset (V to V, no rotation), so the default avoids it."""
    from sionna.rt import PlanarArray
    return PlanarArray(num_rows=rows, num_cols=cols, vertical_spacing=0.5, horizontal_spacing=0.5,
                       pattern="iso", polarization=polarization)


def trace_scene(scene_dir, args):
    from sionna.rt import load_scene, PathSolver, PlanarArray, Transmitter, Receiver
    import drjit as dr

    name = scene_dir.name
    rng = np.random.default_rng(args.seed)
    pos, surface = free_grid(scene_dir, args.spacing, args.wall_margin, args.edge_margin, args.height_agl,
                             args.jitter, rng)
    drones = np.array(args.drones, np.float32).reshape(-1, 3)
    half = surface.shape[0] / 2
    for d in drones:   # the drone must hover above whatever is under it
        i, j = int(np.clip(d[1] + half, 0, surface.shape[0] - 1)), int(np.clip(d[0] + half, 0, surface.shape[1] - 1))
        if surface[i, j] > d[2] - 2.0:
            raise SystemExit(f"{name}: drone at {d.tolist()} is inside or just above a building "
                             f"(surface {surface[i, j]:.1f} m); pick another position or altitude")

    scene = load_scene(str(scene_dir / f"{name}.xml"))
    scene.frequency = args.frequency
    scene.tx_array = drone_array(args.rows, args.cols, args.polarization)
    scene.rx_array = PlanarArray(num_rows=1, num_cols=1, pattern="iso", polarization="V")
    for b, d in enumerate(drones):
        # pitch +90 deg turns the array boresight (+x) to -z: the array lies flat under the drone
        scene.add(Transmitter(name=f"drone{b}", position=[float(c) for c in d],
                              orientation=[0.0, float(np.pi / 2), 0.0]))

    solver = PathSolver()
    n_taps = args.l_max - args.l_min + 1
    M = int(scene.tx_array.num_ant)      # rows x cols x number of polarisations
    csi = np.zeros((len(pos), len(drones), M, n_taps), np.complex64)
    los = np.zeros((len(pos), len(drones)), bool)
    npaths = np.zeros((len(pos), len(drones)), np.int32)
    gain = np.zeros((len(pos), len(drones)), np.float32)
    t0 = time.perf_counter()
    for start in range(0, len(pos), args.batch):
        stop = min(start + args.batch, len(pos))
        for k in range(start, stop):
            scene.add(Receiver(name=f"g{k}", position=[float(c) for c in pos[k]]))
        paths = solver(scene, max_depth=args.max_depth, samples_per_src=args.samples,
                       max_num_paths_per_src=args.max_paths, synthetic_array=True, los=True,
                       specular_reflection=True, diffuse_reflection=args.diffuse, refraction=False,
                       diffraction=args.diffraction, seed=args.seed)
        # taps: [num_rx, rx_ant, num_tx, tx_ant, time, taps]; absolute delays (no normalisation) keep the ToF
        h = paths.taps(bandwidth=args.bandwidth, l_min=args.l_min, l_max=args.l_max, normalize_delays=False,
                       out_type="numpy")
        csi[start:stop] = h[:, 0, :, :, 0, :]
        a_re, a_im = paths.a            # [num_rx, rx_ant, num_tx, tx_ant, paths]
        a = np.array(a_re) + 1j * np.array(a_im)
        p = (np.abs(a[:, 0]) ** 2).sum(-1).mean(-1)      # [rx, tx]: power summed over paths, mean over antennas
        gain[start:stop] = 10 * np.log10(np.maximum(p, 10 ** (FLOOR_DB / 10)))
        valid = np.array(paths.valid)    # synthetic array: [num_rx, num_tx, paths]
        inter = np.array(paths.interactions)   # [max_depth, num_rx, num_tx, paths], 0 = no interaction
        npaths[start:stop] = valid.sum(-1)
        los[start:stop] = (valid & (inter[0] == 0)).any(-1)
        for k in range(start, stop):
            scene.remove(f"g{k}")
        del paths, a_re, a_im     # otherwise this batch's paths stay on the GPU while the next one is solved
        dr.sync_thread()
        dr.flush_malloc_cache()   # keep freed memory from piling up: spilling out of a 2 GB card is ~10x slower
        print(f"  {name}: {stop}/{len(pos)} positions, {time.perf_counter() - t0:.1f} s", flush=True)

    with np.load(scene_dir / "height_map.npz") as f:
        heights = f["surface"].astype(np.float32)
    cfg = {k: v for k, v in vars(args).items() if k not in ("scenes", "out", "names", "overwrite")}
    # positions no drone receives any path from have all-zero CSI: drop them, keep the full grid and the mask
    valid = npaths.max(1) > 0
    split, test_blocks = spatial_split(pos[valid, :2], half, args.split_block, args.split_test_blocks, args.split_gap,
                                       args.seed)
    return dict(csi=csi[valid], positions=pos[valid], drone_pos=drones, los=los[valid], path_gain_db=gain[valid],
                num_paths=npaths[valid], grid_positions=pos, valid=valid, split=split, test_blocks=test_blocks,
                heights=heights, scene_name=np.array(name), scene_hash=np.array(scene_hash(scene_dir)),
                config=np.array(json.dumps(cfg, sort_keys=True)), trace_time=np.array(time.perf_counter() - t0))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenes", default=str(ROOT.parent / "dataset-generation" / "1st batch" / "scenes_city"))
    ap.add_argument("--out", default=str(ROOT / "csi_dataset"))
    ap.add_argument("--names", nargs="*", help="scene names (default: every scene of --split)")
    ap.add_argument("--split", default="train", help="split used when --names is not given")
    ap.add_argument("--max-scenes", type=int, default=1)
    ap.add_argument("--drones", type=float, nargs="+", default=[0.0, 0.0, 45.0],
                    help="x y z of each drone (array), m; several drones = several arrays")
    ap.add_argument("--polarization", default="VH", choices=["V", "H", "VH", "cross"],
                    help="drone array polarisation; VH / cross = 2 ports per element (see drone_array)")
    ap.add_argument("--rows", type=int, default=4, help="antenna rows of each drone array")
    ap.add_argument("--cols", type=int, default=4, help="antenna columns of each drone array")
    ap.add_argument("--spacing", type=float, default=2.0, help="ground grid spacing, m")
    ap.add_argument("--jitter", type=float, default=0.0, help="random offset of each grid point, +/- m")
    ap.add_argument("--height-agl", type=float, default=1.5, help="source height above ground, m")
    ap.add_argument("--wall-margin", type=float, default=1.0, help="min distance of a source to a building, m")
    ap.add_argument("--edge-margin", type=float, default=2.0, help="min distance to the scene border, m")
    ap.add_argument("--frequency", type=float, default=RT_DEFAULTS["frequency"])
    ap.add_argument("--bandwidth", type=float, default=50e6, help="Hz; 50 MHz = 6 m per tap (DICHASUS: 50 MHz)")
    ap.add_argument("--l-min", type=int, default=-4, help="first tap (negative = sinc leakage before tau=0)")
    ap.add_argument("--l-max", type=int, default=59, help="last tap; taps -4..59 at 50 MHz cover up to 354 m of path")
    ap.add_argument("--max-depth", type=int, default=5)
    ap.add_argument("--samples", type=int, default=10_000_000, help="rays per drone (1e7: CSI stable against the seed)")
    ap.add_argument("--max-paths", type=int, default=4_000_000,
                    help="path buffer per PathSolver call; when it is too small Sionna silently drops paths "
                         "(1e6 with 1000 receivers lost the ground reflection at ~20%% of spots). Keep --batch small")
    ap.add_argument("--diffraction", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--diffuse", action=argparse.BooleanOptionalAction, default=False,
                    help="diffuse paths (many more paths, much slower; off by default)")
    ap.add_argument("--batch", type=int, default=250, help="receivers per PathSolver call (fewer = fewer candidate paths "
                                                           "per call, see --max-paths; 250 fits a 2 GB GPU)")
    ap.add_argument("--split-block", type=float, default=32.0, help="side of the square blocks of the area split, m")
    ap.add_argument("--split-test-blocks", type=int, default=3, help="blocks held out as the test area")
    ap.add_argument("--split-gap", type=float, default=4.0,
                    help="training spots closer than this to the test area are 'gap' (used for neither), m")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    scenes_dir, out_dir = Path(args.scenes), Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.names:
        names = args.names
    else:
        index = json.loads((scenes_dir / "index.json").read_text())
        names = [e["name"] for e in index if e["split"] == args.split][:args.max_scenes]
    for name in names:
        f = out_dir / f"{name}.npz"
        if f.exists() and not args.overwrite:
            print(f"{f} exists, skipped (--overwrite to redo)")
            continue
        res = trace_scene(scenes_dir / name, args)
        tmp = f.with_name(f"{name}.tmp.npz")
        np.savez_compressed(tmp, **res)
        tmp.replace(f)
        n, b = res["los"].shape
        print(f"{name}: {n} positions x {b} drones x {res['csi'].shape[2]} antennas x {res['csi'].shape[3]} taps, "
              f"LOS {res['los'].mean():.0%}, {float(res['trace_time']):.0f} s -> {f}")


if __name__ == "__main__":
    main()
