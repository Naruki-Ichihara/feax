"""Export the landing-page data of the one-way XLB -> FEAX flap example
(examples/coupling/xlb_feax_flap): tracer paths through the time-averaged 3D flow and the
flap's surface with its displacement.

    python docs/tools/flap_web_data.py <run dir>/result.npz docs/static/data/flap.bin.gz

Streamlines start on the inlet plane and are integrated (RK4, trilinear interpolation of the
time-averaged lattice velocity) at equal time intervals, so the page moves a particle one
sample per frame tick and its speed on screen is the flow's speed. Coordinates are lattice
cells (1 cell = dx = 1 mm), y up: the channel spans [0, nx] x [0, ny] x [0, nz].

Binary layout (little endian): magic b"FXF1", uint32 nx, ny, nz, n_lines, n_samples,
n_nodes, n_quads; float32 dt_sample (lattice steps between samples), u_ref (lattice speed
mapped to the top of the colour ramp), defl_mm (max |u| of the flap);
uint16 count[n_lines] (valid samples per line); uint16 path[n_lines, n_samples, 3]
(position / max(nx,ny,nz) * 65535); uint8 speed[n_lines, n_samples] (|u| / u_ref * 255);
float32 nodes[n_nodes, 3] (cells); float32 disp[n_nodes, 3] (normalised: max |u| = 1);
uint32 quads[n_quads, 4]; float16 sens[n_quads] (-E dC/dE of the owning voxel / max).
"""
import gzip
import struct
import sys

import numpy as np
from scipy.interpolate import RegularGridInterpolator

src, dst = sys.argv[1], sys.argv[2]
d = np.load(src)
vel = d["velocity"]                                     # (3, nx, ny, nz), lattice units
nx, ny, nz = (int(v) for v in d["grid"])
lo, hi = d["flap_lo"], d["flap_hi"]

axes = [np.arange(n) + 0.5 for n in (nx, ny, nz)]       # node i sits at the centre of cell i
interp = [RegularGridInterpolator(axes, vel[k], bounds_error=False, fill_value=0.0) for k in range(3)]


def u_at(p):
    return np.stack([f(p) for f in interp], -1)


rng = np.random.default_rng(3)
n_lines, n_samples, sub, dt = 700, 240, 4, 8.0          # 4 RK4 sub-steps of 8 lattice steps
seed = np.stack([np.full(n_lines, 1.5), rng.uniform(3, ny - 3, n_lines), rng.uniform(3, nz - 3, n_lines)], -1)
# stagger the start along x so the page never shows a single front leaving the inlet
seed[:, 0] += rng.uniform(0, 6, n_lines)
path = np.zeros((n_lines, n_samples, 3), np.float32)
speed = np.zeros((n_lines, n_samples), np.float32)
alive = np.ones(n_lines, bool)
count = np.full(n_lines, n_samples, np.int32)
p = seed.copy()
for s in range(n_samples):
    path[:, s] = p
    speed[:, s] = np.linalg.norm(u_at(p), axis=-1)
    for _ in range(sub):
        k1 = u_at(p); k2 = u_at(p + 0.5 * dt * k1); k3 = u_at(p + 0.5 * dt * k2); k4 = u_at(p + dt * k3)
        p = np.where(alive[:, None], p + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4), p)
    out = (p[:, 0] >= nx - 1.5) | (p[:, 1] < 0.5) | (p[:, 1] > ny - 0.5) | (p[:, 2] < 0.5) | (p[:, 2] > nz - 0.5)
    died = alive & out
    count[died] = s + 1
    alive &= ~out
keep = count >= 24
path, speed, count = path[keep], speed[keep], count[keep]
for i, c in enumerate(count):                            # hold the last point after a line ends
    path[i, c:] = path[i, c - 1]; speed[i, c:] = speed[i, c - 1]
u_ref = float(np.percentile(speed[speed > 0], 99))
print(f"{len(count)} lines, samples/line median {int(np.median(count))}, u_ref {u_ref:.4f}")

# flap surface: voxel faces not shared by two voxels
vox, cells = d["voxels"], d["cells"]
pts, disp = d["points"] / float(d["dx"]), d["displacement"]
# VTK hex: 0..3 bottom (z0) ccw, 4..7 top. Faces as local corner index quads.
faces = [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]
seen = {}
for c, cell in enumerate(cells):
    for f in faces:
        q = tuple(int(cell[i]) for i in f)
        key = tuple(sorted(q))
        if key in seen: seen[key] = None
        else: seen[key] = (q, c)
quads = [v for v in seen.values() if v is not None]
qidx = np.array([q for q, _ in quads], np.uint32)
sens = -d["E"] * d["dCdE"]
qsens = sens[[c for _, c in quads]]
qsens = (qsens / qsens.max()).astype(np.float16)
umax = float(np.linalg.norm(disp, axis=1).max())
print(f"{len(pts)} nodes, {len(qidx)} surface quads, max |u| {umax*1e3:.3f} mm")

L = max(nx, ny, nz)
with gzip.open(dst, "wb", compresslevel=9) as fh:
    fh.write(b"FXF1")
    fh.write(struct.pack("<7I3f", nx, ny, nz, len(count), n_samples, len(pts), len(qidx),
                         sub * dt, u_ref, umax * 1e3))
    fh.write(count.astype("<u2").tobytes())
    fh.write(np.clip(np.round(path / L * 65535), 0, 65535).astype("<u2").tobytes())
    fh.write(np.clip(np.round(speed / u_ref * 255), 0, 255).astype(np.uint8).tobytes())
    fh.write(pts.astype("<f4").tobytes())
    fh.write((disp / umax).astype("<f4").tobytes())
    fh.write(qidx.astype("<u4").tobytes())
    fh.write(qsens.astype("<f2").tobytes())
print("wrote", dst)
