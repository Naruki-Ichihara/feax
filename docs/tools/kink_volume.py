"""A kink-band run of examples/inspection/periodic_compression_nonlinear.py -> volume frames for the web.

Reads the mesh ``.npz`` (reference points, TET4 cells, material: 1 fibre, 0 resin) and the
run's ``_steps.h5`` (per step: the resin's equivalent shear strain ``gamma_eq`` per element
and the displacement per node) and the ``_nonlinear.csv`` (the load path), and writes one
gzipped binary for the landing page:

* the resin's ``gamma_eq`` of every step resampled on a regular grid over the reference cell
  (the nearest element centroid of each voxel), uint8: 0 = fibre, 1..255 = gamma_eq from 0 to
  ``--gmax``, the same scale for every step;
* the displacement of every step on a coarse grid (the nearest node), float16, mm;

* two sections for 2D panels, in ``STEM_slices.bin.gz``: the section along the fibres through
  the middle of the cell (the x-z plane) in the *deformed* shape, displacements magnified by
  ``--warp`` (each pixel takes the element whose deformed centroid is nearest, empty past
  ``1.5`` element sizes), and the cross-section (x-y) of the reference cell at the height
  where the last step's resin strain peaks; uint8: 0 = empty, 1 = fibre, 2..255 = gamma_eq
  from 0 to ``--gmax``;

and a JSON beside it: the grids, the box size, the scale, the sections' extents, and the
load path (strain, stress in MPa) of the steps written.

Layout of the binary (little endian), after gunzip: ``F`` frames of ``nx*ny*nz`` uint8 (x
fastest), then ``F`` frames of ``mx*my*mz*3`` float16.

    python docs/tools/kink_volume.py MESH.npz RUN_steps.h5 RUN_nonlinear.csv --out docs/static/data/kink
"""

import argparse
import csv
import gzip
import json
import os
import time

import h5py
import numpy as onp
from scipy.spatial import cKDTree


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mesh")
    ap.add_argument("steps")
    ap.add_argument("curve")
    ap.add_argument("--n", type=int, default=56, help="voxels across the cell (x and y)")
    ap.add_argument("--m", type=int, default=12, help="displacement grid points across the cell")
    ap.add_argument("--gmax", type=float, default=0.3, help="gamma_eq at the top of the colour scale")
    ap.add_argument("--warp", type=float, default=3.0, help="displacement magnification of the long section")
    ap.add_argument("--slice-len", type=int, default=640, help="pixels of the long section along the fibres")
    ap.add_argument("--cross", type=int, default=160, help="pixels across the cross-section")
    ap.add_argument("--out", required=True, help="output stem: writes STEM.bin.gz and STEM.json")
    args = ap.parse_args()

    t0 = time.time()
    d = onp.load(args.mesh)
    P, C, mat = d["points"].astype(onp.float64), d["cells"], d["material"]
    lo, hi = P.min(0), P.max(0)
    size = hi - lo
    cen = P[C].mean(1)

    n = args.n
    nz = int(round(n * size[2] / size[0]))
    dims = (n, n, nz)
    ax = [lo[i] + (onp.arange(dims[i]) + 0.5) * size[i] / dims[i] for i in range(3)]
    Z, Y, X = onp.meshgrid(ax[2], ax[1], ax[0], indexing="ij")          # x fastest
    vox = onp.stack([X.ravel(), Y.ravel(), Z.ravel()], 1)
    _, near = cKDTree(cen).query(vox, workers=-1)
    fibre = mat[near] == 1
    print(f"voxels {dims} ({vox.shape[0]:,}), fibre {fibre.mean():.2f} ({time.time()-t0:.1f}s)", flush=True)

    m = args.m
    mz = int(round(m * size[2] / size[0]))
    mdims = (m, m, mz)
    bx = [lo[i] + (onp.arange(mdims[i]) + 0.5) / mdims[i] * size[i] for i in range(3)]   # texel centres
    Z, Y, X = onp.meshgrid(bx[2], bx[1], bx[0], indexing="ij")
    _, nnode = cKDTree(P).query(onp.stack([X.ravel(), Y.ravel(), Z.ravel()], 1), workers=-1)

    rows = list(csv.DictReader(open(args.curve)))
    f = h5py.File(args.steps, "r")
    frames = sorted(k for k in f.keys() if k.startswith("frame_"))
    vols, disps = [], []
    for fr in frames:
        g = f[fr]["cell/gamma_eq"][:][near]
        q = (1 + onp.rint(254 * onp.clip(g / args.gmax, 0, 1))).astype(onp.uint8)
        q[fibre] = 0
        vols.append(q)
        disps.append(f[fr]["point/displacement"][:][nnode].astype(onp.float16))
    # ---- sections
    def code(g, fib):
        c = (2 + onp.rint(253 * onp.clip(g / args.gmax, 0, 1))).astype(onp.uint8)
        c[fib] = 1
        return c

    gl = f[frames[-1]]["cell/gamma_eq"][:]
    zc = cen[:, 2]
    zb = onp.linspace(lo[2], hi[2], 81)
    zi = onp.clip(onp.digitize(zc, zb) - 1, 0, 79)
    res = mat == 0
    band = onp.bincount(zi[res], gl[res], 80) / onp.maximum(onp.bincount(zi[res], None, 80), 1)
    z_kink = float(0.5 * (zb[band.argmax()] + zb[band.argmax() + 1]))

    nc = args.cross
    cx = [lo[i] + (onp.arange(nc) + 0.5) * size[i] / nc for i in range(2)]
    Y, X = onp.meshgrid(cx[1], cx[0], indexing="ij")
    _, cnear = cKDTree(cen).query(onp.stack([X.ravel(), Y.ravel(), onp.full(X.size, z_kink)], 1), workers=-1)
    cfib = mat[cnear] == 1

    esize = float((size.prod() / C.shape[0]) ** (1 / 3))
    w = args.warp
    dcen = []
    for fr in frames:
        u = f[fr]["point/displacement"][:].astype(onp.float64)
        dcen.append(cen + w * u[C].mean(1))
    allc = onp.concatenate([d[:, [0, 2]].min(0)[None] for d in dcen] + [d[:, [0, 2]].max(0)[None] for d in dcen])
    llo, lhi = allc.min(0), allc.max(0)
    nlz = args.slice_len
    hpx = (lhi[1] - llo[1]) / nlz
    nlx = int(onp.ceil((lhi[0] - llo[0]) / hpx))
    lz = llo[1] + (onp.arange(nlz) + 0.5) * hpx
    lx = llo[0] + (onp.arange(nlx) + 0.5) * hpx
    Xl, Zl = onp.meshgrid(lx, lz, indexing="ij")                       # rows: x, columns: z
    ymid = 0.5 * (lo[1] + hi[1])
    longs, crosses = [], []
    for fr, dc in zip(frames, dcen):
        g = f[fr]["cell/gamma_eq"][:]
        sel = onp.abs(dc[:, 1] - ymid) < 6 * esize                      # a slab around the plane
        idx = onp.nonzero(sel)[0]
        dist, k = cKDTree(dc[idx]).query(onp.stack([Xl.ravel(), onp.full(Xl.size, ymid), Zl.ravel()], 1), workers=-1)
        e = idx[k]
        c = code(g[e], mat[e] == 1)
        c[dist > 1.5 * esize] = 0
        longs.append(c)
        crosses.append(code(g[cnear], cfib))
    with gzip.open(args.out + "_slices.bin.gz", "wb", compresslevel=9) as fh:
        fh.write(b"".join(x.tobytes() for x in longs) + b"".join(x.tobytes() for x in crosses))
    print(f"sections: long {nlx}x{nlz} (warp {w}), cross {nc}x{nc} at z={z_kink:.3f} mm, "
          f"gz {os.path.getsize(args.out + '_slices.bin.gz')/1e6:.1f} MB ({time.time()-t0:.1f}s)", flush=True)

    umax = float(max(onp.abs(u.astype(onp.float32)).max() for u in disps))

    blob = b"".join(v.tobytes() for v in vols) + b"".join(u.tobytes() for u in disps)
    with gzip.open(args.out + ".bin.gz", "wb", compresslevel=9) as fh:
        fh.write(blob)
    meta = {
        "frames": len(frames), "dims": dims, "disp_dims": mdims,
        "size_mm": size.tolist(), "gamma_max": args.gmax, "u_max_mm": umax,
        "strain": [float(r["strain"]) for r in rows][:len(frames)],
        "stress_MPa": [float(r["stress_MPa"]) for r in rows][:len(frames)],
        "elements": int(C.shape[0]), "nodes": int(P.shape[0]),
        "long": {"rows": nlx, "cols": nlz, "warp": w, "x_mm": [float(llo[0] - lo[0]), float(lhi[0] - lo[0])],
                 "z_mm": [float(llo[1] - lo[2]), float(lhi[1] - lo[2])]},
        "cross": {"n": nc, "z_mm": z_kink - float(lo[2])},
    }
    json.dump(meta, open(args.out + ".json", "w"), indent=1)
    print(f"{len(frames)} frames, raw {len(blob)/1e6:.1f} MB, gz {os.path.getsize(args.out + '.bin.gz')/1e6:.1f} MB, "
          f"u_max {umax:.4f} mm ({time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
