"""A topology-optimisation snapshot of ge_bracket_topopt.py -> a point cloud of its design voxels.

Each voxel of the design grid (block-averaged by ``--block`` to keep the file small) whose
density is above ``--min`` becomes one point; its density is kept, so the viewer can colour
and size the points by it. Binary layout (little endian):

    uint32 N | float32 h (mm, of one point's voxel) | uint16 nx, ny, nz, 0
    uint16[N*3] voxel indices (x, y, z, z up) | uint8[N] density * 255

    python docs/tools/topopt_points.py RUN_DIR --it 15 --out docs/static/models/ge_bracket.pts
"""

import argparse
import json
import os
import struct
import time

import numpy as onp


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir")
    ap.add_argument("--level", type=int, default=0)
    ap.add_argument("--it", type=int, required=True)
    ap.add_argument("--block", type=int, default=3, help="voxels averaged into one point, per axis")
    ap.add_argument("--min", type=float, default=0.15, help="lowest density kept")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    t0 = time.time()
    meta = json.load(open(os.path.join(args.run_dir, "meta.json")))
    f = 2 ** args.level
    nx, ny, nz = (d // f for d in meta["fine_dims"])
    h = float(meta["h"]) * f
    part = onp.load(os.path.join(args.run_dir, f"L{args.level}_part.npy"))
    rho = onp.load(os.path.join(args.run_dir, f"L{args.level}_it{args.it:03d}.npy"))
    grid = onp.zeros(nx * ny * nz, onp.float32)
    grid[part.astype(onp.int64)] = rho.astype(onp.float32)
    grid = grid.reshape(nx, ny, nz)
    del part, rho

    b = args.block
    mx, my, mz = nx // b, ny // b, nz // b
    g = grid[:mx * b, :my * b, :mz * b].reshape(mx, b, my, b, mz, b).mean((1, 3, 5))
    del grid
    ijk = onp.argwhere(g >= args.min)
    d = g[ijk[:, 0], ijk[:, 1], ijk[:, 2]]
    ijk -= ijk.min(0)
    dims = ijk.max(0) + 1
    with open(args.out, "wb") as fh:
        fh.write(struct.pack("<If4H", len(ijk), h * b, *[int(v) for v in dims], 0))
        fh.write(ijk.astype("<u2").tobytes())
        fh.write(onp.clip(onp.rint(d * 255), 0, 255).astype(onp.uint8).tobytes())
    print(f"grid {nx}x{ny}x{nz} -> {mx}x{my}x{mz} (block {b}), {len(ijk):,} points of density >= {args.min}, "
          f"{os.path.getsize(args.out)/1e6:.1f} MB ({time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
