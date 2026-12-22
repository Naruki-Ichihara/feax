"""A topology-optimisation snapshot of ge_bracket_topopt.py -> a web-ready GLB surface.

Reads ``L{level}_part.npy`` (the part's cell ids in the level's grid) and the density
snapshot ``L{level}_it{it}.npy`` from a run directory, and the grid (finest dims, origin,
cell size) from its ``meta.json``. The density is put back on the grid, cropped to the
material, smoothed a little (Gaussian, ``--sigma`` cells), and its ``--iso`` surface is
extracted by marching cubes, decimated to about ``--faces`` triangles and written as a
binary glTF (positions, smooth normals, one PBR material) in metres, centred on the origin,
for ``<model-viewer>`` on the landing page.

    python docs/tools/topopt_glb.py RUN_DIR --it 15 --out docs/static/models/ge_bracket.glb
"""

import argparse
import json
import os
import struct
import time

import numpy as onp
import pyvista as pv
from scipy.ndimage import gaussian_filter
from skimage.measure import marching_cubes


def write_glb(path, pos, nrm, idx, color, metallic, roughness):
    """Minimal glTF 2.0 binary: one mesh, one primitive, one material."""
    pos = onp.ascontiguousarray(pos, onp.float32)
    nrm = onp.ascontiguousarray(nrm, onp.float32)
    idx = onp.ascontiguousarray(idx, onp.uint32).reshape(-1)
    blobs = [idx.tobytes(), pos.tobytes(), nrm.tobytes()]
    offs, buf = [], b""
    for b in blobs:
        offs.append(len(buf))
        buf += b + b"\0" * (-len(b) % 4)
    gltf = {
        "asset": {"version": "2.0", "generator": "feax docs/tools/topopt_glb.py"},
        "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 1, "NORMAL": 2}, "indices": 0, "material": 0}]}],
        "materials": [{"pbrMetallicRoughness": {"baseColorFactor": list(color) + [1.0],
                                                "metallicFactor": metallic, "roughnessFactor": roughness}}],
        "buffers": [{"byteLength": len(buf)}],
        "bufferViews": [
            {"buffer": 0, "byteOffset": offs[0], "byteLength": len(blobs[0]), "target": 34963},
            {"buffer": 0, "byteOffset": offs[1], "byteLength": len(blobs[1]), "target": 34962},
            {"buffer": 0, "byteOffset": offs[2], "byteLength": len(blobs[2]), "target": 34962},
        ],
        "accessors": [
            {"bufferView": 0, "componentType": 5125, "count": int(idx.size), "type": "SCALAR"},
            {"bufferView": 1, "componentType": 5126, "count": int(len(pos)), "type": "VEC3",
             "min": pos.min(0).tolist(), "max": pos.max(0).tolist()},
            {"bufferView": 2, "componentType": 5126, "count": int(len(nrm)), "type": "VEC3"},
        ],
    }
    js = json.dumps(gltf, separators=(",", ":")).encode()
    js += b" " * (-len(js) % 4)
    with open(path, "wb") as f:
        f.write(struct.pack("<III", 0x46546C67, 2, 12 + 8 + len(js) + 8 + len(buf)))
        f.write(struct.pack("<II", len(js), 0x4E4F534A) + js)
        f.write(struct.pack("<II", len(buf), 0x004E4942) + buf)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir")
    ap.add_argument("--level", type=int, default=0)
    ap.add_argument("--it", type=int, required=True)
    ap.add_argument("--iso", type=float, default=0.5)
    ap.add_argument("--sigma", type=float, default=0.8, help="Gaussian smoothing, cells")
    ap.add_argument("--faces", type=int, default=300_000, help="target triangle count")
    ap.add_argument("--color", default="0.80,0.80,0.82", help="base colour, linear RGB")
    ap.add_argument("--metallic", type=float, default=0.55)
    ap.add_argument("--roughness", type=float, default=0.38)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    t0 = time.time()
    meta = json.load(open(os.path.join(args.run_dir, "meta.json")))
    f = 2 ** args.level
    nx, ny, nz = (d // f for d in meta["fine_dims"])
    h = float(meta["h"]) * f
    origin = onp.asarray(meta["origin"], float)
    part = onp.load(os.path.join(args.run_dir, f"L{args.level}_part.npy"))
    rho = onp.load(os.path.join(args.run_dir, f"L{args.level}_it{args.it:03d}.npy"))
    grid = onp.zeros(nx * ny * nz, onp.float32)
    grid[part.astype(onp.int64)] = rho.astype(onp.float32)
    grid = grid.reshape(nx, ny, nz)
    del part, rho

    solid = onp.argwhere(grid > 0.05)
    lo = onp.maximum(solid.min(0) - 3, 0)
    hi = onp.minimum(solid.max(0) + 4, (nx, ny, nz))
    del solid
    sub = onp.pad(grid[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]], 1)       # closed at the crop
    del grid
    if args.sigma > 0:
        sub = gaussian_filter(sub, args.sigma)
    print(f"grid {nx}x{ny}x{nz}, h={h} mm, crop {sub.shape} ({time.time()-t0:.1f}s)", flush=True)

    verts, faces, _, _ = marching_cubes(sub, level=args.iso, spacing=(h, h, h))
    verts += (lo - 1 + 0.5) * h + origin                                # cell centres, mm
    print(f"marching cubes: {len(faces):,} triangles ({time.time()-t0:.1f}s)", flush=True)

    mesh = pv.PolyData(verts, onp.hstack([onp.full((len(faces), 1), 3), faces]).astype(onp.int64))
    if len(faces) > args.faces:
        mesh = mesh.decimate(1.0 - args.faces / len(faces))
    mesh = mesh.clean().compute_normals(auto_orient_normals=True, split_vertices=False, consistent_normals=True)
    pos = onp.asarray(mesh.points, float)
    pos = (pos - 0.5 * (pos.min(0) + pos.max(0))) * 1e-3                 # centred, metres
    tri = onp.asarray(mesh.faces).reshape(-1, 4)[:, 1:]
    nrm = onp.asarray(mesh.point_data["Normals"], float)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    write_glb(args.out, pos, nrm, tri, [float(c) for c in args.color.split(",")], args.metallic, args.roughness)
    print(f"wrote {args.out}: {len(tri):,} triangles, {os.path.getsize(args.out)/1e6:.1f} MB "
          f"({time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
