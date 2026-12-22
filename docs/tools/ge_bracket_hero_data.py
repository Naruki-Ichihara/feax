"""Write the landing hero's data: the GE bracket density field at every level of a multiresolution run.

The hero shows the giga-voxel narrow-band topology optimisation of the GE jet engine bracket
(docs/tools/ge_bracket_topopt.py) as an X-ray: the density of every level, from the coarsest
grid to the finest, is ray-marched in the browser, so the voxels are drawn as they are and one
level dissolves into the next by interpolating the two fields. All grids share one box, so the
same texture coordinate addresses every level.

    PYTHONPATH=/workspace JAX_PLATFORMS=cpu python docs/tools/ge_bracket_hero_data.py \
        --run run030/ --step ge_bracket_rotated_nonds.step --out docs/static/data

writes ``ge_bracket_base.fxv`` (an occupancy mask for empty-space skipping, the design domain
and the coarsest level), ``ge_bracket_L<k>.fxv`` for each finer level, coarse to fine, so the
page can start as soon as the small files are in, and ``ge_bracket_edges.fxe``, the edges of the
original bracket's CAD model as polylines, drawn as thin lines around the X-ray, and
``ge_bracket_final.fxs``, the finest level's design as a smooth closed surface (the density
isosurface at 0.5 after a Gaussian of ``--smooth`` cells, decimated to ``--surface-budget``
triangles), which the page dissolves the X-ray into at the end.

Densities are the saved design variables; on the narrow band the floor sits at about 0.1, and
``--floor`` and ``--ceiling`` map that range to 0..1 before quantisation so the band does not haze.

Format "FXV1" (little endian): magic 'FXV1'; uint32 n_volumes; float32 box origin[3], size[3] (mm);
    per volume: uint32 kind (0 occupancy, 1 domain, 2 design level); float32 h (cell size, mm);
    uint32 dims[3] (nx, ny, nz); uint32 design cells; uint32 bits per voxel (8, 4 or 1);
    uint32 n_bytes; data, padded to 4 bytes.
Voxel order is x fastest, then y, then z (what a 3D texture expects). Values below 8 bits are
packed most-significant first, as numpy.packbits does. Each file is gzip-compressed.

Format "FXE1": magic 'FXE1'; uint32 n_segments; float32 xyz of both ends of every segment (mm).
Format "FXS1": magic 'FXS1'; uint32 n_verts, n_tris; float32 bmin[3], bmax[3] (mm);
    uint16 pos[n_verts, 3] (quantised over bmin..bmax); uint32 tri[n_tris, 3].
"""
import argparse
import gzip
import json
import os
import struct
import sys
from types import SimpleNamespace

import numpy as onp
import pyvista as pv
from scipy.ndimage import binary_dilation, gaussian_filter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ge_bracket_topopt import load_geometry, voxelize_shell  # noqa: E402

OCC_H = 4.8      # occupancy cell, mm (2 coarsest cells)


def level_density(run, meta, L, floor, ceiling):
    nx, ny, nz = L["dims"]
    lvl = L["level"]
    its = sorted(int(f[5:8]) for f in os.listdir(run) if f.startswith(f"L{lvl}_it") and f.endswith(".npy"))
    part = onp.load(os.path.join(run, f"L{lvl}_part.npy"))
    rho = onp.zeros(nx * ny * nz, onp.float32)
    rho[part] = onp.load(os.path.join(run, f"L{lvl}_it{its[-1]:03d}.npy")).astype(onp.float32)
    v = onp.clip((rho.reshape(nx, ny, nz) - floor) / (ceiling - floor), 0.0, 1.0)
    return v, its[-1]


def domain_mask(step, meta, h, size):
    """Cells of an h grid over the run's box whose centre lies inside the STEP's closed shells."""
    P, shells, body, bolts, _ = load_geometry(step, size)
    fx, fy, fz = meta["fine_dims"]
    n = int(round(fx * meta["h"] / h)), int(round(fy * meta["h"] / h)), int(round(fz * meta["h"] / h))
    grid = SimpleNamespace(nx=n[0], ny=n[1], nz=n[2], spacing=(h, h, h), origin=tuple(meta["origin"]))
    mask = voxelize_shell(P, shells[body], grid)
    for b in bolts:
        mask |= voxelize_shell(P, shells[b], grid)
    return mask


def domain_edges(step, size):
    """The CAD model's edges as line segments (n, 2, 3), mm: the B-rep curves, meshed by gmsh."""
    import gmsh
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    gmsh.model.occ.importShapes(step)
    gmsh.model.occ.synchronize()
    gmsh.option.setNumber("Mesh.MeshSizeMax", size)
    gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 1)
    gmsh.option.setNumber("Mesh.MinimumElementsPerTwoPi", 24)
    gmsh.model.mesh.generate(1)
    ntags, coords, _ = gmsh.model.mesh.getNodes()
    P = coords.reshape(-1, 3)
    idx = onp.zeros(int(ntags.max()) + 1, onp.int64)
    idx[ntags] = onp.arange(len(ntags))
    segs = []
    for _, c in gmsh.model.getEntities(1):
        _, _, nn = gmsh.model.mesh.getElements(1, c)
        if nn:
            segs.append(idx[nn[0]].reshape(-1, 2))
    gmsh.finalize()
    return P[onp.concatenate(segs)]


def final_surface(run, meta, L, smooth, budget):
    """The level's design as a closed triangle surface: rho = 0.5 of the Gaussian-smoothed density."""
    nx, ny, nz = L["dims"]
    h = L["h"]
    lvl = L["level"]
    its = sorted(int(f[5:8]) for f in os.listdir(run) if f.startswith(f"L{lvl}_it") and f.endswith(".npy"))
    part = onp.load(os.path.join(run, f"L{lvl}_part.npy"))
    rho = onp.zeros(nx * ny * nz, onp.float32)
    rho[part] = onp.load(os.path.join(run, f"L{lvl}_it{its[-1]:03d}.npy")).astype(onp.float32)
    padded = onp.zeros((nx + 2, ny + 2, nz + 2), onp.float32)      # one void cell around the grid
    padded[1:-1, 1:-1, 1:-1] = rho.reshape(nx, ny, nz)
    if smooth > 0:
        padded = gaussian_filter(padded, sigma=smooth, truncate=3.0)
    img = pv.ImageData(dimensions=(nx + 3, ny + 3, nz + 3), spacing=(h, h, h),
                       origin=tuple(onp.asarray(meta["origin"]) - h))
    img.cell_data["rho"] = padded.ravel(order="F")
    surf = img.cell_data_to_point_data().contour([0.5], scalars="rho").triangulate().clean()
    raw = surf.n_cells
    if raw > budget:
        surf = surf.decimate(1.0 - budget / raw).clean()
    print(f"surface: {raw} -> {surf.n_cells} tris, {surf.n_points} pts", flush=True)
    return surf


def pack_surface(surf):
    P = onp.asarray(surf.points, onp.float64)
    tri = surf.faces.reshape(-1, 4)[:, 1:].astype("<u4")
    bmin, bmax = P.min(0), P.max(0)
    q = onp.clip(onp.rint((P - bmin) * (65535.0 / (bmax - bmin))), 0, 65535).astype("<u2")
    blob = b"FXS1" + struct.pack("<II", len(P), len(tri)) + onp.asarray(bmin, "<f4").tobytes() + onp.asarray(bmax, "<f4").tobytes()
    qb = q.tobytes()
    return blob + qb + b"\0" * (-len(qb) % 4) + tri.tobytes()


def pack(volume, bits):
    """Quantise a (nx, ny, nz) float field in 0..1 to ``bits`` per voxel, x fastest."""
    q = onp.clip(onp.rint(volume * (2 ** bits - 1)), 0, 2 ** bits - 1).astype(onp.uint8)
    q = onp.ascontiguousarray(q.transpose(2, 1, 0)).ravel()       # z, y, x -> x fastest
    if bits == 8:
        return q.tobytes()
    planes = ((q[:, None] >> onp.arange(bits - 1, -1, -1)) & 1).astype(onp.uint8)
    return onp.packbits(planes.ravel(), bitorder="big").tobytes()


def container(meta, volumes):
    origin = onp.asarray(meta["origin"], "<f4")
    size = (onp.asarray(meta["fine_dims"], "<f4") * meta["h"]).astype("<f4")
    parts = [b"FXV1", struct.pack("<I", len(volumes)), origin.tobytes(), size.tobytes()]
    for kind, h, dims, cells, bits, data in volumes:
        parts.append(struct.pack("<IfIIIIII", kind, h, *dims, cells, bits, len(data)))
        parts.append(data + b"\0" * (-len(data) % 4))
    return b"".join(parts)


def write(path, blob):
    data = gzip.compress(blob, 9)
    with open(path, "wb") as f:
        f.write(data)
    print(f"{path}: {len(blob)/1e6:.2f} MB raw, {len(data)/1e6:.2f} MB gzip", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="output directory of ge_bracket_topopt.py (meta.json, L*_part.npy, L*_itNNN.npy)")
    ap.add_argument("--step", required=True, help="the bracket STEP, for the design domain")
    ap.add_argument("--out", required=True, help="directory for the .fxv files")
    ap.add_argument("--floor", type=float, default=0.1, help="density shown as empty")
    ap.add_argument("--ceiling", type=float, default=0.95, help="density shown as solid")
    ap.add_argument("--bits", default="8,8,4,4", help="bits per voxel per level, coarse to fine")
    ap.add_argument("--domain-h", type=float, default=1.2, help="cell size of the design-domain mask, mm")
    ap.add_argument("--domain-size", type=float, default=2.0, help="gmsh surface mesh size for the domain, mm")
    ap.add_argument("--edge-size", type=float, default=1.5, help="gmsh curve mesh size for the CAD edges, mm")
    ap.add_argument("--smooth", type=float, default=2.0, help="Gaussian sigma in cells before contouring the final surface")
    ap.add_argument("--surface-budget", type=int, default=170000, help="triangles kept in the final surface")
    args = ap.parse_args()

    meta = json.load(open(os.path.join(args.run, "meta.json")))
    levels = sorted(meta["levels"], key=lambda L: -L["level"])      # coarse to fine
    bits = [int(b) for b in args.bits.split(",")]
    assert len(bits) == len(levels), "one bit depth per level"
    os.makedirs(args.out, exist_ok=True)

    edges = domain_edges(args.step, args.edge_size).astype("<f4")
    print(f"edges: {len(edges)} segments", flush=True)
    write(os.path.join(args.out, "ge_bracket_edges.fxe"), b"FXE1" + struct.pack("<I", len(edges)) + edges.tobytes())

    dom = domain_mask(args.step, meta, args.domain_h, args.domain_size)
    print(f"domain at {args.domain_h} mm: {dom.shape}, {dom.mean():.3f} full", flush=True)

    # Occupancy at OCC_H: any level's material or the domain, dilated by one cell.
    fx, fy, fz = meta["fine_dims"]
    occ_dims = tuple(int(round(d * meta["h"] / OCC_H)) for d in (fx, fy, fz))
    occ = onp.zeros(occ_dims, bool)

    def pool_into(occ, field, h, thresh):
        f = int(round(OCC_H / h))
        nx, ny, nz = occ_dims
        v = field[:nx * f, :ny * f, :nz * f].reshape(nx, f, ny, f, nz, f).max(axis=(1, 3, 5))
        occ |= v > thresh

    pool_into(occ, dom.astype(onp.float32), args.domain_h, 0.5)
    fields = []
    for L, b in zip(levels, bits):
        v, it = level_density(args.run, meta, L, args.floor, args.ceiling)
        pool_into(occ, v, L["h"], 0.02)
        fields.append((L, b, v, it))
    occ = binary_dilation(occ, iterations=1)
    print(f"occupancy at {OCC_H} mm: {occ_dims}, {occ.mean():.3f} full", flush=True)

    base = [
        (0, OCC_H, occ_dims, 0, 8, pack(occ.astype(onp.float32), 8)),
        (1, args.domain_h, dom.shape, 0, 1, pack(dom.astype(onp.float32), 1)),
    ]
    for i, (L, b, v, it) in enumerate(fields):
        vol = (2, float(L["h"]), tuple(int(d) for d in L["dims"]), int(L["part_cells"]), b, pack(v, b))
        print(f"L{L['level']} h={L['h']} it{it:03d}: {L['dims']}, {b} bit, solid {(v > 0.5).mean():.3f}", flush=True)
        if i == 0:
            base.append(vol)
        else:
            write(os.path.join(args.out, f"ge_bracket_L{L['level']}.fxv"), container(meta, [vol]))
    write(os.path.join(args.out, "ge_bracket_base.fxv"), container(meta, base))
    write(os.path.join(args.out, "ge_bracket_final.fxs"), pack_surface(final_surface(args.run, meta, levels[-1], args.smooth, args.surface_budget)))


if __name__ == "__main__":
    main()
