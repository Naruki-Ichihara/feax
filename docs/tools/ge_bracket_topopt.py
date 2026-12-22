"""Landing hero: narrow-band topology optimisation of the GE jet engine bracket with feax.

The 2013 GrabCAD "GE jet engine bracket challenge" geometry (the STEP as pre-processed by the
fenics-dolfiny demo: rotated onto the axes, the four bolt regions split off as separate
volumes, and the bolt seats / pin bores coloured) is voxelised onto an implicit
``StructuredGrid`` and optimised for minimum compliance under one of the challenge's load
cases with ``NarrowBandCMG`` (matrix-free geometric multigrid, O(band) memory), a coarse-to-
fine bootstrap (2 mm -> 1 mm -> 0.5 mm -> 0.25 mm) and feax's pure-JAX MMA with two
constraints: the global volume fraction and a local volume constraint (Wu et al. 2018:
the density averaged over a window of radius R must not exceed alpha anywhere, aggregated
with a p-norm), which spreads the material into a porous, bone-like infill.

    python -u docs/tools/ge_bracket_topopt.py --step ge_bracket_rotated_nonds.step --out run/

Writes, per level, the part cell ids (``L{l}_part.npy``), the density on the part cells at
the saved iterations (``L{l}_it{it:03d}.npy``, float16) and ``meta.json`` (grids, ladder,
load nodes, history). The web exporter turns these into the hero animation.

Load cases (GrabCAD challenge, as in the dolfiny demo): 1 = 8000 lb up (+z), 2 = 8500 lb
out (-y), 3 = 9500 lb at 42 deg from vertical (-y/+z), 4 = 5000 lb.in torsion about x as an
opposing couple on the two pin bores (``--case``). Bolt seats clamped, bolt volumes and a
shell around the pin bores always solid. Ti-6Al-4V: E = 110 GPa, nu = 0.31.
"""
from __future__ import annotations

import argparse
import faulthandler
import json
import os
import signal
import sys
import time
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as onp
from scipy.ndimage import binary_dilation, distance_transform_edt
from scipy.spatial import cKDTree

import feax as fe
from feax.experimental import NarrowBandCMG
from feax.experimental.narrowband import create_sensitivity_filter_dense
from feax.experimental.cmg_slab import SlabCMG
from feax.experimental.mma import MMA

faulthandler.register(signal.SIGUSR1, all_threads=True)

LB = 4.4482216                        # N per lbf
IN = 25.4                             # mm per inch
E0, NU = 110e3, 0.31                  # MPa (Ti-6Al-4V)
COLORS = {"grey": (114, 121, 128, 255), "green": (0, 255, 0, 255),
          "blue": (0, 0, 255, 255), "red": (255, 0, 0, 255)}


def log(*a):
    print(*a, flush=True)


# ----------------------------------------------------------------------------- geometry
def load_geometry(step, surf_size):
    """Surface triangles per volume (closed shells) and per colour, from gmsh/OCC."""
    import gmsh
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    gmsh.model.occ.importShapes(step)
    gmsh.model.occ.synchronize()
    gmsh.option.setNumber("Mesh.MeshSizeMax", surf_size)
    gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 1)
    gmsh.option.setNumber("Mesh.MinimumElementsPerTwoPi", 16)
    gmsh.model.mesh.generate(2)
    ntags, coords, _ = gmsh.model.mesh.getNodes()
    P = coords.reshape(-1, 3)
    idx = onp.zeros(int(ntags.max()) + 1, onp.int64)
    idx[ntags] = onp.arange(len(ntags))

    def surf_tris(tag):
        _, _, nn = gmsh.model.mesh.getElements(2, tag)
        return idx[nn[0]].reshape(-1, 3) if nn else onp.zeros((0, 3), onp.int64)

    vols = [v for _, v in gmsh.model.getEntities(3)]
    shells = {}
    for v in vols:
        faces = gmsh.model.getBoundary([(3, v)], oriented=False, recursive=False)
        shells[v] = onp.concatenate([surf_tris(t) for _, t in faces])
    by_color = {k: [] for k in COLORS}
    inv = {c: k for k, c in COLORS.items()}
    for _, s in gmsh.model.getEntities(2):
        by_color[inv[gmsh.model.getColor(2, s)]].append(surf_tris(s))
    by_color = {k: onp.concatenate(v) if v else onp.zeros((0, 3), onp.int64) for k, v in by_color.items()}
    gmsh.finalize()
    body = min(vols, key=lambda v: -len(shells[v]))     # the main volume has by far the most faces
    bolts = [v for v in vols if v != body]
    return P, shells, body, bolts, by_color


def surface_samples(P, tris):
    """Points on a triangle set, roughly one per edge length / 2: vertices, edge midpoints, centroids."""
    a, b, c = P[tris[:, 0]], P[tris[:, 1]], P[tris[:, 2]]
    return onp.concatenate([a, b, c, (a + b) / 2, (b + c) / 2, (a + c) / 2, (a + b + c) / 3])


def voxelize_shell(P, tris, grid):
    """Cells of ``grid`` whose centre lies inside the closed triangle surface (z scanline parity).

    For each triangle, the pixel (x, y) centres inside its projection get a z crossing; a cell
    centre is inside when an odd number of crossings lies below it. Pixel centres are offset by
    an irrational fraction of a cell so no centre lands exactly on a shared edge.
    """
    nx, ny, nz = grid.nx, grid.ny, grid.nz
    h = float(grid.spacing[0])
    ox, oy, oz = grid.origin
    jx, jy = 0.5 + 0.0137, 0.5 + 0.0291
    V = P[tris]                                                  # (nt, 3, 3)
    cols, zs = [], []
    for (a, b, c) in V:
        det = (b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1])
        if abs(det) < 1e-14:
            continue
        xmin, xmax = min(a[0], b[0], c[0]), max(a[0], b[0], c[0])
        ymin, ymax = min(a[1], b[1], c[1]), max(a[1], b[1], c[1])
        i0, i1 = int(onp.ceil((xmin - ox) / h - jx)), int(onp.floor((xmax - ox) / h - jx))
        j0, j1 = int(onp.ceil((ymin - oy) / h - jy)), int(onp.floor((ymax - oy) / h - jy))
        i0, i1, j0, j1 = max(i0, 0), min(i1, nx - 1), max(j0, 0), min(j1, ny - 1)
        if i1 < i0 or j1 < j0:
            continue
        ii, jj = onp.meshgrid(onp.arange(i0, i1 + 1), onp.arange(j0, j1 + 1), indexing="ij")
        px = ox + (ii.ravel() + jx) * h
        py = oy + (jj.ravel() + jy) * h
        l1 = ((b[0] - px) * (c[1] - py) - (c[0] - px) * (b[1] - py)) / det
        l2 = ((c[0] - px) * (a[1] - py) - (a[0] - px) * (c[1] - py)) / det
        l3 = 1.0 - l1 - l2
        inside = (l1 >= 0) & (l2 >= 0) & (l3 >= 0)
        if not inside.any():
            continue
        z = l1[inside] * a[2] + l2[inside] * b[2] + l3[inside] * c[2]
        cols.append(ii.ravel()[inside] * ny + jj.ravel()[inside])
        zs.append(z)
    if not cols:
        return onp.zeros((nx, ny, nz), bool)
    col = onp.concatenate(cols)
    z = onp.concatenate(zs)
    Lz = (nz + 2) * h
    keys = onp.sort(col.astype(onp.float64) * Lz + (z - oz) + h)
    cc = onp.arange(nx * ny, dtype=onp.float64)
    base = onp.searchsorted(keys, cc * Lz)                       # first crossing of each column
    zc = (onp.arange(nz) + 0.5) * h + h                          # cell centres (same offset as keys)
    q = (cc[:, None] * Lz + zc[None, :]).ravel()
    cnt = onp.searchsorted(keys, q).reshape(nx * ny, nz) - base[:, None]
    return (cnt % 2 == 1).reshape(nx, ny, nz)


def nodes_near(grid, samples, radius):
    """Global ids of grid nodes within ``radius`` of any sample point."""
    cells = grid.dilate_cells(grid.voxelize(samples), margin=1)
    nodes = onp.unique(grid.cell_to_nodes(cells))
    d, _ = cKDTree(samples).query(grid.node_coords(nodes), distance_upper_bound=radius)
    return nodes[onp.isfinite(d)]


# ----------------------------------------------------------------------------- level setup
def build_level(h, fine, lvl, geo, args):
    """Grid, masks, fixed/load node sets and the cmg instance at cell size ``h``."""
    P, shells, body, bolts, by_color = geo
    f = 2 ** lvl
    grid = fe.StructuredGrid((fine.nx // f, fine.ny // f, fine.nz // f),
                             spacing=fine.spacing * f, origin=fine.origin)
    t0 = time.time()
    part = onp.zeros((grid.nx, grid.ny, grid.nz), bool)
    keep = onp.zeros_like(part)
    for v, tris in shells.items():
        m = voxelize_shell(P, tris, grid)
        part |= m
        if v in bolts:
            keep |= m
    pin_samples = surface_samples(P, onp.concatenate([by_color["green"], by_color["blue"]]))
    pin_cells = grid.dilate_cells(grid.voxelize(pin_samples), margin=int(onp.ceil(args.pin_shell / h)))
    keep.reshape(-1)[pin_cells] = True
    keep &= part
    r = 0.75 * h
    fixed = nodes_near(grid, surface_samples(P, by_color["red"]), r)   # for the log only
    left = nodes_near(grid, surface_samples(P, by_color["green"]), r)
    right = nodes_near(grid, surface_samples(P, by_color["blue"]), r)
    c_left = grid.node_coords(left).mean(0)
    c_right = grid.node_coords(right).mean(0)
    lever = float(onp.linalg.norm(c_left - c_right))
    log(f"[L{lvl}] h={h} grid {(grid.nx, grid.ny, grid.nz)} = {grid.num_cells/1e6:.2f}M cells, "
        f"part {part.sum()/1e6:.3f}M, keep {keep.sum()/1e6:.3f}M, fixed nodes {fixed.size}, "
        f"pin nodes {left.size}+{right.size}, lever {lever:.1f} mm  ({time.time()-t0:.1f}s)")

    # The predicate is evaluated on every multigrid level (coarser grids of the same origin), so
    # it must be geometric: a node is clamped when it lies within 0.75 cells of a bolt seat.
    red = surface_samples(P, by_color["red"])
    tree = cKDTree(red)
    hc = 4.0 * h                                                  # coarse occupancy mask for a cheap pre-filter
    cdims = tuple(int(onp.ceil(n * h / hc)) + 2 for n in (grid.nx, grid.ny, grid.nz))
    near = onp.zeros(cdims, bool)
    cidx = onp.floor((red - grid.origin) / hc).astype(onp.int64)
    near[tuple(cidx.T)] = True
    near = binary_dilation(near, iterations=1)

    def fixed_pred(ni, nj, nk, nx, ny, nz):
        s = float(grid.spacing[0]) * grid.nx / nx                 # this level's cell size
        X = grid.origin + onp.stack([ni, nj, nk], -1) * s
        ci = onp.clip(onp.floor((X - grid.origin) / hc).astype(onp.int64), 0, onp.array(cdims) - 1)
        out = near[ci[:, 0], ci[:, 1], ci[:, 2]]
        cand = onp.nonzero(out)[0]
        d, _ = tree.query(X[cand], distance_upper_bound=0.75 * s)
        out[cand] = onp.isfinite(d)
        return out

    cmg = NarrowBandCMG(grid, fixed_pred, nu=NU, E0=E0, Emin=E0 * 1e-9, penal=3.0,
                        cg_tol=args.cg_tol, cg_maxit=400, bucket=args.bucket, precision="mixed",
                        smoother=args.smoother, pre=args.sweeps, post=args.sweeps, cheb_ratio=args.cheb_ratio)

    s42, c42 = onp.sin(onp.deg2rad(42.0)), onp.cos(onp.deg2rad(42.0))
    T = 5000.0 * LB * IN                                          # N.mm
    cases = {  # name, [(node set, total force vector in N)]
        1: ("F1 vertical up", [("both", onp.array([0., 0., 1.]) * 8000 * LB)]),
        2: ("F2 horizontal out", [("both", onp.array([0., -1., 0.]) * 8500 * LB)]),
        3: ("F3 42deg", [("both", onp.array([0., -s42, c42]) * 9500 * LB)]),
        4: ("F4 torsion", [("left", onp.array([0., -1., 0.]) * T / lever),
                           ("right", onp.array([0., 1., 0.]) * T / lever)]),
    }
    name, parts = cases[args.case]
    sets = {"both": onp.union1d(left, right), "left": left, "right": right}

    def load(levels):
        band_nodes = levels[0]["nodes"]
        b = onp.zeros(levels[0]["ndof"])
        for which, F in parts:
            ns = sets[which]
            ns = ns[onp.isin(ns, band_nodes)]
            for comp in range(3):
                if F[comp] != 0.0:
                    b += cmg.load_vector(levels, ns, comp=comp, value=F[comp] / ns.size)
        return b

    return dict(grid=grid, part=part, keep=keep, cmg=cmg, load=load, case=name,
                fixed=fixed, left=left, right=right)


# ----------------------------------------------------------------------------- the loop
def seed_from_coarser(rho_coarse, part):
    """Upsample a coarser density (x2 per axis) onto the finer part; fine part cells whose coarse
    parent was outside the coarse part take the value of the nearest covered cell."""
    up = onp.repeat(onp.repeat(onp.repeat(rho_coarse, 2, 0), 2, 1), 2, 2)
    covered = up > 0.0
    missing = part & ~covered
    if missing.any():
        idx = distance_transform_edt(~covered, return_distances=False, return_indices=True)
        up = onp.where(missing, up[idx[0], idx[1], idx[2]], up)
    return onp.where(part, up, 0.0)


def box_sum(a, r):
    """Sum of ``a`` over the (2r+1)^3 window around every cell (separable cumsum, zero outside)."""
    for ax in range(3):
        pad = [(0, 0)] * 3
        pad[ax] = (r + 1, r)
        c = jnp.cumsum(jnp.pad(a, pad), axis=ax)
        n = a.shape[ax]
        a = (jax.lax.slice_in_dim(c, 2 * r + 1, 2 * r + 1 + n, axis=ax)
             - jax.lax.slice_in_dim(c, 0, n, axis=ax))
    return a


def dilate(m):
    """One step of binary dilation with the 6-neighbour cross (as scipy's default), on the device."""
    p = jnp.pad(m, 1)
    return (p[1:-1, 1:-1, 1:-1] | p[:-2, 1:-1, 1:-1] | p[2:, 1:-1, 1:-1] | p[1:-1, :-2, 1:-1]
            | p[1:-1, 2:, 1:-1] | p[1:-1, 1:-1, :-2] | p[1:-1, 1:-1, 2:])


def make_local_volume(design, r, p):
    """``P(rho) = ( mean_e rhobar_e^p )^(1/p)`` over the design cells, ``rhobar_e`` being the
    density averaged over the design cells in the window of radius ``r`` cells around ``e``.
    The passive solid (bolt blocks, pin shells) is left out on both sides: it is not a design
    choice, and at fine resolution it would dominate the aggregate and make the limit
    unreachable. Returns a jitted ``(P, dP/drho)`` on the full grid (float32, on the device)."""
    maskf = jnp.asarray(design, jnp.float32)
    cnt = jnp.maximum(box_sum(maskf, r), 1.0)
    n_design = float(design.sum())

    def P(rho):
        rb = box_sum(rho * maskf, r) / cnt
        return (jnp.sum(jnp.where(maskf > 0, rb, 0.0) ** p) / n_design) ** (1.0 / p)

    return jax.jit(jax.value_and_grad(P))


class OCState(NamedTuple):
    x: jax.Array
    f0: jax.Array
    df0: jax.Array
    aux: dict


class OC:
    """Optimality criteria for compliance under one volume constraint.

    ``x <- clip(x * sqrt(-df0 / lam), move limits, bounds)``, with ``lam`` bisected so that the
    design cells sum to ``target`` (the volume limit). Same ``init`` / ``step`` interface as MMA.
    A cell with no sensitivity (outside the band) steps down by the move limit every iteration.
    """

    def __init__(self, evaluate, lo, hi, target, move=0.2):
        self._eval = evaluate

        @jax.jit
        def update(x, df0):
            s = x * jnp.sqrt(jnp.maximum(-df0, 0.0))
            a, b = jnp.maximum(lo, x - move), jnp.minimum(hi, x + move)
            xn = lambda lam: jnp.clip(s / jnp.sqrt(lam), a, b)
            smax = jnp.maximum(jnp.max(s), 1e-300)
            l1, l2 = (smax / hi) ** 2 * 1e-12, (smax / lo) ** 2 * 1e12

            def body(_, l):
                l1, l2 = l
                lm = jnp.sqrt(l1 * l2)
                over = jnp.sum(xn(lm)) > target
                return jnp.where(over, lm, l1), jnp.where(over, l2, lm)

            l1, l2 = jax.lax.fori_loop(0, 120, body, (l1, l2))
            return xn(jnp.sqrt(l1 * l2))

        self._update = update

    def init(self, x):
        x = jnp.asarray(x)
        f0, df0, _, _, aux = self._eval(x)
        return OCState(x, f0, df0, aux)

    def step(self, state):
        x = self._update(state.x, state.df0)
        f0, df0, _, _, aux = self._eval(x)
        return OCState(x, f0, df0, aux)


def run_level(L, lvl, rho_grid, n_iter, gus, jit_tail, args, out, rmin_cells, save_every, c0):
    """MMA on the design cells (part minus the passive solid) with two constraints: global and
    local volume. One cmg solve per evaluation, self-adjoint sensitivity, band re-extracted from
    the current design. Returns the final density grid, the history and the compliance scale."""
    grid, part, keep, cmg, load = L["grid"], L["part"], L["keep"], L["cmg"], L["load"]
    nx, ny, nz = grid.nx, grid.ny, grid.nz
    NC = grid.num_cells
    part_ids = onp.nonzero(part.reshape(-1))[0]
    design = part & ~keep
    design_ids = onp.nonzero(design.reshape(-1))[0]
    keep_flat = keep.reshape(-1)
    n_part, n_design = part_ids.size, design_ids.size
    onp.save(os.path.join(out, f"L{lvl}_part.npy"), part_ids.astype(onp.int32 if NC < 2**31 else onp.int64))
    filt = create_sensitivity_filter_dense(grid, rmin_cells)
    # window half-width in cells so that (2r+1)h ~ 2R at every level (same physical window)
    r_local = max(1, int(round((2 * args.local_radius / float(grid.spacing[0]) - 1) / 2)))
    use_local = args.optimizer == "mma" and not args.no_local
    local_vg = make_local_volume(design, r_local, args.local_p) if use_local else None
    # full-grid arrays (density, sensitivity, filter) in --grid-dtype; cell ids in 32 bits when they fit
    gdt = jnp.dtype(args.grid_dtype)
    idt = onp.int32 if NC < 2**31 else onp.int64
    design_dev, part_dev = jnp.asarray(design_ids.astype(idt)), jnp.asarray(part_ids.astype(idt))
    keep_dev = jnp.asarray(onp.nonzero(keep_flat)[0].astype(idt))
    part_g, keep_g = jnp.asarray(part), jnp.asarray(keep)
    log(f"[L{lvl}] design cells {n_design/1e6:.3f}M of {n_part/1e6:.3f}M part cells, "
        f"local window radius {r_local} cells, rmin {rmin_cells:.2f} cells, {n_iter} iterations")

    st = dict(want=None, active=None, levels=None, solver=None, jit_on=False, it=0, c0=c0, P0=None,
              t0=time.time())
    # --slabs N: the solve and its sensitivity run on N devices (SlabCMG). The design, the band
    # mask, the filter, both constraints and MMA stay on the first device; only the band
    # structure (cmg.build / slab.build) is made on the host, and only when the band changes.
    slab = SlabCMG(cmg, args.slabs, coarse_tol=args.slab_coarse_tol,
                   weights=[float(w) for w in args.slab_weights.split(",")] if args.slab_weights else None
                   ) if args.slabs else None

    @jax.jit
    def fields(x, explore):
        """Design vector -> density grid, band mask and global volume, all on the device."""
        rho = jnp.zeros(NC, gdt).at[design_dev].set(x.astype(gdt)).at[keep_dev].set(1.0).reshape(nx, ny, nz)
        m = rho > args.threshold
        for _ in range(args.margin):
            m = dilate(m)
        want = jnp.where(explore, part_g, (m | keep_g) & part_g)
        return rho, want, jnp.sum(jnp.where(part_g, rho, 0.0)) / n_part

    dg1 = jnp.full(n_design, 1.0 / (n_part * args.volfrac))

    def evaluate(x):
        tt = {"t": time.time()}
        def lap(name, *wait):
            if args.profile:
                jax.block_until_ready(wait)
            now = time.time(); prof[name] = prof.get(name, 0.0) + now - tt["t"]; tt["t"] = now
        it = st["it"]
        rho, want, vol = fields(x, it < gus)
        changed = st["want"] is None or not bool(jnp.array_equal(want, st["want"]))
        if changed:
            st["active"] = onp.nonzero(onp.asarray(want).reshape(-1))[0]
            st["active_dev"] = jnp.asarray(st["active"].astype(idt))
        st["want"] = want
        active, active_dev = st["active"], st["active_dev"]
        lap("band")
        use_jit = it >= n_iter - jit_tail
        if slab is not None:
            if changed:
                st["part"] = slab.build(active)
                st["levels"] = st["part"]["levels"]
                st["solver"] = slab.create_solver(st["part"])
                st["b"] = slab.put(slab.split_nodes(st["part"], load(st["levels"])))
                st["jit_on"] = True
                if st["it"] == 0 or args.profile:
                    log(f"        slabs: cuts {st['part']['cuts'].tolist()}, cells/slab "
                        f"{[c for c, _ in st['part']['sizes']]}")
        elif changed or (use_jit and not st["jit_on"]):
            st["levels"] = cmg.build(active)
            st["solver"] = cmg.create_solver(st["levels"], load(st["levels"]),
                                             solver_options=fe.DirectSolverOptions(),
                                             jit=use_jit, return_solution=False)
            st["jit_on"] = use_jit
        lap("build")
        rho_a = rho.reshape(-1)[active_dev].astype(jnp.float64)       # the solve stays in float64
        if slab is not None:
            res = st["solver"](slab.split_cells_dev(st["part"], rho_a), st["b"])
            c, dc_a = res["c"], slab.merge_cells_dev(st["part"], res["dc"])
            st["cg"] = (res["iterations"], res["residual"])
        else:
            rho_h = onp.asarray(rho_a)
            u = onp.asarray(st["solver"](rho_h))
            c, dc_a = cmg.compliance_and_dc(st["levels"], rho_h, u)
            dc_a = jnp.asarray(dc_a)
        lap("solve", dc_a)
        if st["c0"] is None:
            st["c0"] = c
        # scaled by c0 before the cast, so float32 keeps its relative precision
        dc = jnp.zeros(NC, gdt).at[active_dev].set((dc_a / st["c0"]).astype(gdt)).reshape(nx, ny, nz)
        df0 = filt(rho, dc, want).reshape(-1)[design_dev].astype(jnp.float64)
        lap("filter", df0)
        f0 = c / st["c0"]
        vol = float(vol)                                         # global volume constraint
        g1 = vol / args.volfrac - 1.0
        if not use_local:                                        # global volume only
            aux = dict(c=float(c), vol=vol, P=0.0, alpha=0.0, band=int(active.size), jit=st["jit_on"])
            if slab is not None and args.profile:
                log(f"        cg {st['cg'][0]} it, residual {st['cg'][1]:.1e}")
            return f0, df0, jnp.array([g1]), dg1[None], aux
        Pv, dP = local_vg(rho.astype(jnp.float32))               # local volume constraint
        if st["P0"] is None:
            st["P0"] = float(Pv)
        # a seeded level may start slightly infeasible (resolution changes the window average):
        # continue the limit from the initial value down to alpha over the first iterations
        ramp = max(0.0, 1.0 - it / float(args.local_ramp)) if args.local_ramp > 0 else 0.0
        alpha = args.local_alpha + max(0.0, st["P0"] - args.local_alpha) * ramp
        g2 = float(Pv) / alpha - 1.0
        dg2 = jnp.take(dP.reshape(-1), design_dev).astype(df0.dtype) / alpha
        aux = dict(c=float(c), vol=vol, P=float(Pv), alpha=alpha, band=int(active.size), jit=st["jit_on"])
        if slab is not None and args.profile:
            log(f"        cg {st['cg'][0]} it, residual {st['cg'][1]:.1e}")
        lap("local", dg2)
        return f0, df0, jnp.array([g1, g2]), jnp.stack([dg1, dg2]), aux

    if args.optimizer == "oc":
        opt = OC(evaluate, 1e-3, 1.0, target=args.volfrac * n_part - (n_part - n_design), move=args.oc_move)
    else:
        opt = MMA(evaluate, 1e-3, 1.0, n_constraints=2 if use_local else 1, move=args.move, has_aux=True)
    prof = {}
    state = opt.init(onp.clip(rho_grid.reshape(-1)[design_ids], 1e-3, 1.0))
    hist = []
    while True:
        it, a = st["it"], state.aux
        dt = time.time() - st["t0"]; st["t0"] = time.time()
        prof["mma"] = dt - sum(v for k, v in prof.items() if k != "mma")
        if args.profile:
            log("        " + "  ".join(f"{k} {v:.1f}s" for k, v in prof.items()))
        prof = {}
        hist.append(dict(level=lvl, it=it, c=a["c"], f0=float(state.f0), vol=a["vol"], P=a["P"],
                         band=a["band"], jit=a["jit"], dt=dt))
        log(f"[L{lvl}] it {it:3d} {'J' if a['jit'] else 'e'} c={a['c']:.4e} f0={float(state.f0):.4f} "
            f"vol={a['vol']:.3f} local={a['P']:.3f}/{a['alpha']:.3f}  band={a['band']/1e6:.3f}M  {dt:6.1f}s")
        if it % save_every == 0 or it == n_iter - 1:
            rho_p = onp.asarray(fields(state.x, False)[0].reshape(-1)[part_dev])
            onp.save(os.path.join(out, f"L{lvl}_it{it:03d}.npy"), rho_p.astype(onp.float16))
        if it >= n_iter - 1:
            break
        st["it"] = it + 1
        state = opt.step(state)
    return onp.asarray(fields(state.x, False)[0]), hist, st["c0"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--h", type=float, default=0.25, help="finest cell size, mm")
    ap.add_argument("--levels", type=int, default=4, help="multires levels (coarsest = h * 2**(levels-1))")
    ap.add_argument("--iters", default="60,30,25,25", help="iterations per level, coarse to fine")
    ap.add_argument("--case", type=int, default=3, help="load case 1..4 (see the module docstring)")
    ap.add_argument("--volfrac", type=float, default=0.2, help="global volume fraction of the part")
    ap.add_argument("--local-alpha", type=float, default=0.5, help="local volume limit")
    ap.add_argument("--grid-dtype", choices=["float64", "float32"], default="float64",
                    help="dtype of the full-grid arrays of the loop (density, sensitivity, filter)")
    ap.add_argument("--optimizer", choices=["mma", "oc"], default="mma",
                    help="oc: optimality criteria with the global volume constraint only")
    ap.add_argument("--oc-move", type=float, default=0.2, help="OC move limit")
    ap.add_argument("--no-local", action="store_true", help="MMA without the local volume constraint")
    ap.add_argument("--local-radius", type=float, default=5.0, help="local volume window radius, mm")
    ap.add_argument("--local-p", type=float, default=16.0, help="p-norm exponent of the local constraint")
    ap.add_argument("--local-ramp", type=int, default=10, help="iterations over which a level's local limit relaxes to alpha")
    ap.add_argument("--explore", type=int, default=2, help="full-part iterations at the coarsest level")
    ap.add_argument("--jit-tail", type=int, default=6, help="jit the last N iterations of each level")
    ap.add_argument("--rmin", type=float, default=1.5, help="filter radius, mm (clipped to 1.5..3 cells)")
    ap.add_argument("--pin-shell", type=float, default=2.0, help="always-solid shell around the pin bores, mm")
    ap.add_argument("--threshold", type=float, default=1e-2)
    ap.add_argument("--margin", type=int, default=2)
    ap.add_argument("--move", type=float, default=0.1, help="MMA move limit, fraction of the range")
    ap.add_argument("--cg-tol", type=float, default=1e-6)
    ap.add_argument("--bucket", type=int, default=2048)
    ap.add_argument("--save-every", default="1,1,2,2")
    ap.add_argument("--surf-size", type=float, default=None, help="gmsh surface mesh size (default 2h, max 1 mm)")
    ap.add_argument("--profile", action="store_true", help="log the time of each stage per iteration")
    ap.add_argument("--smoother", default="gs", choices=["gs", "chebyshev"],
                    help="multigrid smoother: 8-colour Gauss-Seidel or block-Jacobi Chebyshev")
    ap.add_argument("--sweeps", type=int, default=2, help="pre/post sweeps (gs) or polynomial degree (chebyshev)")
    ap.add_argument("--cheb-ratio", type=float, default=8.0, help="Chebyshev interval [lam/ratio, lam]")
    ap.add_argument("--slabs", type=int, default=0,
                    help="solve on this many devices (SlabCMG, slabs along x); 0 = single device")
    ap.add_argument("--slab-weights", default="",
                    help="share of the band cells per slab, e.g. 0.6,1.2,1.2 (the first device also holds "
                         "the full-grid design arrays); default: even")
    ap.add_argument("--slab-coarse-tol", type=float, default=1e-8,
                    help="relative tolerance of SlabCMG's coarsest-level PCG")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    iters = [int(x) for x in args.iters.split(",")]
    saves = [int(x) for x in args.save_every.split(",")]
    assert len(iters) == args.levels and len(saves) == args.levels

    t0 = time.time()
    surf = args.surf_size or min(1.0, 2 * args.h)
    geo = load_geometry(args.step, surf)
    P = geo[0]
    log(f"geometry: {len(P)} surface nodes, volumes {sorted(geo[1])} (body {geo[2]}, bolts {geo[3]}), "
        f"faces by colour {{{', '.join(f'{k}: {len(v)}' for k, v in geo[4].items())}}}  ({time.time()-t0:.1f}s)")
    align = 8 * 2 ** (args.levels - 1)
    fine = fe.StructuredGrid.fit(P, h=args.h, pad_cells=4, align=align)
    log(f"finest grid {(fine.nx, fine.ny, fine.nz)} = {fine.num_cells/1e6:.1f}M cells, "
        f"DOF {3*fine.num_nodes/1e6:.0f}M, origin {onp.round(fine.origin, 2)}")

    meta = dict(step=os.path.basename(args.step), h=args.h, levels=[], args=vars(args),
                origin=fine.origin.tolist(), fine_dims=[fine.nx, fine.ny, fine.nz])
    rho_grid = None
    c0 = None
    for lvl_i in range(args.levels):
        lvl = args.levels - 1 - lvl_i                      # coarse (large lvl) to fine (0)
        h = args.h * 2 ** lvl
        L = build_level(h, fine, lvl, geo, args)
        grid, part = L["grid"], L["part"]
        rho_grid = onp.where(part, args.volfrac, 0.0) if rho_grid is None else seed_from_coarser(rho_grid, part)
        rmin_cells = float(onp.clip(args.rmin / h, 1.5, 3.0))
        gus = args.explore if lvl_i == 0 else 0
        rho_grid, hist, c0 = run_level(L, lvl, rho_grid, iters[lvl_i], gus, args.jit_tail, args,
                                       args.out, rmin_cells, saves[lvl_i], c0)
        meta["levels"].append(dict(level=lvl, h=h, dims=[grid.nx, grid.ny, grid.nz],
                                   part_cells=int(part.sum()), history=hist, case=L["case"],
                                   fixed_nodes=int(L["fixed"].size),
                                   pin_nodes=[int(L["left"].size), int(L["right"].size)]))
        with open(os.path.join(args.out, "meta.json"), "w") as f:
            json.dump(meta, f, indent=1)
        log(f"[L{lvl}] done, total {(time.time()-t0)/60:.1f} min")
    log("finished")


if __name__ == "__main__":
    main()
