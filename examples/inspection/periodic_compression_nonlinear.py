"""Nonlinear compression of a periodic UD fibre mesh to the peak load, with FEAX.

A periodic fibre/matrix mesh (``.npz``) is compressed along z, the fibre axis, between
frictionless platens, with

* **periodic sides with free lateral strain**
  (:func:`feax.flat.pbc.prolongation_matrix_from_node_pairs`): a node on one side moves
  as its partner on the opposite side plus a macroscopic in-plane strain times the
  period. ``Exx``, ``Eyy`` and ``Exy`` are unknowns of the solve with no load on them, so
  the average lateral stresses vanish (uniaxial stress, not confined compression). One
  bottom node away from the sides is pinned in x and y against rigid translation.
  ``--sides free`` drops the periodicity: the sides are traction-free surfaces, and a
  second bottom node is held in y against the rotation about z;
* **finite deformation**: total Lagrangian, the energy of the Green-Lagrange strain
  ``E = (F^T F - I)/2``, so fibres rotate with the deformation and their initial
  misalignment (the tracked shape) acts as the imperfection;
* **a nonlinear resin**: J2 deformation theory built on the resin's Ramberg-Osgood shear
  law ``gamma = tau/G + K (tau/tau_y)**n``. With the equivalent shear strain
  ``gamma_eq = sqrt(2 e:e)`` of the deviatoric strain ``e`` and its stress
  ``tau(gamma_eq)``, the energy is ``kappa tr(E)^2/2 + int_0^gamma_eq tau dg``: a
  nonlinear elastic law, the same as J2 plasticity while the loading is proportional
  and monotonic (no unloading);
* fibres transversely isotropic (Saint Venant-Kirchhoff in the fibre frame).

The top is pushed down, and the equilibrium path is followed by arc-length continuation
(``fe.create_arclength_solver``): the applied strain is an unknown of every step and the
length of the step along the path is prescribed instead, so the path is followed past the
peak and through a snap-back, where the applied strain itself decreases and stepping in
strain has no nearby solution. The reduced (periodic) tangent ``P^T K P`` is assembled
at every iteration and factorized by a sparse direct solver (LDLT: cuDSS on a GPU), which
also handles the indefinite tangent past the peak. The step
grows while the corrector converges quickly and is halved when it does not.

``--load shear`` shears the same cell along the fibres instead (longitudinal shear
``gamma_xz``, for the shear modulus ``G12`` and the shear law of the cell): the bottom is
held, the top is moved along x and held in y, free in z, and the periodic sides keep their
free macroscopic strains. The CSV then holds ``gamma`` (top displacement / height),
``tau`` (the x reaction on the top / its area) and ``gamma_core``, the slope of ``u_x``
over z in the middle half of the height, away from the boundary layers at the held ends.

The run stops at the first of: the applied strain reaching ``--max-strain`` (default
0.02), the load falling below ``--drop`` times its peak (default 0.85), and
``--max-steps`` steps (default 400). ``--drop 1.0`` stops at the first step past the
peak: past it the tangent is nearly singular (a snap-back follows), where every solve is
expensive. Ctrl-C ends it early and still writes the results. The strain is not
monotonic along the path: with the peak below ``--max-strain``, the run goes over the
peak and through the snap-back, and stops when the strain comes back up to the limit on
the branch behind it. A kink band that spreads at a steady stress never reaches a low
``--drop``, so there the strain limit is what ends the run.

::

    python examples/inspection/periodic_compression_nonlinear.py mesh.npz --material resin.yml

Writes, next to the mesh (``<mesh>`` gets the suffix ``_free`` with ``--sides free``),

* ``<mesh>_nonlinear.csv``: step, strain, nominal stress, corrector iterations;
* ``<mesh>_steps.xdmf`` (+ ``.h5``): every step as a time series for ParaView, with the
  step number of the CSV as its time. Per node: displacement. Per element: Cauchy stress
  (symmetric, xx xy xz yy yz zz), von Mises stress, pressure, Green-Lagrange strain,
  resin equivalent shear strain, strain energy density, volume ratio ``det F``, the
  deformed fibre direction and its rotation from the initial one in degrees (the kink
  angle), and the material. About 20 MB per step for 250 000 elements
  (``--xdmf displacement`` keeps the displacement alone, 0.5 MB per step);
* ``<mesh>_peak.vtu`` / ``<mesh>_last.vtu``: the same fields at the peak and at the end.

Inputs (not part of the repository)
-----------------------------------
The mesh ``.npz`` holds

* ``points`` (n_nodes, 3) and ``cells`` (n_elements, 4), with ``ele_type`` = ``"TET4"``;
* ``material`` (n_elements,): 1 in the fibres, 0 in the matrix;
* ``direction`` (n_elements, 3): the fibre axis of every element (zero in the matrix);
* ``periodic`` (n_pairs, 3), for periodic sides: rows ``master, slave, axis`` of the node
  pairs across the x sides (axis 0) and the y sides (axis 1).

The material ``.yml`` (``--material``; default ``materials/MR50R12M_epoxy.yml`` next to
this script) holds, as ``{value: ...}`` entries in MPa,

.. code-block:: yaml

    matrix:    {E_m: {value: ...}, nu_m: {value: ...}}
    shear_law: {G12: {value: ...}, tau_y: {value: ...}, K: {value: ...}, n: {value: ...}}
    fiber:     {E_f: {value: ...}}    # optional: E_f2, G_f12, nu_f12, nu_f23

``shear_law`` is the ply's Ramberg-Osgood shear law, taken as the resin's scaled
iso-stress (``G12 = s G_m``, ``K -> K/s``), so the resin's law is ``G_m``, ``tau_y``,
``K s``, ``n``. ``E_f`` is the fibre's axial modulus; its transverse constants ``E_f2``, ``G_f12``,
``nu_f12``, ``nu_f23`` are optional in ``fiber`` (defaults set below).

Needs FEAX and pyyaml; a GPU with cuDSS for the direct solver (on the CPU the solve
falls back to a slower general factorization).
"""

from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import feax as fe
import jax
import jax.numpy as jnp
import numpy as np
import yaml
from feax.assembler import get_res
from feax.flat import pbc

DEFAULT_MATERIAL = Path(__file__).with_name("materials") / "MR50R12M_epoxy.yml"

# Fibre constants used when the material file does not give them [MPa]
E2_F, G12_F, NU12_F, NU23_F = 15e3, 27e3, 0.2, 0.5

_VOIGT = ((0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1))


def _stiffness_ti(e1, e2, g12, nu12, nu23):
    """6x6 Voigt stiffness (11, 22, 33, 23, 13, 12; engineering shear) of a
    transversely isotropic solid with axis 1."""
    g23 = e2 / (2.0 * (1.0 + nu23))
    s = np.zeros((6, 6))
    s[0, 0] = 1.0 / e1
    s[1, 1] = s[2, 2] = 1.0 / e2
    s[0, 1] = s[1, 0] = s[0, 2] = s[2, 0] = -nu12 / e1
    s[1, 2] = s[2, 1] = -nu23 / e2
    s[3, 3] = 1.0 / g23
    s[4, 4] = s[5, 5] = 1.0 / g12
    return np.linalg.inv(s)


def _frame(dx, dy, dz):
    """Rows: the fibre axis and two unit vectors across it (z for the matrix)."""
    d = jnp.array([dx, dy, dz])
    n = jnp.linalg.norm(d)
    a = jnp.where(n > 0.5, d / jnp.maximum(n, 1e-12), jnp.array([0.0, 0.0, 1.0]))
    h = jnp.where(jnp.abs(a[0]) < 0.9, jnp.array([1.0, 0.0, 0.0]), jnp.array([0.0, 1.0, 0.0]))
    b = h - jnp.dot(h, a) * a
    b = b / jnp.linalg.norm(b)
    return jnp.stack([a, b, jnp.cross(a, b)])


def cell_gradients(points, cells, u):
    """Displacement gradient ``du_i/dx_j`` and volume of each linear tetrahedron."""
    x = points[cells]
    d = x[:, 1:] - x[:, :1]
    du = u[cells][:, 1:] - u[cells][:, :1]
    return np.linalg.solve(d, du).transpose(0, 2, 1), np.linalg.det(d) / 6.0


def resin_law(path):
    """``(G, nu, tau_y, K, n, E_f, (E_f2, G_f12, nu_f12, nu_f23))``: the neat resin's
    shear law, the fibre's axial modulus and its transverse constants, from the
    material file ``path`` (entries ``{value: ..., unit: ...}``). Transverse
    constants missing from ``fiber`` take the defaults ``E2_F, G12_F, NU12_F, NU23_F``."""
    with open(path) as f:
        mat = yaml.safe_load(f)

    def value(section, key):
        return float(mat[section][key]["value"])

    nu_m = value("matrix", "nu_m")
    g_m = value("matrix", "E_m") / (2.0 * (1.0 + nu_m))
    s = value("shear_law", "G12") / g_m
    fibre = mat["fiber"]
    transverse = tuple(float(fibre[key]["value"]) if key in fibre else default
                       for key, default in (("E_f2", E2_F), ("G_f12", G12_F),
                                            ("nu_f12", NU12_F), ("nu_f23", NU23_F)))
    return (g_m, nu_m, value("shear_law", "tau_y"), value("shear_law", "K") * s,
            value("shear_law", "n"), value("fiber", "E_f"), transverse)


def make_energy(path, bulk=1.0):
    """The strain energy density ``psi(F - I, material, dx, dy, dz)`` of either phase,
    and the resin's bulk modulus. ``bulk`` scales the resin's volumetric term (0: left
    out, for ``--volumetric nodal``, where :func:`nodal_volumetric` carries it)."""
    G, nu, ty, K, n, e1_f, (e2_f, g12_f, nu12_f, nu23_f) = resin_law(path)
    kappa = 2.0 * G * (1.0 + nu) / (3.0 * (1.0 - 2.0 * nu))
    c_fibre = jnp.asarray(_stiffness_ti(e1_f, e2_f, g12_f, nu12_f, nu23_f))

    @jax.custom_jvp
    def tau(g):
        """``tau(gamma)`` of the Ramberg-Osgood law (g >= 0): Newton from above, where
        the convex law makes it converge monotonically."""
        t0 = jnp.minimum(G * g, ty * (g / K) ** (1.0 / n))

        def step(_, t):
            f = t / G + K * (t / ty) ** n - g
            d = 1.0 / G + n * K / ty * (t / ty) ** (n - 1.0)
            return jnp.maximum(t - f / d, 0.0)

        return jax.lax.fori_loop(0, 40, step, t0)

    @tau.defjvp
    def _tau_jvp(primals, tangents):
        (g,), (dg,) = primals, tangents
        t = tau(g)
        return t, dg / (1.0 / G + n * K / ty * (t / ty) ** (n - 1.0))

    def shear_energy(g):
        """``int_0^g tau dg' = tau g - int_0^tau gamma(t) dt``."""
        t = tau(g)
        return t * g - (t * t / (2.0 * G) + K * ty / (n + 1.0) * (t / ty) ** (n + 1.0))

    def psi(u_grad, material, dx, dy, dz):
        F = u_grad + jnp.eye(3)
        E = 0.5 * (F.T @ F - jnp.eye(3))
        # resin: bulk + J2 deformation theory
        tr = jnp.trace(E)
        e = E - tr / 3.0 * jnp.eye(3)
        g_eq = jnp.sqrt(2.0 * jnp.sum(e * e) + 1e-24)
        psi_m = 0.5 * bulk * kappa * tr * tr + shear_energy(g_eq)
        # fibre: Saint Venant-Kirchhoff, transversely isotropic in its own frame
        q = _frame(dx, dy, dz)
        el = q @ E @ q.T
        ev = jnp.array([el[i, j] * (1.0 if i == j else 2.0) for i, j in _VOIGT])
        psi_f = 0.5 * ev @ c_fibre @ ev
        return jnp.where(material > 0.5, psi_f, psi_m)

    def gamma_eq(u_grad):
        F = u_grad + jnp.eye(3)
        E = 0.5 * (F.T @ F - jnp.eye(3))
        e = E - jnp.trace(E) / 3.0 * jnp.eye(3)
        return jnp.sqrt(2.0 * jnp.sum(e * e))

    info = (f"resin G {G:.4g} MPa, nu {nu:.3g}, tau_y {ty:.4g} MPa, K {K:.4g}, n {n:.4g}; "
            f"fibre E1 {e1_f:.4g}, E2 {e2_f:.4g}, G12 {g12_f:.4g} MPa, "
            f"nu12 {nu12_f:.3g}, nu23 {nu23_f:.3g}")
    return psi, gamma_eq, info, kappa


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("mesh", type=Path, help="periodic mesh .npz (TET4 or TET10)")
    parser.add_argument("--material", type=Path, default=DEFAULT_MATERIAL,
                        help="material file (.yml)")
    parser.add_argument("--sides", choices=("periodic", "free"), default="periodic",
                        help="lateral sides: periodic with free macroscopic strain, or "
                             "traction-free (no periodicity)")
    parser.add_argument("--xdmf", choices=("all", "displacement"), default="all",
                        help="fields saved at every step: all of them, or the displacement only")
    parser.add_argument("--step", type=float, default=1e-3,
                        help="first step, as the strain increment of a linear response")
    parser.add_argument("--max-step", type=float, default=2e-3, help="largest step (same measure)")
    parser.add_argument("--min-step", type=float, default=1e-6)
    parser.add_argument("--load", choices=("compression", "shear"), default="compression",
                        help="compression along the fibres (z), or longitudinal shear: the top "
                             "face moved along x (simple shear gamma_xz)")
    parser.add_argument("--max-strain", type=float, default=None,
                        help="stop when the applied strain (shear: gamma) reaches this value "
                             "(default 0.02; 0.05 with --load shear)")
    parser.add_argument("--max-steps", type=int, default=400)
    parser.add_argument("--drop", type=float, default=0.85,
                        help="stop when the load falls below this fraction of the peak "
                             "(1.0: at the first step past the peak)")
    parser.add_argument("--tol", type=float, default=1e-5,
                        help="corrector: |reduced residual| relative to the reduced load")
    parser.add_argument("--max-iter", type=int, default=12, help="corrector iterations")
    parser.add_argument("--solver", choices=("direct", "amg"), default="direct",
                        help="linear solver of the tangent: sparse direct (LDLT), or GMRES "
                             "with smoothed-aggregation AMG rebuilt at every iteration")
    parser.add_argument("--krylov-tol", type=float, default=1e-6,
                        help="relative tolerance of the GMRES solves (--solver amg)")
    parser.add_argument("--krylov-right", action="store_true",
                        help="--solver amg: precondition GMRES from the right, so that "
                             "--krylov-tol bounds the true residual")
    parser.add_argument("--elimination", choices=("exact", "cycle"), default="exact",
                        help="--solver amg, periodic sides: eliminate the macroscopic strains "
                             "exactly by inner GMRES solves, or approximately by one AMG cycle "
                             "inside the preconditioner of one right-preconditioned GMRES "
                             "(no inner solves; robust near the peak)")
    parser.add_argument("--krylov-maxiter", type=int, default=2000,
                        help="GMRES restart cycles (of 50 iterations) per solve (--solver amg)")
    parser.add_argument("--volumetric", choices=("element", "nodal"), default="element",
                        help="resin volumetric strain: per element, or averaged at the nodes "
                             "against volumetric locking (TET4)")
    parser.add_argument("--smoothing", choices=("none", "edge", "edge-phase"), default="none",
                        help="edge-based smoothed strain (ES-FEM) against the bending stiffness "
                             "of linear tetrahedra; edge-phase keeps fibre and resin apart. "
                             "With --volumetric nodal the resin's volumetric part stays nodal "
                             "(selective ES/NS-FEM). TET4")
    parser.add_argument("--pre-bulk", type=float, default=1.0,
                        help="--solver amg with --volumetric nodal / --smoothing: scale of the "
                             "resin bulk modulus in the element-wise tangent the AMG hierarchy "
                             "is built from")
    args = parser.parse_args()
    shear = args.load == "shear"
    if args.max_strain is None:
        args.max_strain = 0.05 if shear else 0.02
    nodal = args.volumetric == "nodal"
    smoothing = args.smoothing != "none"
    custom = nodal or smoothing             # energy not of the element-wise kind

    if not args.material.is_file():
        raise SystemExit(f"material file not found: {args.material} (see --material)")
    with np.load(args.mesh) as data:
        periodic = args.sides == "periodic"
        ele_type = str(data["ele_type"])
        if ele_type not in ("TET4", "TET10") or (periodic and "periodic" not in data.files):
            raise SystemExit("this example needs a TET4 or TET10 mesh, periodic unless --sides free")
        points = np.asarray(data["points"], np.float64)
        cells, material, direction = data["cells"], data["material"], data["direction"]
        master, slave, axis = data["periodic"].T if periodic else np.zeros((3, 0), int)
        # optional end-surface node sets (a slab cut out of a longer mesh has jagged ends)
        ends = (np.asarray(data["bottom"]), np.asarray(data["top"])) if "bottom" in data.files else None
    if ele_type != "TET4" and custom:
        raise SystemExit("--volumetric nodal and --smoothing need a TET4 mesh")
    psi, gamma_eq, info, kappa = make_energy(args.material, bulk=0.0 if nodal else 1.0)
    print(info + ("; resin volumetric strain averaged at the nodes" if nodal else "")
          + (f"; {args.smoothing} smoothed strain" if smoothing else ""))
    z = points[:, 2]
    z0, z1 = float(z.min()), float(z.max())
    tol = 1e-6 * (z1 - z0)
    if ends is None:
        on_bottom, on_top = np.isclose(z, z0, atol=tol), np.isclose(z, z1, atol=tol)
    else:
        on_bottom, on_top = np.zeros(len(points), bool), np.zeros(len(points), bool)
        on_bottom[ends[0]], on_top[ends[1]] = True, True
    height = float(z[on_top].mean() - z[on_bottom].mean())

    n_full = 3 * len(points)
    centre = points[:, :2].mean(0)
    if periodic:
        P = pbc.prolongation_matrix_from_node_pairs(
            points, master, slave, macro_strain=[(0, 0), (1, 1), (0, 1)])
        span = np.abs(points[slave] - points[master])
        area = span[axis == 0, 0].mean() * span[axis == 1, 1].mean()
        # Against rigid translation in x and y: pin the bottom node nearest the centre
        # among those off the sides (a node with no periodic partner). The symmetric
        # macroscopic strain already excludes the rotation about z.
        paired = np.zeros(len(points), bool)
        paired[np.concatenate([master, slave])] = True
        candidates = np.flatnonzero(on_bottom & ~paired)
    else:
        # No pairs: P is the identity and the sides carry no traction.
        P = pbc.prolongation_matrix_from_node_pairs(points, master, slave)
        area = np.prod(points[:, :2].max(0) - points[:, :2].min(0))
        paired = np.zeros(len(points), bool)
        candidates = np.flatnonzero(on_bottom)
    bottom = np.flatnonzero(on_bottom)
    # Without periodicity the rotation about z is free as well: the y of a second
    # bottom node, the one farthest from the pin along x, is held too (below).
    print(f"{len(points)} nodes, {len(cells)} elements; {n_full} -> {P.shape[1]} unknowns "
          f"({args.sides} sides)")

    mesh = fe.Mesh(points, cells, ele_type)
    pin_node = int(candidates[np.argmin(np.linalg.norm(points[candidates, :2] - centre, axis=1))])
    pin_y_node = int(bottom[np.argmax(np.abs(points[bottom, 0] - points[pin_node, 0]))])
    if custom:
        # The energy couples the elements around an edge (smoothed strain) or a node
        # (nodal volumetric strain): feax.experimental.smoothed_strain builds it from the
        # same density and assembles its exact tangent.
        from feax.experimental.smoothed_strain import (
            SmoothedStrainProblem, SmoothingOptions, smoothed_strain_problem)

        def smoothed(density, mode, nodal_phases=()):
            class Solid(SmoothedStrainProblem):
                def get_energy_density(self):
                    return density
            return smoothed_strain_problem(Solid, mesh, SmoothingOptions(
                mode=mode, phase=np.asarray(material), nodal_phases=nodal_phases,
                nodal_bulk=kappa), location_fns=[])

        problem = smoothed(psi, args.smoothing if smoothing else "element",
                           (0,) if nodal else ())         # phase 0: the resin
    else:
        class Solid(fe.Problem):
            def get_energy_density(self):
                return psi

        problem = Solid(mesh, vec=3, dim=3, ele_type=ele_type, location_fns=[])
    if shear:
        # Simple shear gamma_xz: the bottom held, the top moved along x by the load factor
        # and held in y, free in z (the fibres keep their length as they tilt). In x and y
        # only the nodes off the periodic sides are held: those x/y dofs of the side nodes
        # carry the macroscopic strains, which stay free; the z of the side nodes is held
        # with their whole periodic class, as in compression.
        held_bottom, held_top = on_bottom & ~paired, on_top & ~paired
        bc = fe.DirichletBC.from_specs(problem, [
            fe.DirichletBCSpec(nodes=on_bottom, component="z", value=0.0),
            fe.DirichletBCSpec(nodes=held_bottom, component="x", value=0.0),
            fe.DirichletBCSpec(nodes=held_bottom, component="y", value=0.0),
            fe.DirichletBCSpec(nodes=held_top, component="x", value=1.0),  # times the load factor
            fe.DirichletBCSpec(nodes=held_top, component="y", value=0.0),
        ])
        load_component, load_sign = 0, 1.0
    else:
        bc = fe.DirichletBC.from_specs(problem, [
            fe.DirichletBCSpec(nodes=on_bottom, component="z", value=0.0),
            fe.DirichletBCSpec(nodes=on_top, component="z", value=-1.0),   # times the load factor
            fe.DirichletBCSpec(nodes=[pin_node], component="x", value=0.0),
            fe.DirichletBCSpec(nodes=[pin_node], component="y", value=0.0),
        ] + ([] if periodic else [fe.DirichletBCSpec(nodes=[pin_y_node], component="y", value=0.0)]))
        load_component, load_sign = 2, -1.0
    # the reaction on the moved face (the rows of paired side nodes cancel in pairs)
    top_rows = np.flatnonzero((np.arange(n_full) % 3 == load_component) & on_top.repeat(3))
    # shear: gamma also from the core, the slope of u_x over z in the middle half of the
    # height, away from the boundary layers at the held ends
    core = np.flatnonzero((z > z0 + 0.25 * (z1 - z0)) & (z < z0 + 0.75 * (z1 - z0)))
    core_z = z[core] - z[core].mean()

    def core_gamma(u_flat):
        ux = np.asarray(u_flat)[3 * core]
        return float(np.dot(core_z, ux - ux.mean()) / np.dot(core_z, core_z))

    tp = fe.TracedParams(volume_vars=(
        jnp.asarray(material, jnp.float64),
        *(jnp.asarray(direction[:, k], jnp.float64) for k in range(3)),
    ))
    # The load factor of the continuation is the top displacement (bc holds -1 there):
    # strain = load factor / height.
    amg_options = fe.AMGOptions(near_nullspace="rigid_body", smoother_omega=4.0 / 3.0,
                                smoother_withrho=True)
    krylov = fe.KrylovSolverOptions(solver="gmres", tol=args.krylov_tol, atol=0.0,
                                    maxiter=args.krylov_maxiter, restart=50)
    arc_options = fe.ArcLengthOptions(tol=args.tol, max_iter=args.max_iter)
    bc0 = bc.replace_vals(0.0 * bc.bc_vals)
    if not custom:
        ts = fe.TracedStructure.from_problem(problem)
        if args.solver == "direct":
            linear, preconditioner = fe.DirectSolverOptions(), None
        else:
            # GMRES (the tangent is indefinite past the peak) with smoothed-aggregation AMG
            # (rigid-body near-null-space), rebuilt from the tangent of every iteration.
            # With periodic sides the hierarchy is built on the nodal unknowns only and the
            # three macroscopic strains are eliminated exactly (feax.solvers.schur).
            linear = krylov
            preconditioner = fe.amg(problem, bc0, tp, amg_options, traced_structure=ts,
                                    projection=P)
            print(preconditioner)
        arc = fe.create_arclength_solver(problem, bc, P, linear, preconditioner,
                                         traced_structure=ts, options=arc_options)

        def full_res(u):
            return jax.flatten_util.ravel_pytree(
                get_res(problem, problem.unflatten_fn_sol_list(u), tp, ts))[0]
    else:
        from feax.experimental.arclength import amg_linearizer, arclength_solver
        residual = problem.residual_function()      # a pytree: passed into the jits
        # the exact tangent, assembled on the GPU on a pattern fixed once
        tangent = problem.tangent_assembler(bc, projection=P, verbose=True)
        if args.solver == "direct":
            # factorized by the direct solver (one analysis for the whole path)
            arc = arclength_solver(bc, P, residual, tangent=tangent.assemble,
                                   options=arc_options, problem=problem)
        else:
            # GMRES on it, preconditioned by AMG built from the element-wise tangent (the
            # smoothed one is too wide for a good coarsening; resin bulk scaled by
            # --pre-bulk); the macroscopic strains are eliminated exactly on the smoothed
            # tangent's own pattern
            element = smoothed(make_energy(args.material, bulk=args.pre_bulk)[0], "element")
            build = element.tangent_assembler(bc, projection=P, verbose=True)
            u0 = jnp.zeros(n_full)
            preconditioner = fe.amg_from_matrix(problem, bc0, build.assemble(u0, tp), amg_options,
                                                projection=P, operator=tangent.assemble(u0, tp))
            print(preconditioner)
            arc = arclength_solver(bc, P, residual, options=arc_options, problem=problem,
                                   linearize=amg_linearizer(tangent.assemble, preconditioner, krylov,
                                                            build=build.assemble, log=True,
                                                            right=args.krylov_right,
                                                            elimination=args.elimination))

        def full_res(u):
            return residual(u, tp)

    @jax.jit
    def _top_force(res, tp_, u):
        return jnp.sum(res(u, tp_)[top_rows])  # the reaction on the pushed face

    # made once (a new Partial would recompile): with custom the residual's
    # arrays are leaves, arguments of the compiled function
    force_res = residual if custom else jax.tree_util.Partial(lambda u, tp_: full_res(u))

    def top_force(u):
        return _top_force(force_res, tp, u)

    stress_fn = jax.jit(jax.vmap(jax.grad(psi)))  # first Piola-Kirchhoff
    energy_fn = jax.jit(jax.vmap(psi))
    g_fn = jax.jit(jax.vmap(gamma_eq))
    fibre_axis = np.asarray(direction, np.float64)       # zero in the matrix

    def sym6(t):
        """Symmetric tensors (n, 3, 3) as (n, 6) in XDMF order: xx, xy, xz, yy, yz, zz."""
        return np.stack([t[:, 0, 0], t[:, 0, 1], t[:, 0, 2], t[:, 1, 1], t[:, 1, 2], t[:, 2, 2]], 1)

    def fields(u_flat):
        """Point and cell fields of a state, for the XDMF series and the VTU files."""
        disp = np.asarray(u_flat).reshape(-1, 3)
        # TET10: the cell fields are those of the linear field through the corner nodes
        grad, _ = cell_gradients(points, cells[:, :4], disp)
        if smoothing:   # the mean smoothed gradient of each element
            grad = np.asarray(problem.cell_gradients(jnp.asarray(u_flat)))
        g = jnp.asarray(grad)
        F = grad + np.eye(3)
        J = np.linalg.det(F)
        pk1 = np.array(stress_fn(g, *tp.volume_vars))
        energy = np.array(energy_fn(g, *tp.volume_vars))
        if nodal:   # the resin's volumetric part, from the mean nodal tr E of each element
            resin_ids = np.flatnonzero(material == 0)
            th = np.asarray(problem.nodal_volumetric_strain(jnp.asarray(u_flat)))[
                cells[resin_ids]].mean(1)
            pk1[resin_ids] += kappa * th[:, None, None] * F[resin_ids]
            energy[resin_ids] += 0.5 * kappa * th ** 2
        sigma = np.einsum("cij,ckj->cik", pk1, F) / J[:, None, None]
        s_dev = sigma - np.trace(sigma, axis1=1, axis2=2)[:, None, None] * np.eye(3) / 3
        strain = 0.5 * (np.einsum("cki,ckj->cij", F, F) - np.eye(3))
        a = np.einsum("cij,cj->ci", F, fibre_axis)                 # the fibre axis, deformed
        a_norm = np.linalg.norm(a, axis=1)
        is_fibre = a_norm > 0.0
        a_unit = np.where(is_fibre[:, None], a / np.maximum(a_norm, 1e-300)[:, None], 0.0)
        cos = np.clip(np.einsum("ci,ci->c", a_unit, fibre_axis), -1.0, 1.0)
        return [("displacement", disp)], [
            ("stress", sym6(sigma)),                               # Cauchy [MPa]
            ("von_mises", np.sqrt(1.5 * np.einsum("cij,cij->c", s_dev, s_dev))),
            ("pressure", -np.trace(sigma, axis1=1, axis2=2) / 3.0),
            ("strain", sym6(strain)),                              # Green-Lagrange
            ("gamma_eq", np.where(material == 0, np.asarray(g_fn(g)), 0.0)),   # resin
            ("energy_density", energy),
            ("volume_ratio", J),
            ("fibre_direction", a_unit),
            ("fibre_rotation_deg", np.where(is_fibre, np.degrees(np.arccos(cos)), 0.0)),
            ("material", material),
        ]

    def save_step(xdmf, step, u_flat):
        point_infos, cell_infos = fields(u_flat)
        if args.xdmf == "displacement":
            cell_infos = None
        xdmf.write_iteration(step, point_infos=point_infos, cell_infos=cell_infos)

    stem = (args.mesh.stem + ("" if periodic else "_free")     # separate outputs per --sides
            + ("_shear" if shear else "")                          # and per --load
            + ("" if args.solver == "direct" else "_amg")           # and per --solver
            + ("_nodal" if nodal else "")                          # and per --volumetric
            + ("" if not smoothing else "_" + args.smoothing)       # and per --smoothing
            + ("" if Path(args.material).resolve() == DEFAULT_MATERIAL.resolve()
               else "_" + Path(args.material).stem))                 # and per --material
    out_csv = args.mesh.with_name(stem + "_nonlinear.csv")
    history = [(0.0, 0.0, 0) + ((0.0,) if shear else ())]
    state = arc.init()
    # The arc length weighs the load factor by |dx/dlam| of the first step, so a step
    # ds moves a linear response by ds / (sqrt(2) |dx/dlam|) in load factor: set the
    # steps from the strain increments asked for once that scale is known.
    probe = arc.step(tp, state, 1e-9 * height)
    per_strain = np.sqrt(2.0) * probe.psi * height
    ds, ds_max, ds_min = (per_strain * v for v in (args.step, args.max_step, args.min_step))
    peak, u_peak = 0.0, None
    t_start = time.perf_counter()
    print(f"{'gamma' if shear else 'strain':>10} {'tau[MPa]' if shear else 'stress[MPa]':>12} "
          f"{'iter':>5} {'step':>9} {'time[s]':>8}" + (f" {'gamma_core':>10}" if shear else ""))
    # The history is written as it grows, and Ctrl-C ends the run cleanly: the fields
    # of the peak and of the last state are still written. The displacement of every
    # step goes into one XDMF time series; its time is the step number, the row of the
    # CSV (the strain is not monotonic, so it cannot be the time axis).
    out_xdmf = args.mesh.with_name(stem + "_steps.xdmf")
    with out_csv.open("w", newline="") as csv_file, fe.XDMFWriter(mesh, out_xdmf) as xdmf:
        writer = csv.writer(csv_file)
        writer.writerow(["step", "gamma", "tau_MPa", "corrector_iterations", "gamma_core"] if shear
                        else ["step", "strain", "stress_MPa", "corrector_iterations"])
        writer.writerow((0, *history[0]))
        save_step(xdmf, 0, np.zeros(n_full))
        try:
            for _ in range(args.max_steps):
                new = arc.step(tp, state, ds)
                if not new.converged:
                    ds *= 0.5
                    print(f"{'':>10} {'':>12} {'cut':>5} {ds / per_strain:9.2e}")
                    if ds < ds_min:
                        print("the step cannot be cut further")
                        break
                    continue
                state = new
                strain = state.lam / height
                stress = load_sign * float(top_force(state.u)) / area
                history.append((strain, stress, state.iterations)
                               + ((core_gamma(state.u),) if shear else ()))
                writer.writerow((len(history) - 1, *history[-1]))
                csv_file.flush()
                save_step(xdmf, len(history) - 1, state.u)
                print(f"{strain:10.5f} {stress:12.2f} {state.iterations:5d} {ds / per_strain:9.2e} "
                      f"{time.perf_counter() - t_start:8.0f}"
                      + (f" {history[-1][3]:10.5f}" if shear else ""), flush=True)
                if stress > peak:
                    peak, u_peak = stress, np.asarray(state.u)
                elif stress < args.drop * peak:
                    print(f"load down to {stress / peak:.0%} of the peak")
                    break
                if strain >= args.max_strain:
                    break
                if state.iterations <= 4:
                    ds = min(1.5 * ds, ds_max)
                elif state.iterations >= 8:
                    ds *= 0.5
        except KeyboardInterrupt:
            print("interrupted")
    u = np.asarray(state.u)

    i_peak = int(np.argmax([h[1] for h in history]))
    print(f"\npeak {history[i_peak][1]:.1f} MPa at strain {history[i_peak][0]:.5f}")
    print(f"wrote {out_csv}")
    print(f"wrote {out_xdmf} ({len(history)} steps)")

    for label, state in (("peak", u_peak), ("last", u)):
        if state is None:
            continue
        point_infos, cell_infos = fields(state)
        path = args.mesh.with_name(f"{stem}_{label}.vtu")
        fe.utils.save_sol(mesh, str(path), point_infos=point_infos, cell_infos=cell_infos)
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
