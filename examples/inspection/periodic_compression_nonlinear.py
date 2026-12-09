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

The run stops at the first of: the applied strain reaching ``--max-strain`` (default
0.02), the load falling to ``--drop`` of its peak (default 0.5), and ``--max-steps`` steps
(default 400). Ctrl-C ends it early and still writes the results. The strain is not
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
    fiber:     {E_f: {value: ...}}

``shear_law`` is the ply's Ramberg-Osgood shear law, taken as the resin's scaled
iso-stress (``G12 = s G_m``, ``K -> K/s``), so the resin's law is ``G_m``, ``tau_y``,
``K s``, ``n``. ``E_f`` is the fibre's axial modulus; its transverse constants are not in
the file and are set below.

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

# Fibre constants not in the material file [MPa]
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
    """``(G, nu, tau_y, K, n, E_f)``: the neat resin's shear law and the fibre's axial
    modulus, from the material file ``path`` (entries ``{value: ..., unit: ...}``)."""
    with open(path) as f:
        mat = yaml.safe_load(f)

    def value(section, key):
        return float(mat[section][key]["value"])

    nu_m = value("matrix", "nu_m")
    g_m = value("matrix", "E_m") / (2.0 * (1.0 + nu_m))
    s = value("shear_law", "G12") / g_m
    return (g_m, nu_m, value("shear_law", "tau_y"), value("shear_law", "K") * s,
            value("shear_law", "n"), value("fiber", "E_f"))


def make_energy(path):
    """The strain energy density ``psi(F - I, material, dx, dy, dz)`` of either phase."""
    G, nu, ty, K, n, e1_f = resin_law(path)
    kappa = 2.0 * G * (1.0 + nu) / (3.0 * (1.0 - 2.0 * nu))
    c_fibre = jnp.asarray(_stiffness_ti(e1_f, E2_F, G12_F, NU12_F, NU23_F))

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
        psi_m = 0.5 * kappa * tr * tr + shear_energy(g_eq)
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
            f"fibre E1 {e1_f:.4g} MPa")
    return psi, gamma_eq, info


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("mesh", type=Path, help="periodic mesh .npz (TET4)")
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
    parser.add_argument("--max-strain", type=float, default=0.02,
                        help="stop when the applied strain reaches this value")
    parser.add_argument("--max-steps", type=int, default=400)
    parser.add_argument("--drop", type=float, default=0.5,
                        help="stop when the load falls to this fraction of the peak")
    parser.add_argument("--tol", type=float, default=1e-6,
                        help="corrector: |reduced residual| relative to the reduced load")
    parser.add_argument("--max-iter", type=int, default=12, help="corrector iterations")
    parser.add_argument("--solver", choices=("direct", "amg"), default="direct",
                        help="linear solver of the tangent: sparse direct (LDLT), or GMRES "
                             "with smoothed-aggregation AMG rebuilt at every iteration")
    parser.add_argument("--krylov-tol", type=float, default=1e-8,
                        help="relative tolerance of the GMRES solves (--solver amg)")
    args = parser.parse_args()

    if not args.material.is_file():
        raise SystemExit(f"material file not found: {args.material} (see --material)")
    with np.load(args.mesh) as data:
        periodic = args.sides == "periodic"
        if str(data["ele_type"]) != "TET4" or (periodic and "periodic" not in data.files):
            raise SystemExit("this example needs a TET4 mesh, periodic unless --sides free")
        points = np.asarray(data["points"], np.float64)
        cells, material, direction = data["cells"], data["material"], data["direction"]
        master, slave, axis = data["periodic"].T if periodic else np.zeros((3, 0), int)
    psi, gamma_eq, info = make_energy(args.material)
    print(info)
    z = points[:, 2]
    z0, z1 = float(z.min()), float(z.max())
    height = z1 - z0
    tol = 1e-6 * height

    n_full = 3 * len(points)
    on_bottom = np.isclose(z, z0, atol=tol)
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
        candidates = np.flatnonzero(on_bottom)
    pin = points[candidates[np.argmin(np.linalg.norm(points[candidates, :2] - centre, axis=1))]]
    # Without periodicity the rotation about z is free as well: hold the y of a second
    # bottom node, the one farthest from the pin along x.
    bottom = np.flatnonzero(on_bottom)
    pin_y = points[bottom[np.argmax(np.abs(points[bottom, 0] - pin[0]))]]
    print(f"{len(points)} nodes, {len(cells)} elements; {n_full} -> {P.shape[1]} unknowns "
          f"({args.sides} sides)")

    class Solid(fe.Problem):
        def get_energy_density(self):
            return psi

    mesh = fe.Mesh(points, cells, "TET4")
    problem = Solid(mesh, vec=3, dim=3, ele_type="TET4", location_fns=[])
    bc = fe.DirichletBCConfig([
        fe.DirichletBCSpec(location=lambda p: jnp.isclose(p[2], z0, atol=tol),
                           component="z", value=0.0),
        fe.DirichletBCSpec(location=lambda p: jnp.isclose(p[2], z1, atol=tol),
                           component="z", value=-1.0),  # times the load factor
        fe.DirichletBCSpec(location=lambda p: jnp.all(jnp.isclose(p, pin, atol=tol)),
                           component="x", value=0.0),
        fe.DirichletBCSpec(location=lambda p: jnp.all(jnp.isclose(p, pin, atol=tol)),
                           component="y", value=0.0),
    ] + ([] if periodic else [
        fe.DirichletBCSpec(location=lambda p: jnp.all(jnp.isclose(p, pin_y, atol=tol)),
                           component="y", value=0.0),
    ])).create_bc(problem)
    top_rows = np.flatnonzero((np.arange(n_full) % 3 == 2) & np.isclose(z.repeat(3), z1, atol=tol))

    tp = fe.TracedParams(volume_vars=(
        jnp.asarray(material, jnp.float64),
        *(jnp.asarray(direction[:, k], jnp.float64) for k in range(3)),
    ))
    ts = fe.TracedStructure.from_problem(problem)
    # The load factor of the continuation is the top displacement (bc holds -1 there):
    # strain = load factor / height.
    if args.solver == "direct":
        linear, preconditioner = fe.DirectSolverOptions(), None
    else:
        # GMRES (the tangent is indefinite past the peak) with smoothed-aggregation AMG
        # (rigid-body near-null-space), rebuilt from the tangent of every iteration. With
        # periodic sides the hierarchy is built on the nodal unknowns only and the three
        # macroscopic strains are eliminated exactly (feax.solvers.schur).
        linear = fe.KrylovSolverOptions(solver="gmres", tol=args.krylov_tol, atol=0.0,
                                        maxiter=2000, restart=50)
        preconditioner = fe.amg(
            problem, bc.replace_vals(0.0 * bc.bc_vals), tp,
            fe.AMGOptions(near_nullspace="rigid_body", smoother_omega=4.0 / 3.0,
                          smoother_withrho=True),
            traced_structure=ts, projection=P)
        print(preconditioner)
    arc = fe.create_arclength_solver(
        problem, bc, P, linear, preconditioner, traced_structure=ts,
        options=fe.ArcLengthOptions(tol=args.tol, max_iter=args.max_iter),
    )

    @jax.jit
    def top_force(u):
        r = jax.flatten_util.ravel_pytree(
            get_res(problem, problem.unflatten_fn_sol_list(u), tp, ts))[0]
        return jnp.sum(r[top_rows])  # the reaction on the pushed face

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
        grad, _ = cell_gradients(points, cells, disp)
        g = jnp.asarray(grad)
        F = grad + np.eye(3)
        J = np.linalg.det(F)
        sigma = np.einsum("cij,ckj->cik", np.asarray(stress_fn(g, *tp.volume_vars)), F) / J[:, None, None]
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
            ("energy_density", np.asarray(energy_fn(g, *tp.volume_vars))),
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
            + ("" if args.solver == "direct" else "_amg"))          # and per --solver
    out_csv = args.mesh.with_name(stem + "_nonlinear.csv")
    history = [(0.0, 0.0, 0)]
    state = arc.init()
    # The arc length weighs the load factor by |dx/dlam| of the first step, so a step
    # ds moves a linear response by ds / (sqrt(2) |dx/dlam|) in load factor: set the
    # steps from the strain increments asked for once that scale is known.
    probe = arc.step(tp, state, 1e-9 * height)
    per_strain = np.sqrt(2.0) * probe.psi * height
    ds, ds_max, ds_min = (per_strain * v for v in (args.step, args.max_step, args.min_step))
    peak, u_peak = 0.0, None
    t_start = time.perf_counter()
    print(f"{'strain':>10} {'stress[MPa]':>12} {'iter':>5} {'step':>9} {'time[s]':>8}")
    # The history is written as it grows, and Ctrl-C ends the run cleanly: the fields
    # of the peak and of the last state are still written. The displacement of every
    # step goes into one XDMF time series; its time is the step number, the row of the
    # CSV (the strain is not monotonic, so it cannot be the time axis).
    out_xdmf = args.mesh.with_name(stem + "_steps.xdmf")
    with out_csv.open("w", newline="") as csv_file, fe.XDMFWriter(mesh, out_xdmf) as xdmf:
        writer = csv.writer(csv_file)
        writer.writerow(["step", "strain", "stress_MPa", "corrector_iterations"])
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
                stress = -float(top_force(state.u)) / area
                history.append((strain, stress, state.iterations))
                writer.writerow((len(history) - 1, *history[-1]))
                csv_file.flush()
                save_step(xdmf, len(history) - 1, state.u)
                print(f"{strain:10.5f} {stress:12.2f} {state.iterations:5d} {ds / per_strain:9.2e} "
                      f"{time.perf_counter() - t_start:8.0f}", flush=True)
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
