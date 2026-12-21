"""Compression of a periodic UD fibre mesh with the Melro damage-plasticity resin, FEAX.

The companion of ``periodic_compression_nonlinear.py`` with the resin modelled by the
elasto-plastic damage law of Melro et al. (IJSS 50, 2013; ``feax.experimental.cdm``)
instead of a deformation-theory energy, so plastic strain and damage are *history*:
the state of every integration point (plastic strain, equivalent plastic strain,
damage threshold, damage) is frozen inside a load step and committed after it.

* **periodic sides with free macroscopic strain**, the compression along z between
  frictionless platens, the pin against rigid translation, the arc-length continuation
  and its step control: as in ``periodic_compression_nonlinear.py`` (``--sides free``
  drops the periodicity there too);
* **finite deformation**: total Lagrangian; the resin law is driven with a finite-strain
  measure (``--kinematics``: Green-Lagrange by default, logarithmic or small), the
  fibres are transversely isotropic Saint Venant-Kirchhoff in the fibre frame;
* **the resin**: paraboloidal (pressure-dependent) plasticity with non-associative flow,
  the tensile and compressive hardening curves, then isotropic damage activated on the
  effective stress at the strengths ``X_t``, ``X_c``, with Bazant's crack band: the
  parameter ``A`` of every element is set from the fracture toughness ``G_Ic`` and the
  element size, so the energy a failing element dissipates is ``G_Ic`` per unit area
  whatever the mesh. The fibre-matrix interface is perfectly bonded (no cohesive
  surface, unlike Varandas et al.);
* **edge-based smoothed strain (ES-FEM)** on the linear tetrahedra against their
  bending stiffness (``--smoothing edge-phase``: domains split at the fibre-resin
  interface), with the resin state carried on the pieces of the smoothing domains
  (``feax.experimental.smoothed_strain``); ``--smoothing none`` is the plain TET4. The
  nodal volumetric strain of the companion script needs an energy with a separable
  volumetric part and is not available with this resin.

The tangent is not symmetric (non-associative flow, damage), so the linear solver is
GMRES with AMG rebuilt at every iteration (``--solver amg``, with the macroscopic
strains eliminated exactly) or a sparse LU (``--solver direct``: cuDSS on a GPU).

::

    python examples/inspection/periodic_compression_cdm.py mesh.npz --material resin.yml

Writes, next to the mesh (stem suffixes as the companion: ``_free``, ``_amg``,
``_<smoothing>``, ``_<material>``, plus ``_cdm``),

* ``<stem>_nonlinear.csv``: step, strain, nominal stress, corrector iterations, and of
  the resin: the largest damage, the fraction of the resin volume that has started to
  damage, the mean equivalent plastic strain;
* ``<stem>_steps.xdmf`` (+ ``.h5``): every step for ParaView. Per node: displacement.
  Per element: Cauchy stress (xx xy xz yy yz zz), von Mises stress, pressure,
  Green-Lagrange strain, equivalent plastic strain and damage of the resin (the largest
  over the pieces of the element), volume ratio, the deformed fibre direction and its
  rotation in degrees, the material;
* ``<stem>_peak.vtu`` / ``<stem>_last.vtu``: the same fields at the peak and at the end.

Inputs: the mesh ``.npz`` of the companion script. The material ``.yml`` (default
``materials/AS4_epoxy_Varandas2020.yml``: Varandas et al., IJSS 203, 2020, Tables 1-2
and Fig. 5) holds ``{value: ...}`` entries in MPa and N/mm:

.. code-block:: yaml

    matrix: {E_m, nu_m, nu_p, X_t, X_c, G_Ic,
             hardening_tension: {eps_p: [...], sigma: [...]},
             hardening_compression: {eps_p: [...], sigma: [...]}}
    fiber:  {E_f, E_f2, G_f12, nu_f12, nu_f23}

``--no-damage`` runs the plasticity alone.

Every converged step also overwrites ``<stem>_checkpoint.npz`` (the dofs, the load
factor, the last increment, the step length and the resin state): ``--resume`` continues
from it, appending to the CSV and writing a new XDMF series ``<stem>_steps_r<k>.xdmf``
(the peak files then cover the resumed part only).
"""

from __future__ import annotations

import argparse
import csv
import faulthandler
import signal
import sys
import time
from pathlib import Path

import feax as fe
import jax
import jax.numpy as jnp
import numpy as np
import yaml
from feax.experimental import cdm
from feax.experimental.arclength import amg_linearizer, arclength_solver
from feax.experimental.smoothed_strain import (
    SmoothedStrainProblem, SmoothingOptions, tet_geometry)
from feax.flat import pbc
from feax.solvers.continuation import ArcLengthState

sys.path.insert(0, str(Path(__file__).resolve().parent))
from periodic_compression_nonlinear import _VOIGT, _frame, _stiffness_ti  # noqa: E402

DEFAULT_MATERIAL = Path(__file__).with_name("materials") / "AS4_epoxy_Varandas2020.yml"


def load_material(path, damage=True):
    """``(resin, G_Ic, c_fibre, info)``: the Melro law of the resin, its fracture
    toughness, the fibre's 6x6 Voigt stiffness and a line of text."""
    with open(path) as f:
        mat = yaml.safe_load(f)

    def value(section, key):
        return float(mat[section][key]["value"])

    m = mat["matrix"]
    ht, hc = m["hardening_tension"], m["hardening_compression"]
    sigma_t = cdm.tabulated_hardening(ht["eps_p"], ht["sigma"])
    sigma_c = cdm.tabulated_hardening(hc["eps_p"], hc["sigma"])
    resin = cdm.melro_epoxy(value("matrix", "E_m"), value("matrix", "nu_m"), value("matrix", "nu_p"),
                            value("matrix", "X_t"), value("matrix", "X_c"), sigma_t, sigma_c)
    if not damage:
        resin = cdm.DamagePlasticity(resin.elastic, resin.plasticity, None)
    fibre = tuple(value("fiber", k) for k in ("E_f", "E_f2", "G_f12", "nu_f12", "nu_f23"))
    c_fibre = jnp.asarray(_stiffness_ti(*fibre))
    info = (f"resin E {value('matrix', 'E_m'):.4g} MPa, nu {value('matrix', 'nu_m'):.3g}, "
            f"nu_p {value('matrix', 'nu_p'):.3g}, X_t {value('matrix', 'X_t'):.4g}, "
            f"X_c {value('matrix', 'X_c'):.4g} MPa, G_Ic {value('matrix', 'G_Ic'):.3g} N/mm, "
            f"sigma_t {ht['sigma'][0]:.3g} -> {ht['sigma'][-1]:.3g}, "
            f"sigma_c {hc['sigma'][0]:.3g} -> {hc['sigma'][-1]:.3g} MPa"
            + ("" if damage else " (no damage)")
            + f"; fibre E1 {fibre[0]:.4g}, E2 {fibre[1]:.4g}, G12 {fibre[2]:.4g} MPa, "
            f"nu12 {fibre[3]:.3g}, nu23 {fibre[4]:.3g}")
    return resin, value("matrix", "G_Ic"), c_fibre, info


class Composite(SmoothedStrainProblem):
    """Fibres (transversely isotropic Saint Venant-Kirchhoff, ``P = F S``) and resin
    (the Melro law driven with the finite-strain measure ``kinematics``), one law per
    phase so the resin's return mapping is never evaluated on fibre pieces. Volume
    variables: ``(state, A, phase, dx, dy, dz)`` with ``state`` per piece and the rest
    per cell."""

    def custom_init(self, options, resin, c_fibre, kinematics):
        super().custom_init(options)
        self.resin, self.c_fibre, self.kinematics = resin, c_fibre, kinematics

    def get_tensor_map(self):
        """One law per phase (0: resin, 1: fibre), each evaluated on its own pieces."""
        resin, c_fibre, kin = self.resin, self.c_fibre, self.kinematics
        eye = jnp.eye(3)

        def resin_stress(h, state, A, phase, dx, dy, dz):
            return cdm.first_piola_kirchhoff(h, lambda e: resin.stress(e, state, A), kin)

        def fibre_stress(h, state, A, phase, dx, dy, dz):
            F = h + eye
            E = 0.5 * (F.T @ F - eye)
            q = _frame(dx, dy, dz)
            el = q @ E @ q.T
            ev = jnp.array([el[i, j] * (1.0 if i == j else 2.0) for i, j in _VOIGT])
            sv = c_fibre @ ev
            S_local = jnp.zeros((3, 3))
            for n, (i, j) in enumerate(_VOIGT):
                S_local = S_local.at[i, j].set(sv[n]).at[j, i].set(sv[n])
            return F @ (q.T @ S_local @ q)

        return {0: resin_stress, 1: fibre_stress}


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("mesh", type=Path, help="periodic mesh .npz (TET4)")
    parser.add_argument("--material", type=Path, default=DEFAULT_MATERIAL,
                        help="material file (.yml)")
    parser.add_argument("--sides", choices=("periodic", "free"), default="periodic")
    parser.add_argument("--kinematics", choices=cdm.KINEMATICS, default="green_lagrange",
                        help="strain measure the resin law is driven with")
    parser.add_argument("--smoothing", choices=("none", "edge", "edge-phase"), default="edge-phase",
                        help="edge-based smoothed strain (ES-FEM); none: plain TET4")
    parser.add_argument("--no-damage", action="store_true", help="plasticity alone")
    parser.add_argument("--xdmf", choices=("all", "displacement"), default="all")
    parser.add_argument("--step", type=float, default=1e-3,
                        help="first step, as the strain increment of a linear response")
    parser.add_argument("--max-step", type=float, default=2e-3)
    parser.add_argument("--min-step", type=float, default=1e-6)
    parser.add_argument("--max-strain", type=float, default=0.02)
    parser.add_argument("--max-steps", type=int, default=400)
    parser.add_argument("--drop", type=float, default=0.85,
                        help="stop when the load falls below this fraction of the peak")
    parser.add_argument("--tol", type=float, default=1e-5)
    parser.add_argument("--max-iter", type=int, default=12)
    parser.add_argument("--solver", choices=("amg", "direct"), default="amg",
                        help="GMRES with AMG rebuilt at every iteration, or a sparse LU "
                             "(cuDSS on a GPU; the tangent is not symmetric)")
    parser.add_argument("--krylov-tol", type=float, default=1e-6)
    parser.add_argument("--krylov-maxiter", type=int, default=2000)
    parser.add_argument("--krylov-restart", type=int, default=50,
                        help="GMRES restart length (Krylov vectors kept; maxiter counts restarts)")
    parser.add_argument("--elimination", choices=("exact", "cycle"), default="exact",
                        help="macroscopic strains: eliminated exactly by inner GMRES solves, or "
                             "by one AMG cycle inside the preconditioner (robust near the peak)")
    parser.add_argument("--verbose", action="store_true",
                        help="print the corrector residual of every arc-length iteration")
    parser.add_argument("--resume", action="store_true",
                        help="continue from <stem>_checkpoint.npz (same mesh, material and options)")
    args = parser.parse_args()
    faulthandler.register(signal.SIGUSR1, all_threads=True)   # kill -USR1 <pid>: stacks to stderr
    smoothing = args.smoothing != "none"

    if not args.material.is_file():
        raise SystemExit(f"material file not found: {args.material}")
    with np.load(args.mesh) as data:
        periodic = args.sides == "periodic"
        ele_type = str(data["ele_type"])
        if ele_type != "TET4" or (periodic and "periodic" not in data.files):
            raise SystemExit("this example needs a TET4 mesh, periodic unless --sides free")
        points = np.asarray(data["points"], np.float64)
        cells, material, direction = data["cells"], data["material"], data["direction"]
        master, slave, axis = data["periodic"].T if periodic else np.zeros((3, 0), int)
        ends = (np.asarray(data["bottom"]), np.asarray(data["top"])) if "bottom" in data.files else None
    resin, G_Ic, c_fibre, info = load_material(args.material, damage=not args.no_damage)
    print(info + f"; {args.kinematics} strain; {args.smoothing} smoothed strain")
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
        paired = np.zeros(len(points), bool)
        paired[np.concatenate([master, slave])] = True
        candidates = np.flatnonzero(on_bottom & ~paired)
    else:
        P = pbc.prolongation_matrix_from_node_pairs(points, master, slave)
        area = np.prod(points[:, :2].max(0) - points[:, :2].min(0))
        candidates = np.flatnonzero(on_bottom)
    bottom = np.flatnonzero(on_bottom)
    print(f"{len(points)} nodes, {len(cells)} elements; {n_full} -> {P.shape[1]} unknowns "
          f"({args.sides} sides)")

    mesh = fe.Mesh(points, cells, ele_type)
    pin_node = int(candidates[np.argmin(np.linalg.norm(points[candidates, :2] - centre, axis=1))])
    pin_y_node = int(bottom[np.argmax(np.abs(points[bottom, 0] - points[pin_node, 0]))])
    options = SmoothingOptions(mode=args.smoothing if smoothing else "element",
                               phase=np.asarray(material))
    problem = Composite(mesh=mesh, vec=3, dim=3, ele_type=ele_type, location_fns=[],
                        additional_info=(options, resin, c_fibre, args.kinematics))
    bc = fe.DirichletBC.from_specs(problem, [
        fe.DirichletBCSpec(nodes=on_bottom, component="z", value=0.0),
        fe.DirichletBCSpec(nodes=on_top, component="z", value=-1.0),   # times the load factor
        fe.DirichletBCSpec(nodes=[pin_node], component="x", value=0.0),
        fe.DirichletBCSpec(nodes=[pin_node], component="y", value=0.0),
    ] + ([] if periodic else [fe.DirichletBCSpec(nodes=[pin_y_node], component="y", value=0.0)]))
    top_rows = np.flatnonzero((np.arange(n_full) % 3 == 2) & on_top.repeat(3))

    # -- the resin state on the pieces, the crack band parameter per element ---------
    n_pieces = problem.n_pieces
    pe = np.asarray(problem.piece_elements)
    vol, _ = tet_geometry(points, cells)
    le = vol ** (1.0 / 3.0)
    is_resin = material == 0
    if resin.damage is not None:
        A = np.asarray(cdm.crack_band_parameter(resin.damage, resin.elastic, G_Ic, le[is_resin]))
        A_cell = np.zeros(len(cells))
        A_cell[is_resin] = A
        limit = cdm.snap_back_length(resin.elastic, resin.damage.activation.X_t, G_Ic)
        print(f"crack band: resin element size {le[is_resin].min():.2e} - {le[is_resin].max():.2e} "
              f"(median {np.median(le[is_resin]):.2e}) mm, snap-back limit {float(limit):.3g} mm; "
              f"A {A.min():.3g} - {A.max():.3g}")
    else:
        A_cell = np.zeros(len(cells))
    state0 = jnp.broadcast_to(resin.initial_state(), (n_pieces, resin.n_state))
    tp = fe.TracedParams(volume_vars=(
        state0, jnp.asarray(A_cell),
        jnp.asarray(material, jnp.float64),
        *(jnp.asarray(direction[:, k], jnp.float64) for k in range(3)),
    ))
    kin = args.kinematics
    resin_piece = jnp.asarray(is_resin[pe])
    names = resin.state_names()
    i_ep, i_d = names.index("ep_eq"), (names.index("d") if resin.damage is not None else None)

    @jax.jit
    def commit(u, tp_):
        """The state at the converged ``u`` (the start of the next step)."""
        state, A_, phase = tp_.volume_vars[:3]
        eps = jax.vmap(lambda h: cdm.strain_measure(h, kin))(problem.piece_gradients(u))
        _, new = jax.vmap(resin.update)(eps, state, A_[pe])
        new = jnp.where(resin_piece[:, None], new, state)      # fibres keep their zero state
        return tp_.replace_volume_var(0, new)

    w_piece = np.asarray(problem.piece_weights)
    v_resin = float(w_piece[is_resin[pe]].sum())

    def resin_stats(tp_):
        st = np.asarray(tp_.volume_vars[0])
        sel = is_resin[pe]
        ep = float(np.sum(w_piece[sel] * st[sel, i_ep]) / v_resin)
        if i_d is None:
            return 0.0, 0.0, ep
        d = st[sel, i_d]
        return float(d.max()), float(w_piece[sel][d > 0].sum() / v_resin), ep

    # -- the solver ---------------------------------------------------------------
    residual = problem.residual_function()
    tangent = problem.tangent_assembler(bc, projection=P, verbose=True)
    arc_options = fe.ArcLengthOptions(tol=args.tol, max_iter=args.max_iter, verbose=args.verbose)
    bc0 = bc.replace_vals(0.0 * bc.bc_vals)
    if args.solver == "direct":
        on_gpu = jax.devices()[0].platform == "gpu"
        direct = (fe.DirectSolverOptions(solver="cudss", cudss_options=fe.CUDSSOptions(
            matrix_type="GENERAL", matrix_view="FULL")) if on_gpu
            else fe.DirectSolverOptions(solver="umfpack"))
        arc = arclength_solver(bc, P, residual, tangent=tangent.assemble, options=arc_options,
                               problem=problem, solver_options=direct)
    else:
        amg_options = fe.AMGOptions(near_nullspace="rigid_body", smoother_omega=4.0 / 3.0,
                                    smoother_withrho=True)
        krylov = fe.KrylovSolverOptions(solver="gmres", tol=args.krylov_tol, atol=0.0,
                                        maxiter=args.krylov_maxiter, restart=args.krylov_restart)
        u0 = jnp.zeros(n_full)
        K0 = tangent.assemble(u0, tp)
        preconditioner = fe.amg_from_matrix(problem, bc0, K0, amg_options, projection=P, operator=K0)
        print(preconditioner)
        arc = arclength_solver(bc, P, residual, options=arc_options, problem=problem,
                               linearize=amg_linearizer(tangent.assemble, preconditioner, krylov,
                                                        log=True, elimination=args.elimination))

    @jax.jit
    def top_force(res, tp_, u):
        return jnp.sum(res(u, tp_)[top_rows])

    # -- fields ---------------------------------------------------------------------
    fibre_axis = np.asarray(direction, np.float64)

    @jax.jit
    def cell_fields(u, tp_):
        """Cauchy stress and Green-Lagrange strain per element (from the mean smoothed
        gradient and the volume-weighted mean piece stress), the resin state maxima."""
        grad = problem.cell_gradients(u)
        Pp = problem.piece_stresses(u, tp_)
        w = jnp.asarray(w_piece)
        P_cell = jax.ops.segment_sum(w[:, None, None] * Pp, jnp.asarray(pe), num_segments=len(cells))
        P_cell = P_cell / jax.ops.segment_sum(w, jnp.asarray(pe), num_segments=len(cells))[:, None, None]
        F = grad + jnp.eye(3)
        J = jnp.linalg.det(F)
        sigma = jnp.einsum("cij,ckj->cik", P_cell, F) / J[:, None, None]
        strain = 0.5 * (jnp.einsum("cki,ckj->cij", F, F) - jnp.eye(3))
        st = tp_.volume_vars[0]
        ep = jax.ops.segment_max(st[:, i_ep], jnp.asarray(pe), num_segments=len(cells))
        d = (jax.ops.segment_max(st[:, i_d], jnp.asarray(pe), num_segments=len(cells))
             if i_d is not None else jnp.zeros(len(cells)))
        return sigma, strain, F, J, ep, d

    def sym6(t):
        return np.stack([t[:, 0, 0], t[:, 0, 1], t[:, 0, 2], t[:, 1, 1], t[:, 1, 2], t[:, 2, 2]], 1)

    def fields(u_flat, tp_):
        disp = np.asarray(u_flat).reshape(-1, 3)
        sigma, strain, F, J, ep, d = (np.asarray(x) for x in cell_fields(jnp.asarray(u_flat), tp_))
        s_dev = sigma - np.trace(sigma, axis1=1, axis2=2)[:, None, None] * np.eye(3) / 3
        a = np.einsum("cij,cj->ci", F, fibre_axis)
        a_norm = np.linalg.norm(a, axis=1)
        is_fibre = a_norm > 0.0
        a_unit = np.where(is_fibre[:, None], a / np.maximum(a_norm, 1e-300)[:, None], 0.0)
        cos = np.clip(np.einsum("ci,ci->c", a_unit, fibre_axis), -1.0, 1.0)
        return [("displacement", disp)], [
            ("stress", sym6(sigma)),
            ("von_mises", np.sqrt(1.5 * np.einsum("cij,cij->c", s_dev, s_dev))),
            ("pressure", -np.trace(sigma, axis1=1, axis2=2) / 3.0),
            ("strain", sym6(strain)),
            ("ep_eq", np.where(is_resin, ep, 0.0)),
            ("damage", np.where(is_resin, d, 0.0)),
            ("volume_ratio", J),
            ("fibre_direction", a_unit),
            ("fibre_rotation_deg", np.where(is_fibre, np.degrees(np.arccos(cos)), 0.0)),
            ("material", material),
        ]

    def save_step(xdmf, step, u_flat, tp_):
        point_infos, cell_infos = fields(u_flat, tp_)
        if args.xdmf == "displacement":
            cell_infos = None
        xdmf.write_iteration(step, point_infos=point_infos, cell_infos=cell_infos)

    stem = (args.mesh.stem + ("" if periodic else "_free") + "_cdm"
            + ("" if args.solver == "amg" else "_direct")
            + ("" if not smoothing else "_" + args.smoothing)
            + ("" if args.kinematics == "green_lagrange" else "_" + args.kinematics)
            + ("_nodamage" if args.no_damage else "")
            + ("" if Path(args.material).resolve() == DEFAULT_MATERIAL.resolve()
               else "_" + Path(args.material).stem))
    out_csv = args.mesh.with_name(stem + "_nonlinear.csv")
    out_xdmf = args.mesh.with_name(stem + "_steps.xdmf")
    out_ckpt = args.mesh.with_name(stem + "_checkpoint.npz")
    history = [(0.0, 0.0, 0, 0.0, 0.0, 0.0)]
    peak, u_peak, tp_peak = 0.0, None, None
    if args.resume:
        if not out_ckpt.is_file():
            raise SystemExit(f"no checkpoint to resume from: {out_ckpt}")
        with np.load(out_ckpt) as ck:
            state = ArcLengthState(u=ck["u"], lam=float(ck["lam"]), dx=ck["dx"],
                                   dlam=float(ck["dlam"]), psi=float(ck["psi"]))
            tp = tp.replace_volume_var(0, jnp.asarray(ck["resin_state"]))
            per_strain, ds, peak = float(ck["per_strain"]), float(ck["ds"]), float(ck["peak"])
            step0 = int(ck["step"])
        with out_csv.open() as f:
            rows = list(csv.reader(f))[1:step0 + 2]
        history = [tuple(float(x) if i != 2 else int(x) for i, x in enumerate(r[1:])) for r in rows]
        k = 1
        while any(args.mesh.with_name(f"{stem}_steps_r{k}{ext}").exists() for ext in (".xdmf", ".h5")):
            k += 1                      # the .xdmf is written at close: an interrupted run leaves only the .h5
        out_xdmf = args.mesh.with_name(f"{stem}_steps_r{k}.xdmf")
        print(f"resumed at step {step0}: strain {history[-1][0]:.5f}, stress {history[-1][1]:.2f} MPa, "
              f"peak so far {peak:.2f} MPa; new series {out_xdmf.name}")
    else:
        state = arc.init()
        probe = arc.step(tp, state, 1e-9 * height)
        per_strain = np.sqrt(2.0) * probe.psi * height
        ds = per_strain * args.step
    ds_max, ds_min = (per_strain * v for v in (args.max_step, args.min_step))
    ds = min(ds, ds_max)

    def save_checkpoint(state, tp_, ds):
        tmp = out_ckpt.with_suffix(".tmp.npz")
        np.savez(tmp, u=np.asarray(state.u), lam=state.lam, dx=np.asarray(state.dx),
                 dlam=state.dlam, psi=state.psi, ds=ds, per_strain=per_strain, peak=peak,
                 step=len(history) - 1, resin_state=np.asarray(tp_.volume_vars[0]))
        tmp.replace(out_ckpt)

    t_start = time.perf_counter()
    print(f"{'strain':>10} {'stress[MPa]':>12} {'iter':>5} {'step':>9} {'time[s]':>8} "
          f"{'d_max':>6} {'damaged':>8} {'ep_eq':>8}")
    with out_csv.open("a" if args.resume else "w", newline="") as csv_file, \
            fe.XDMFWriter(mesh, out_xdmf) as xdmf:
        writer = csv.writer(csv_file)
        if not args.resume:
            writer.writerow(["step", "strain", "stress_MPa", "corrector_iterations",
                             "resin_d_max", "resin_damaged_fraction", "resin_ep_eq_mean"])
            writer.writerow((0, *history[0]))
            save_step(xdmf, 0, np.zeros(n_full), tp)
        try:
            for _ in range(args.max_steps):
                new = arc.step(tp, state, ds)
                if new.converged and new.lam < state.lam:
                    # the path doubled back at a damage kink: retry with a forward predictor
                    # (no previous increment -> positive load-factor direction)
                    print(f"{'':>10} {'':>12} {'back':>5} {ds / per_strain:9.2e}  retrying forward")
                    new = arc.step(tp, state._replace(dx=None, dlam=0.0), ds)
                    if new.converged and new.lam < state.lam:
                        new = new._replace(converged=False)
                if not new.converged:
                    ds *= 0.5
                    print(f"{'':>10} {'':>12} {'cut':>5} {ds / per_strain:9.2e}")
                    if ds < ds_min:
                        print("the step cannot be cut further")
                        break
                    continue
                state = new
                strain = state.lam / height
                stress = -float(top_force(residual, tp, state.u)) / area
                tp = commit(state.u, tp)                      # the state of this step
                d_max, damaged, ep_mean = resin_stats(tp)
                history.append((strain, stress, state.iterations, d_max, damaged, ep_mean))
                writer.writerow((len(history) - 1, *history[-1]))
                csv_file.flush()
                save_step(xdmf, len(history) - 1, state.u, tp)
                print(f"{strain:10.5f} {stress:12.2f} {state.iterations:5d} {ds / per_strain:9.2e} "
                      f"{time.perf_counter() - t_start:8.0f} {d_max:6.3f} {damaged:8.4f} {ep_mean:8.5f}",
                      flush=True)
                if stress > peak:
                    peak, u_peak, tp_peak = stress, np.asarray(state.u), tp
                save_checkpoint(state, tp, ds)
                if stress < args.drop * peak:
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
    for label, (uu, tpp) in (("peak", (u_peak, tp_peak)), ("last", (u, tp))):
        if uu is None:
            continue
        point_infos, cell_infos = fields(uu, tpp)
        path = args.mesh.with_name(f"{stem}_{label}.vtu")
        fe.utils.save_sol(mesh, str(path), point_infos=point_infos, cell_infos=cell_infos)
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
