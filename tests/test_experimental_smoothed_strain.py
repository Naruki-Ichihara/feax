"""feax.experimental.smoothed_strain: edge-based smoothed strain and nodal volumetric
strain on linear tetrahedra, with the exact assembled tangent."""

import jax
import jax.numpy as jnp
import numpy as onp
import pytest

import feax as fe
from feax.experimental.smoothed_strain import (
    SmoothedStrainProblem, SmoothingOptions, smoothed_strain_problem)
from feax.flat import pbc

jax.config.update("jax_enable_x64", True)

MU, LAM = 1.0, 2.0


def kuhn_box(nx, ny, nz, lx, ly, lz):
    xs, ys, zs = (onp.linspace(0, l, n + 1) for n, l in ((nx, lx), (ny, ly), (nz, lz)))
    X, Y, Z = onp.meshgrid(xs, ys, zs, indexing="ij")
    pts = onp.stack([X.ravel(), Y.ravel(), Z.ravel()], 1)
    idx = lambda i, j, k: (i * (ny + 1) + j) * (nz + 1) + k
    tets = []
    for i in range(nx):
        for j in range(ny):
            for k in range(nz):
                v = [idx(i + a, j + b, k + c) for a in (0, 1) for b in (0, 1) for c in (0, 1)]
                for a, ab in ((1, 3), (1, 5), (2, 3), (2, 6), (4, 5), (4, 6)):
                    tets.append([v[0], v[a], v[ab], v[7]])
    t = onp.array(tets)
    d = pts[t[:, 1:]] - pts[t[:, :1]]
    neg = onp.linalg.det(d) < 0
    t[neg] = t[neg][:, [0, 2, 1, 3]]
    return pts, t


class SVK(SmoothedStrainProblem):
    """St Venant–Kirchhoff with a cell stiffness scale; ``vol`` drops the volumetric
    part (for the phases whose volumetric energy is nodal)."""

    def get_energy_density(self):
        def psi(h, scale, vol):
            F = h + jnp.eye(3)
            E = 0.5 * (F.T @ F - jnp.eye(3))
            tr = jnp.trace(E)
            dev = E - tr / 3.0 * jnp.eye(3)
            return scale * (MU * jnp.sum(dev * dev) + 0.5 * vol * (LAM + 2 * MU / 3) * tr ** 2)
        return psi


@pytest.fixture(scope="module")
def box():
    pts, cells = kuhn_box(3, 3, 3, 1.0, 1.0, 1.2)
    cen = pts[cells].mean(1)
    phase = (onp.hypot(cen[:, 0] - 0.5, cen[:, 1] - 0.5) < 0.3).astype(onp.int64)
    return pts, cells, phase


def make(box, mode, nodal):
    pts, cells, phase = box
    opts = SmoothingOptions(mode=mode, phase=phase, nodal_phases=(0,) if nodal else (),
                            nodal_bulk=LAM + 2 * MU / 3)
    problem = smoothed_strain_problem(SVK, fe.Mesh(pts, cells, "TET4"), opts)
    scale = jnp.asarray(onp.where(phase == 1, 20.0, 1.0))
    vol = jnp.asarray(onp.where((phase == 0) & nodal, 0.0, 1.0))
    return problem, fe.TracedParams(volume_vars=(scale, vol))


@pytest.mark.parametrize("mode", ["element", "edge", "edge-phase"])
def test_affine_field_is_reproduced(box, mode):
    """A linear displacement has the same gradient in every domain: smoothing is exact
    for it, and the energy is the element energy."""
    pts = box[0]
    problem, tp = make(box, mode, False)
    G = onp.array([[0.01, 0.02, -0.01], [0.0, -0.02, 0.03], [0.015, 0.0, 0.01]])
    u = jnp.asarray((pts @ G.T).ravel())
    H = onp.asarray(problem.domain_gradients(u))
    assert onp.allclose(H, G[None], atol=1e-13)
    assert onp.allclose(onp.asarray(problem.cell_gradients(u)), G[None], atol=1e-13)
    ref = make(box, "element", False)[0].energy(u, tp)
    assert onp.isclose(float(problem.energy(u, tp)), float(ref), rtol=1e-12)


def test_parent_assembly_structure_is_skipped(box):
    problem, _ = make(box, "edge", False)
    for name in ("I", "J", "csr_indptr", "csr_full_slot"):
        assert not hasattr(problem, name)


@pytest.mark.parametrize("nodal", [False, True])
@pytest.mark.parametrize("mode", ["element", "edge", "edge-phase"])
def test_tangent_is_the_hessian(box, mode, nodal):
    """The assembled tangent is the Hessian of the energy (dense check), symmetric."""
    problem, tp = make(box, mode, nodal)
    n = 3 * len(box[0])
    u = jnp.asarray(0.02 * onp.random.default_rng(0).standard_normal(n))
    K = problem.tangent_assembler().assemble(u, tp)
    Kd = onp.asarray(K.todense())
    ref = onp.asarray(jax.hessian(problem.energy)(u, tp))
    scale = abs(ref).max()
    assert onp.allclose(Kd, ref, atol=1e-11 * scale)
    assert onp.allclose(Kd, Kd.T, atol=1e-12 * scale)
    # residual = gradient of the energy, and ANP couples beyond the element patch
    r = problem.residual(u, tp)
    v = jnp.asarray(onp.random.default_rng(1).standard_normal(n))
    jvp = jax.jvp(lambda x: problem.residual(x, tp), (u,), (v,))[1]
    assert onp.allclose(onp.asarray(K @ v), onp.asarray(jvp), atol=1e-11 * scale)
    assert r.shape == (n,)


def test_projected_tangent_with_dirichlet_rows(box):
    """With periodic pairs, macroscopic strains and Dirichlet rows: PᵀK_bcP."""
    pts, cells, phase = box
    problem, tp = make(box, "edge-phase", True)
    pairs = []
    for ax in (0, 1):
        for s in onp.flatnonzero(onp.isclose(pts[:, ax], 1.0)):
            t = pts[s].copy()
            t[ax] = 0.0
            pairs.append((onp.flatnonzero(onp.all(onp.isclose(pts, t), 1))[0], s))
    pairs = onp.array(pairs)
    P = pbc.prolongation_matrix_from_node_pairs(pts, pairs[:, 0], pairs[:, 1],
                                                macro_strain=[(0, 0), (1, 1), (0, 1)])
    bot = onp.flatnonzero(onp.isclose(pts[:, 2], 0.0))
    top = onp.flatnonzero(onp.isclose(pts[:, 2], 1.2))
    specs = [fe.DirichletBCSpec(location=lambda p: jnp.isclose(p[2], 0.0), component=2, value=0.0),
             fe.DirichletBCSpec(location=lambda p: jnp.isclose(p[2], 1.2), component=2, value=-0.01)]
    bc = fe.DirichletBC.from_specs(problem, specs)
    rows = onp.asarray(bc.bc_rows)
    assert set(rows) == set(3 * bot + 2) | set(3 * top + 2)

    n = 3 * len(pts)
    u = jnp.asarray(0.02 * onp.random.default_rng(2).standard_normal(n))
    Kfull = onp.array(jax.hessian(problem.energy)(u, tp))
    Kfull[rows, :] = 0.0
    Kfull[:, rows] = 0.0
    Kfull[rows, rows] = 1.0
    Pd = onp.asarray(P.todense())
    ref = Pd.T @ Kfull @ Pd

    tan = problem.tangent_assembler(bc, projection=P)
    K = jax.jit(tan.assemble)(u, tp)
    assert K.shape == ref.shape
    assert onp.allclose(onp.asarray(K.todense()), ref, atol=1e-11 * abs(ref).max())
    full = problem.tangent_assembler(bc).assemble(u, tp)
    assert onp.allclose(onp.asarray(full.todense()), Kfull, atol=1e-11 * abs(Kfull).max())


def test_edge_smoothing_softens_bending():
    """A cantilever of few elements through the thickness: ES-FEM bends more than the
    locking TET4 (closer to beam theory)."""
    pts, cells = kuhn_box(12, 2, 2, 6.0, 1.0, 1.0)
    mesh = fe.Mesh(pts, cells, "TET4")

    class Lin(SmoothedStrainProblem):
        def get_energy_density(self):
            def psi(h):
                e = 0.5 * (h + h.T)
                return MU * jnp.sum(e * e) + 0.5 * LAM * jnp.trace(e) ** 2
            return psi

    clamp = onp.flatnonzero(onp.isclose(pts[:, 0], 0.0))
    tip = onp.flatnonzero(onp.isclose(pts[:, 0], 6.0))
    rows = onp.sort(onp.concatenate([3 * clamp + c for c in range(3)]))
    f = onp.zeros(3 * len(pts))
    f[3 * tip + 2] = -1.0 / len(tip)
    defl = {}
    for mode in ("element", "edge"):
        problem = smoothed_strain_problem(Lin, mesh, SmoothingOptions(mode=mode))
        K = onp.asarray(problem.tangent_assembler().assemble(jnp.zeros(3 * len(pts))).todense())
        free = onp.setdiff1d(onp.arange(3 * len(pts)), rows)
        x = onp.linalg.solve(K[onp.ix_(free, free)], f[free])
        u = onp.zeros(3 * len(pts))
        u[free] = x
        defl[mode] = -u[3 * tip + 2].mean()
    assert defl["edge"] > 1.3 * defl["element"]


def test_verify_tangent(box):
    """feax.asd.verify_tangent accepts the assembled tangent (full, and reduced
    with Dirichlet rows) and flags a wrong one."""
    from feax.asd import verify_tangent
    pts = box[0]
    problem, tp = make(box, "edge-phase", True)
    u = jnp.asarray(0.02 * onp.random.default_rng(5).standard_normal(3 * len(pts)))
    res = lambda x: problem.residual(x, tp)
    K = problem.tangent_assembler().assemble(u, tp)
    out = verify_tangent(K, res, u)
    assert out["ok"] and out["symmetry_error"] < 1e-12

    specs = [fe.DirichletBCSpec(nodes=onp.flatnonzero(onp.isclose(pts[:, 2], 0.0)), component="all")]
    bc = fe.DirichletBC.from_specs(problem, specs)
    pairs = []
    for s in onp.flatnonzero(onp.isclose(pts[:, 0], 1.0)):
        t = pts[s].copy()
        t[0] = 0.0
        pairs.append((onp.flatnonzero(onp.all(onp.isclose(pts, t), 1))[0], s))
    pairs = onp.array(pairs)
    P = pbc.prolongation_matrix_from_node_pairs(pts, pairs[:, 0], pairs[:, 1], macro_strain=[(0, 0)])
    Kr = problem.tangent_assembler(bc, projection=P).assemble(u, tp)
    assert verify_tangent(Kr, res, u, projection=P, bc=bc)["ok"]

    wrong = type(K)(K.data * 1.001, K.indptr, K.indices, K.shape)
    assert not verify_tangent(wrong, res, u)["ok"]


# ============================================================================
# Stress laws (tensor maps) and per-piece volume variables
# ============================================================================

class SVKStress(SmoothedStrainProblem):
    """The same law given as a stress map ``P = dpsi/dH`` instead of an energy."""

    def get_tensor_map(self):
        return jax.grad(SVK.get_energy_density(None))


@pytest.mark.parametrize("mode", ["element", "edge-phase"])
def test_stress_law_matches_the_energy_law(box, mode):
    """A stress map that is the derivative of the energy gives the same residual
    and tangent as the energy (the tangent then comes from dP/dH, not a Hessian)."""
    pts, cells, phase = box
    opts = SmoothingOptions(mode=mode, phase=phase)
    mesh = fe.Mesh(pts, cells, "TET4")
    energy = smoothed_strain_problem(SVK, mesh, opts)
    stress = smoothed_strain_problem(SVKStress, mesh, opts)
    tp = fe.TracedParams(volume_vars=(jnp.asarray(onp.where(phase == 1, 20.0, 1.0)),
                                      jnp.ones(len(cells))))
    n = 3 * len(pts)
    u = jnp.asarray(0.02 * onp.random.default_rng(0).standard_normal(n))
    r_e, r_s = energy.residual(u, tp), stress.residual(u, tp)
    scale = float(jnp.max(jnp.abs(r_e)))
    assert onp.allclose(onp.asarray(r_s), onp.asarray(r_e), atol=1e-12 * scale)
    K_e = onp.asarray(energy.tangent_assembler().assemble(u, tp).todense())
    K_s = onp.asarray(stress.tangent_assembler().assemble(u, tp).todense())
    assert onp.allclose(K_s, K_e, atol=1e-12 * abs(K_e).max())
    P = stress.piece_stresses(u, tp)
    assert P.shape == (stress.n_pieces, 3, 3)
    assert onp.allclose(onp.asarray(P), onp.asarray(energy.piece_stresses(u, tp)))


def test_per_piece_volume_variables_and_nonsymmetric_tangent(box):
    """A volume variable per piece (a history variable of a stress law) is taken on
    the pieces: the residual is the gradient of the energy summed over the pieces with
    their own values, and the tangent is the derivative of the residual. A law that is
    not a gradient gives a non-symmetric tangent, assembled as dP/dH."""
    pts, cells, phase = box
    opts = SmoothingOptions(mode="edge", phase=phase)
    mesh = fe.Mesh(pts, cells, "TET4")
    problem = smoothed_strain_problem(SVKStress, mesh, opts)
    n_p = problem.n_pieces
    assert n_p == 6 * len(cells)
    assert onp.array_equal(onp.asarray(problem.piece_elements), onp.repeat(onp.arange(len(cells)), 6))
    rng = onp.random.default_rng(3)
    scale = jnp.asarray(rng.uniform(1.0, 5.0, n_p))              # per piece
    tp = fe.TracedParams(volume_vars=(scale, jnp.ones(len(cells))))   # mixed with per cell
    n = 3 * len(pts)
    u = jnp.asarray(0.02 * rng.standard_normal(n))
    psi = SVK.get_energy_density(None)
    w = jnp.asarray(problem.piece_weights)

    def energy(x):
        H = problem.piece_gradients(x)
        return jnp.sum(w * jax.vmap(psi)(H, scale, jnp.ones(n_p)))

    r = problem.residual(u, tp)
    ref = jax.grad(energy)(u)
    assert onp.allclose(onp.asarray(r), onp.asarray(ref), atol=1e-12 * float(jnp.max(jnp.abs(ref))))
    K = onp.asarray(problem.tangent_assembler().assemble(u, tp).todense())
    Kref = onp.asarray(jax.jacfwd(lambda x: problem.residual(x, tp))(u))
    assert onp.allclose(K, Kref, atol=1e-11 * abs(Kref).max())

    class Skew(SmoothedStrainProblem):
        def get_tensor_map(self):
            def stress(h, scale, vol):
                F = h + jnp.eye(3)
                return scale * MU * (F - jnp.linalg.inv(F).T) + 0.3 * MU * (h - h.T) @ h
            return stress

    skew = smoothed_strain_problem(Skew, mesh, opts)
    K = onp.asarray(skew.tangent_assembler().assemble(u, tp).todense())
    Kref = onp.asarray(jax.jacfwd(lambda x: skew.residual(x, tp))(u))
    assert onp.allclose(K, Kref, atol=1e-11 * abs(Kref).max())
    assert abs(K - K.T).max() > 1e-3 * abs(K).max()


def test_nodal_volumetric_strain_needs_an_energy(box):
    pts, cells, phase = box
    opts = SmoothingOptions(mode="edge-phase", phase=phase, nodal_phases=(0,), nodal_bulk=1.0)
    problem = smoothed_strain_problem(SVKStress, fe.Mesh(pts, cells, "TET4"), opts)
    with pytest.raises(ValueError, match="energy"):
        problem.residual(jnp.zeros(3 * len(pts)))


def test_a_law_per_phase_matches_the_selecting_law(box):
    """``get_tensor_map`` as ``{phase: law}`` evaluates each law on its own pieces only
    and gives the residual, tangent and piece stresses of the one law that selects by
    phase (energies too)."""
    pts, cells, phase = box
    opts = SmoothingOptions(mode="edge-phase", phase=phase)
    mesh = fe.Mesh(pts, cells, "TET4")
    psi = SVK.get_energy_density(None)

    class Selecting(SmoothedStrainProblem):
        def get_tensor_map(self):
            def stress(h, scale, vol, ph):
                return jnp.where(ph > 0.5, 3.0 * jax.grad(psi)(h, scale, vol), jax.grad(psi)(h, scale, vol))
            return stress

    class PerPhase(SmoothedStrainProblem):
        def get_tensor_map(self):
            return {0: lambda h, scale, vol, ph: jax.grad(psi)(h, scale, vol),
                    1: lambda h, scale, vol, ph: 3.0 * jax.grad(psi)(h, scale, vol)}

    class PerPhaseEnergy(SmoothedStrainProblem):
        def get_energy_density(self):
            return {0: lambda h, scale, vol, ph: psi(h, scale, vol),
                    1: lambda h, scale, vol, ph: 3.0 * psi(h, scale, vol)}

    tp = fe.TracedParams(volume_vars=(jnp.asarray(onp.where(phase == 1, 20.0, 1.0)),
                                      jnp.ones(len(cells)), jnp.asarray(phase, float)))
    n = 3 * len(pts)
    u = jnp.asarray(0.02 * onp.random.default_rng(4).standard_normal(n))
    ref = smoothed_strain_problem(Selecting, mesh, opts)
    r_ref = onp.asarray(ref.residual(u, tp))
    K_ref = onp.asarray(ref.tangent_assembler().assemble(u, tp).todense())
    P_ref = onp.asarray(ref.piece_stresses(u, tp))
    for cls in (PerPhase, PerPhaseEnergy):
        problem = smoothed_strain_problem(cls, mesh, opts)
        assert onp.allclose(onp.asarray(problem.residual(u, tp)), r_ref, atol=1e-12 * abs(r_ref).max())
        K = onp.asarray(problem.tangent_assembler().assemble(u, tp).todense())
        assert onp.allclose(K, K_ref, atol=1e-12 * abs(K_ref).max())
        assert onp.allclose(onp.asarray(problem.piece_stresses(u, tp)), P_ref, atol=1e-12 * abs(P_ref).max())
    with pytest.raises(ValueError, match="phase"):
        smoothed_strain_problem(PerPhase, mesh, SmoothingOptions(mode="edge")).residual(u, tp)
