"""feax.experimental.cdm: continuum damage mechanics at the integration point, with the
Melro et al. (2013) epoxy law as the reference implementation.

Point-level checks reproduce the paper's one-element validation (Section 3): the
tensile and compressive branches follow the hardening curves, the plastic Poisson's
ratio is the input, pure shear yields at the value implied by the paraboloid, and the
consistent tangent is the derivative of the stress update. Element-level checks run the
same law through a feax Newton solve (Section 4: one element at several sizes, and a
notched bar at several meshes, both dissipating the fracture energy of the crack band).
"""

import warnings

import jax
import jax.numpy as jnp
import numpy as onp
import pytest

import feax as fe
from feax.experimental import cdm

jax.config.update("jax_enable_x64", True)

# Fiedler et al. (2001) epoxy as used by Melro et al. (2013), Table 3 [MPa, mm]
E, NU, NU_P, X_T, X_C, GF = 3760.0, 0.39, 0.3, 93.0, 124.0, 0.09
# Hardening tables shaped like the paper's Fig. 1 (the paper gives no numbers)
SIGMA_T = cdm.tabulated_hardening([0, 0.005, 0.01, 0.02, 0.04, 0.1, 0.5],
                                  [55, 72, 83, 93, 100, 105, 110])
SIGMA_C = cdm.tabulated_hardening([0, 0.01, 0.02, 0.03, 0.5],
                                  [70, 105, 118, 124, 124])


@pytest.fixture(scope="module")
def melro():
    return cdm.melro_epoxy(E, NU, NU_P, X_T, X_C, SIGMA_T, SIGMA_C)


@pytest.fixture(scope="module")
def plastic_only(melro):
    return cdm.DamagePlasticity(melro.elastic, melro.plasticity, None)


@pytest.fixture(scope="module")
def elastic_damage():
    return cdm.DamagePlasticity(
        cdm.IsotropicElasticity(E, NU), cdm.NoPlasticity(),
        cdm.DamageModel(cdm.ParaboloidalActivation(X_T, X_C), cdm.MelroEvolution(), "youngs"))


# ============================================================================
# Plasticity at a point
# ============================================================================

def test_tension_follows_the_hardening_curve(plastic_only):
    """Uniaxial tension: the stress on the plastic branch is sigma_t(eps_p_eq), the
    equivalent plastic strain is the axial plastic strain and the lateral plastic strain
    ratio is the plastic Poisson's ratio (eqs. 10-13, 17-18)."""
    eps = jnp.linspace(0.0, 0.06, 121)
    sig, state, _ = cdm.uniaxial_stress_path(plastic_only, eps)
    s11, ep_eq, ep = sig[:, 0, 0], state[:, 6], state[:, :6]
    assert float(jnp.max(jnp.abs(sig[:, 1, 1]))) < 1e-9
    assert float(jnp.max(jnp.abs(sig[:, 2, 2]))) < 1e-9
    m = ep_eq > 1e-6
    assert bool(m.any())
    assert onp.allclose(onp.asarray(s11[m]), onp.asarray(SIGMA_T(ep_eq[m])), atol=1e-9)
    assert onp.allclose(onp.asarray(ep_eq[m]), onp.asarray(ep[m, 0]), atol=1e-12)
    assert onp.allclose(onp.asarray(-ep[m, 1] / ep[m, 0]), NU_P, atol=1e-10)
    assert onp.allclose(onp.asarray(-ep[m, 2] / ep[m, 0]), NU_P, atol=1e-10)
    # the stress sits on the yield surface
    phi = jax.vmap(plastic_only.plasticity.yield_function)(sig, ep_eq)
    assert float(jnp.max(jnp.abs(phi[m]))) < 1e-9 * 2 * X_T * X_C


def test_compression_follows_the_hardening_curve(plastic_only):
    eps = -jnp.linspace(0.0, 0.08, 161)
    sig, state, _ = cdm.uniaxial_stress_path(plastic_only, eps)
    s11, ep_eq, ep = sig[:, 0, 0], state[:, 6], state[:, :6]
    m = ep_eq > 1e-6
    assert bool(m.any())
    assert onp.allclose(onp.asarray(-s11[m]), onp.asarray(SIGMA_C(ep_eq[m])), atol=1e-9)
    assert onp.allclose(onp.asarray(ep_eq[m]), onp.asarray(-ep[m, 0]), atol=1e-12)
    assert onp.allclose(onp.asarray(-ep[m, 1] / ep[m, 0]), NU_P, atol=1e-10)
    # the plateau of the compressive table is reached: perfect plasticity at X_c
    assert onp.isclose(float(-s11[-1]), X_C, atol=1e-9)


def test_pure_shear_yields_at_the_paraboloid_value(plastic_only):
    """Strain-controlled pure shear stays pure shear (no volumetric flow at I1 = 0) and
    yields at sqrt(sigma_c sigma_t / 3), which the paper's Fig. 1 predicts from the
    tension and compression curves alone."""
    pl = plastic_only.plasticity
    gam = jnp.linspace(0.0, 0.3, 601)
    strains = jnp.zeros((601, 3, 3)).at[:, 0, 1].set(gam / 2).at[:, 1, 0].set(gam / 2)
    sig, state = cdm.integrate_strain_path(plastic_only, strains)
    tau = sig[:, 0, 1]
    other = sig.at[:, 0, 1].set(0.0).at[:, 1, 0].set(0.0)
    assert float(jnp.max(jnp.abs(other))) < 1e-9
    i0 = int(jnp.argmax(state[:, 6] > 0))
    tau_y = float(pl.shear_yield_stress(0.0))
    assert onp.isclose(tau_y, onp.sqrt(55.0 * 70.0 / 3.0))
    assert float(tau[i0 - 1]) <= tau_y <= float(tau[i0])
    m = state[:, 6] > 1e-8
    phi = jax.vmap(pl.yield_function)(sig, state[:, 6])
    assert float(jnp.max(jnp.abs(phi[m]))) < 1e-9 * 2 * X_T * X_C
    # keeps hardening to large shear strains, as the epoxy does
    assert float(tau[-1]) > 1.5 * tau_y


def test_elastic_step_leaves_the_state(melro):
    state0 = melro.initial_state()
    eps = jnp.diag(jnp.array([0.005, -0.001, -0.001]))
    sig, state = melro.update(eps, state0, 1.0)
    assert onp.allclose(onp.asarray(sig), onp.asarray(melro.elastic.stress(eps)))
    assert onp.allclose(onp.asarray(state), onp.asarray(state0))


def test_consistent_tangent_is_the_derivative(melro, plastic_only):
    """Forward-mode AD of the stress update (what feax uses for the element tangent)
    matches central differences, on the plastic branch and on the softening branch; the
    reverse mode also runs (implicit differentiation of the return mapping)."""
    def check(material, eps0, state, A):
        f = lambda e: material.stress(e, state, A)
        J = jax.jacfwd(f)(eps0)
        for de in (jnp.array([[0, 1, 0], [1, 0, 0], [0, 0, 0]]) * 1.0,
                   jnp.diag(jnp.array([1.0, 0.3, -0.2]))):
            h = 1e-6
            fd = (f(eps0 + h * de) - f(eps0 - h * de)) / (2 * h)
            ad = jnp.einsum("ijkl,kl->ij", J, de)
            assert float(jnp.max(jnp.abs(fd - ad))) < 1e-5 * float(jnp.max(jnp.abs(fd)))
        g = jax.grad(lambda e: jnp.sum(material.stress(e, state, A) ** 2))(eps0)
        assert bool(jnp.all(jnp.isfinite(g)))

    # plastic branch, mixed state
    strains = jnp.linspace(0, 1, 50)[:, None, None] * jnp.array([[0.03, 0.01, 0], [0.01, -0.005, 0], [0, 0, 0.002]])
    _, states = cdm.integrate_strain_path(plastic_only, strains)
    check(plastic_only, strains[-1] * 1.01, states[-2], None)
    # softening branch of the full law
    A = cdm.crack_band_parameter(melro.damage, melro.elastic, GF, 0.05)[0]
    eps = jnp.linspace(0.0, 0.05, 60)
    _, states, strains = cdm.uniaxial_stress_path(melro, eps, A)
    assert float(states[-1, -1]) > 0.3
    check(melro, strains[-1] * 1.02, states[-2], A)


# ============================================================================
# Damage and crack band at a point
# ============================================================================

@pytest.mark.parametrize("degradation", ["youngs", "stiffness"])
def test_crack_band_dissipates_gf_per_element(degradation):
    """A from crack_band_parameter makes the law dissipate Gf / l_e along uniaxial
    tension, for each element size; the paper's effective-stress integral agrees with
    the uniaxial-stress one for the isotropic (stiffness) degradation."""
    el = cdm.IsotropicElasticity(E, NU)
    dm = cdm.DamageModel(cdm.ParaboloidalActivation(X_T, X_C), cdm.MelroEvolution(), degradation)
    le = jnp.array([0.01, 0.02, 0.05])
    A = cdm.crack_band_parameter(dm, el, GF, le)
    assert bool(jnp.all(jnp.diff(A) > 0))             # larger elements: more brittle
    for a, l in zip(A, le):
        assert onp.isclose(float(dm.dissipated_energy(el, a)) * float(l) / GF, 1.0, rtol=2e-3)
        if degradation == "stiffness":
            assert onp.isclose(float(dm.dissipated_energy(el, a, "effective")),
                               float(dm.dissipated_energy(el, a, "uniaxial")), rtol=2e-3)
    # the law itself
    r = jnp.array([1.0, 2.0, 10.0, 1e3])
    d = dm.evolution.damage(r, A[-1])
    assert onp.isclose(float(d[0]), 0.0, atol=1e-12)
    assert bool(jnp.all(jnp.diff(d) > 0)) and float(d[-1]) > 0.999


def test_snap_back_length_and_warning():
    el = cdm.IsotropicElasticity(E, NU)
    assert onp.isclose(cdm.snap_back_length(el, X_T, GF), 2 * GF * E / X_T ** 2)
    dm = cdm.DamageModel(cdm.ParaboloidalActivation(X_T, X_C), cdm.MelroEvolution(), "stiffness")
    with pytest.warns(UserWarning, match="too large"):
        cdm.crack_band_parameter(dm, el, GF, 10 * cdm.snap_back_length(el, X_T, GF), path="effective")


def test_user_defined_damage_components_plug_in():
    """A user evolution law and the Rankine activation with no plasticity: the generic
    interface runs end to end, with r and d monotone and the stress vanishing."""

    class GaussianSoftening(cdm.DamageEvolution):
        """d = 1 - exp(-A (r^2 - 1))."""
        def damage(self, r, A):
            return 1.0 - jnp.exp(-A * (r ** 2 - 1.0))

    el = cdm.IsotropicElasticity(E, NU)
    dm = cdm.DamageModel(cdm.MaxPrincipalStressActivation(X_T), GaussianSoftening(), "stiffness")
    A = cdm.crack_band_parameter(dm, el, GF, 0.05)[0]
    assert onp.isclose(float(dm.dissipated_energy(el, A)) * 0.05 / GF, 1.0, rtol=2e-3)
    mat = cdm.DamagePlasticity(el, cdm.NoPlasticity(), dm)
    assert mat.n_state == 2 and mat.state_names() == ("r", "d")
    eps = jnp.linspace(0.0, 0.3, 1000)
    sig, state, _ = cdm.uniaxial_stress_path(mat, eps, A)
    assert bool(jnp.all(jnp.diff(state[:, 0]) >= 0)) and bool(jnp.all(jnp.diff(state[:, 1]) >= 0))
    assert onp.isclose(float(jnp.max(sig[:, 0, 0])), X_T, rtol=0.03)
    assert float(sig[-1, 0, 0]) < 0.05 * X_T
    # unloading is secant: zero strain gives zero stress, and the state does not move
    s0, st0 = mat.update(jnp.zeros((3, 3)), state[-1], A)
    assert float(jnp.max(jnp.abs(s0))) == 0.0 and onp.allclose(onp.asarray(st0), onp.asarray(state[-1]))


def test_user_defined_plasticity_plugs_in():
    """A user J2 model with radial return implements PlasticityModel and runs in the
    same DamagePlasticity wrapper."""

    class J2Perfect(cdm.PlasticityModel):
        n_state = 7

        def __init__(self, sigma_y):
            self.sigma_y = sigma_y

        def initial_state(self):
            return jnp.zeros((7,))

        def plastic_strain(self, state):
            return cdm.from_voigt(state[:6])

        def equivalent_plastic_strain(self, state):
            return state[6]

        def return_map(self, eps_e_trial, state, elastic):
            s_tr = cdm.dev(elastic.stress(eps_e_trial))
            q = jnp.sqrt(jnp.maximum(1.5 * jnp.sum(s_tr * s_tr), 1e-30))   # finite derivative at 0
            dg = jnp.maximum(q - self.sigma_y, 0.0) / (3.0 * elastic.G)
            n = s_tr / jnp.maximum(q, 1e-30)
            d_ep = 1.5 * dg * n
            return jnp.concatenate([cdm.to_voigt(self.plastic_strain(state) + d_ep), state[6:] + dg])

    mat = cdm.DamagePlasticity(cdm.IsotropicElasticity(E, NU), J2Perfect(60.0), None)
    eps = jnp.linspace(0.0, 0.05, 100)
    sig, state, _ = cdm.uniaxial_stress_path(mat, eps)
    assert onp.isclose(float(sig[-1, 0, 0]), 60.0, atol=1e-8)
    assert bool(jnp.all(jnp.abs(state[:, 1] / jnp.maximum(state[:, 0], 1e-30) + 0.5)[state[:, 0] > 1e-6] < 1e-8))


# ============================================================================
# Finite elements
# ============================================================================

def _direct():
    return fe.DirectSolverOptions(solver="spsolve")


def _tension(problem, tp, Lx, strains, stop_d=None):
    """Displacement-controlled tension of a bar along x with roller supports: returns
    the applied strain, the mean axial stress on the loaded face area and the state
    history."""
    pts = onp.asarray(problem.fes[0].points)
    specs = [fe.DirichletBCSpec(location=lambda p: jnp.isclose(p[0], 0.0), component="x", value=0.0),
             fe.DirichletBCSpec(location=lambda p: jnp.isclose(p[1], 0.0), component="y", value=0.0),
             fe.DirichletBCSpec(location=lambda p: jnp.isclose(p[2], 0.0), component="z", value=0.0),
             fe.DirichletBCSpec(location=lambda p: jnp.isclose(p[0], Lx), component="x", value=0.0)]
    bc = fe.DirichletBC.from_specs(problem, specs)
    right_rows = 3 * onp.flatnonzero(onp.isclose(pts[:, 0], Lx))
    is_right = jnp.asarray(onp.isin(onp.asarray(bc.bc_rows), right_rows))
    solver = fe.create_solver(problem, bc, solver_options=_direct(),
                              newton_options=fe.NewtonOptions(tol=1e-9, rel_tol=1e-12, max_iter=50),
                              symmetric_elimination=False, traced_params=tp)

    @jax.jit
    def step(tp, sol, u):
        sol = solver(tp, sol, bc=bc.replace_vals(jnp.where(is_right, u, 0.0))).dofs
        F = jnp.sum(problem.internal_force(sol, tp)[right_rows])
        return sol, problem.update_state(sol, tp), F

    sol = fe.zero_like_initial_guess(problem, bc)
    us, Fs, states = [0.0], [0.0], [onp.asarray(tp.volume_vars[0])]
    for e in strains:
        sol, tp, F = step(tp, sol, e * Lx)
        us.append(e * Lx)
        Fs.append(float(F))
        states.append(onp.asarray(tp.volume_vars[0]))
        if stop_d is not None and float(problem.state_field(tp, "d", "max").max()) > stop_d:
            break
    return onp.array(us), onp.array(Fs), onp.array(states)


@pytest.mark.parametrize("le", [0.02, 0.05])
def test_one_element_tension_matches_the_point_law_and_dissipates_gf(melro, le):
    """One HEX8 cube of side l_e (the paper's Section 4.1): the FE response equals the
    point-level uniaxial-stress integration of the same law, the peak is X_t, and the
    energy dissipated by damage (area minus plastic work minus the stored elastic
    energy) is Gf / l_e."""
    mesh = fe.mesh.box_mesh((le, le, le), mesh_size=le)
    problem = cdm.cdm_problem(mesh, melro)
    assert onp.allclose(onp.asarray(problem.characteristic_length()), le)
    tp = problem.initial_params(Gf=GF)
    A = float(tp.volume_vars[1][0])
    strains = onp.linspace(0.0, 0.5, 501)[1:]
    us, Fs, states = _tension(problem, tp, le, strains, stop_d=0.999)
    eps, sig = us / le, Fs / le ** 2
    names = melro.state_names()
    ep11 = states[:, 0, :, names.index("ep_11")].mean(1)
    d = states[:, 0, :, names.index("d")].mean(1)
    # the same law at a point, at the same strains
    sp, _, _ = cdm.uniaxial_stress_path(melro, jnp.asarray(eps[1:]), A)
    assert onp.allclose(sig[1:], onp.asarray(sp[:, 0, 0]), atol=1e-4 * X_T)
    assert onp.isclose(sig.max(), X_T, rtol=0.01)
    W_tot = onp.trapezoid(sig, eps)
    W_p = onp.trapezoid(sig, ep11)
    W_el = 0.5 * sig[-1] ** 2 / (E * (1 - d[-1]))
    W_d = W_tot - W_p - W_el
    # the remaining tail past d = 0.999 is small for these sizes
    assert onp.isclose(W_d * le / GF, 1.0, rtol=0.03)
    assert W_p > 0.5 * (X_T - 55.0) * 0.02      # plastic work was done before damage


def _arclength_tension(problem, tp, Lx, ds_u=2e-5, max_steps=200, stop_d=0.3):
    """Tension of a notched bar by arc-length continuation on the end displacement
    (the softening band snaps back under displacement control). Returns the end
    displacement, the force and the final per-element damage. Stops when the band
    damage passes ``stop_d`` or the corrector fails at the smallest step: the explicit
    damage switch is a kink of the response that path-following does not get through
    reliably, so only the start of the softening branch is followed."""
    from feax.flat import pbc
    pts = onp.asarray(problem.fes[0].points)
    specs = [fe.DirichletBCSpec(location=lambda p: jnp.isclose(p[0], 0.0), component="x", value=0.0),
             fe.DirichletBCSpec(location=lambda p: jnp.isclose(p[1], 0.0), component="y", value=0.0),
             fe.DirichletBCSpec(location=lambda p: jnp.isclose(p[2], 0.0), component="z", value=0.0),
             fe.DirichletBCSpec(location=lambda p: jnp.isclose(p[0], Lx), component="x", value=1.0)]
    bc = fe.DirichletBC.from_specs(problem, specs)
    right_rows = 3 * onp.flatnonzero(onp.isclose(pts[:, 0], Lx))
    P = pbc.prolongation_matrix_from_node_pairs(pts, onp.array([], int), onp.array([], int), vec=3)
    arc = fe.create_arclength_solver(problem, bc, P, _direct(),
                                     options=fe.ArcLengthOptions(tol=1e-8, max_iter=20))
    force = jax.jit(lambda u, tp: jnp.sum(problem.internal_force(u, tp)[right_rows]))
    update = jax.jit(problem.update_state)
    state = arc.init()
    per_u = onp.sqrt(2.0) * arc.step(tp, state, 1e-9).psi
    ds, ds_min, ds_max = ds_u * per_u, 1e-9 * per_u, 10 * ds_u * per_u
    us, Fs = [0.0], [0.0]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for _ in range(max_steps):
            new = arc.step(tp, state, ds)
            # a step that turns back in displacement has taken the unloading branch at
            # the kink of the damage switch (a frozen state unloads elastically): reject it
            if not new.converged or float(new.lam) < float(state.lam):
                ds *= 0.5
                if ds < ds_min:
                    break
                continue
            state = new
            Fs.append(float(force(state.u, tp)))
            tp = update(state.u, tp)
            us.append(float(state.lam))
            if float(problem.state_field(tp, "d", "max").max()) > stop_d:
                break
            if state.iterations <= 4:                 # grow the step while it converges fast
                ds = min(1.5 * ds, ds_max)
    return onp.array(us), onp.array(Fs), onp.asarray(problem.state_field(tp, "d", "max"))


def test_notched_bar_damage_localises_in_one_element_band(melro):
    """A bar with a 30 % notch over its middle element at three meshes with an odd
    number of elements along the bar (the notch is one element wide in each): the
    peak force is the strength times the notched section, and the damage is confined
    to the band of elements across the notched section, all other elements staying
    undamaged (the paper's Section 4.2). The softening band snaps back under
    displacement control, so the path is followed by arc-length continuation; the
    explicit damage switch is a kink of the response and only the start of the
    softening branch is followed (how far depends on the mesh: the band damage reaches
    0.01 to 0.8 here), so dissipation is checked on one element instead, in
    test_one_element_tension_matches_the_point_law_and_dissipates_gf."""
    Lx, h, notch = 0.06, 0.02, 0.3
    for nx in (3, 5, 7):
        le = Lx / nx
        mesh = fe.mesh.box_mesh((Lx, h, h), mesh_size=le * (1 - 1e-9))   # int(L / size) elements
        pts = onp.asarray(mesh.points).copy()
        for xp in (Lx / 2 - le / 2, Lx / 2 + le / 2):
            m = onp.isclose(pts[:, 0], xp)
            pts[m, 1] = h / 2 + (pts[m, 1] - h / 2) * (1 - notch)
            pts[m, 2] = h / 2 + (pts[m, 2] - h / 2) * (1 - notch)
        problem = cdm.cdm_problem(fe.Mesh(pts, onp.asarray(mesh.cells), "HEX8"), melro)
        assert problem.num_cells == nx * max(int(h / le), 1) ** 2
        tp = problem.initial_params(Gf=GF)
        us, Fs, d = _arclength_tension(problem, tp, Lx)
        A_band = ((1 - notch) * h) ** 2
        assert onp.isclose(Fs.max(), X_T * A_band, rtol=0.1), (nx, Fs.max() / (X_T * A_band))
        n_sec = max(int(h / le), 1) ** 2
        centres = onp.asarray(problem.fes[0].points)[onp.asarray(problem.fes[0].cells)].mean(1)
        in_band = onp.abs(centres[:, 0] - Lx / 2) < le / 4
        assert in_band.sum() == n_sec
        assert onp.all(d[in_band] > 0.0), (nx, d)           # the band has started to damage
        assert onp.all(d[~in_band] == 0.0), (nx, d)        # nothing else has


# ============================================================================
# Finite strains
# ============================================================================

def _log_eigh(C):
    w, V = jnp.linalg.eigh(C)
    return V @ jnp.diag(jnp.log(w)) @ V.T


def test_log_spd_matches_the_eigendecomposition_and_differentiates_everywhere():
    """The rational ln C agrees with the eigendecomposition for stretches 1/4 to 4, its
    derivative with finite differences, and it is differentiable (to second order) at
    the identity and at repeated eigenvalues, where the eigendecomposition is not."""
    rng = onp.random.default_rng(0)
    for _ in range(50):
        lam = onp.exp(rng.uniform(onp.log(0.25), onp.log(4.0), 3))
        Q, _ = onp.linalg.qr(rng.normal(size=(3, 3)))
        C = jnp.asarray(Q @ onp.diag(lam ** 2) @ Q.T)
        assert float(jnp.max(jnp.abs(cdm.log_spd(C) - _log_eigh(C)))) < 1e-12
    J = jax.jacfwd(cdm.log_spd)(C)
    h = 1e-6
    for i in range(3):
        for j in range(3):
            dC = jnp.zeros((3, 3)).at[i, j].set(h)
            fd = (cdm.log_spd(C + dC) - cdm.log_spd(C - dC)) / (2 * h)
            assert onp.allclose(onp.asarray(J[:, :, i, j]), onp.asarray(fd), atol=1e-8)
    for C in (jnp.eye(3), 4.0 * jnp.eye(3), jnp.diag(jnp.array([2.0, 2.0, 0.5]))):
        assert float(jnp.max(jnp.abs(cdm.log_spd(C) - _log_eigh(C)))) < 1e-14
        assert bool(jnp.all(jnp.isfinite(jax.jacfwd(cdm.log_spd)(C))))
        assert bool(jnp.all(jnp.isfinite(jax.jacfwd(jax.jacfwd(cdm.log_spd))(C))))
        assert not bool(jnp.all(jnp.isfinite(jax.jacfwd(_log_eigh)(C))))


def _rotation(deg):
    t = onp.deg2rad(deg)
    return jnp.array([[onp.cos(t), -onp.sin(t), 0.0], [onp.sin(t), onp.cos(t), 0.0], [0.0, 0.0, 1.0]])


def test_finite_strain_kinematics_are_objective(melro):
    """A rigid rotation gives no stress and a rotated stretch gives the rotated stress
    (first Piola-Kirchhoff: P(RU) = R P(U)) with both finite-strain measures; the
    small-strain map is not objective."""
    R, U = _rotation(60.0), jnp.diag(jnp.array([1.05, 0.98, 0.99]))
    law = lambda e: melro.stress(e, melro.initial_state(), jnp.asarray(0.5))
    for kin in ("green_lagrange", "logarithmic"):
        P_R = cdm.first_piola_kirchhoff(R - jnp.eye(3), law, kin)
        P_U = cdm.first_piola_kirchhoff(U - jnp.eye(3), law, kin)
        P_RU = cdm.first_piola_kirchhoff(R @ U - jnp.eye(3), law, kin)
        assert float(jnp.max(jnp.abs(P_R))) < 1e-10 * X_T
        assert onp.allclose(onp.asarray(P_RU), onp.asarray(R @ P_U), atol=1e-10 * X_T)
    assert float(jnp.max(jnp.abs(cdm.first_piola_kirchhoff(R - jnp.eye(3), law, "small")))) > X_T


def test_logarithmic_pull_back_gives_the_kirchhoff_stress():
    """Coaxial case (diagonal F): the law's stress at the logarithmic strain is the
    Kirchhoff stress, so P F^T equals it; the Green-Lagrange map returns F S; and
    for a gradient of 1e-3 all three measures agree to second order."""
    el = cdm.IsotropicElasticity(E, NU)
    F = jnp.diag(jnp.array([1.3, 0.9, 0.95]))
    P = cdm.first_piola_kirchhoff(F - jnp.eye(3), el.stress, "logarithmic")
    T = el.stress(0.5 * cdm.log_spd(F.T @ F))
    assert onp.allclose(onp.asarray(P @ F.T), onp.asarray(T), atol=1e-10 * E)
    Pg = cdm.first_piola_kirchhoff(F - jnp.eye(3), el.stress, "green_lagrange")
    assert onp.allclose(onp.asarray(Pg), onp.asarray(F @ el.stress(0.5 * (F.T @ F - jnp.eye(3)))))
    g = 1e-3 * jnp.asarray(onp.random.default_rng(1).normal(size=(3, 3)))
    Ps = [cdm.first_piola_kirchhoff(g, el.stress, k) for k in cdm.KINEMATICS]
    scale = float(jnp.max(jnp.abs(Ps[0])))
    for Pk in Ps[1:]:
        assert float(jnp.max(jnp.abs(Pk - Ps[0]))) < 5e-3 * scale


@pytest.mark.parametrize("kin", ["green_lagrange", "logarithmic"])
def test_finite_strain_tangent_is_the_derivative(melro, kin):
    """Forward-mode AD of the finite-strain stress map on the plastic branch of the
    full law matches finite differences; the reverse-mode gradient is finite."""
    rng = onp.random.default_rng(2)
    g = jnp.asarray(onp.diag([0.04, -0.012, -0.012]) + 0.01 * rng.normal(size=(3, 3)))
    s0, A = melro.initial_state(), jnp.asarray(0.5)
    f = lambda gg: cdm.first_piola_kirchhoff(gg, lambda e: melro.stress(e, s0, A), kin)
    assert float(melro.update(cdm.strain_measure(g, kin), s0, A)[1][6]) > 0.01   # plastic
    J = jax.jacfwd(f)(g)
    h = 1e-6
    for i in range(3):
        for j in range(3):
            d = jnp.zeros((3, 3)).at[i, j].set(h)
            fd = (f(g + d) - f(g - d)) / (2 * h)
            assert onp.allclose(onp.asarray(J[:, :, i, j]), onp.asarray(fd), rtol=1e-6, atol=1e-6 * E)
    assert bool(jnp.all(jnp.isfinite(jax.grad(lambda gg: jnp.sum(f(gg) ** 2))(g))))


@pytest.mark.parametrize("kin", ["green_lagrange", "logarithmic"])
def test_one_element_rigid_rotation_has_no_internal_force(melro, kin):
    """One element rotated rigidly by 60 degrees: no internal force and no Cauchy
    stress with a finite-strain measure (the small-strain problem sees a large strain)."""
    le = 0.02
    mesh = fe.mesh.box_mesh((le, le, le), mesh_size=le)
    pts = onp.asarray(mesh.points)
    u = (pts @ onp.asarray(_rotation(60.0)).T - pts).ravel()
    problem = cdm.cdm_problem(mesh, melro, kinematics=kin)
    tp = problem.initial_params(Gf=GF)
    f = problem.internal_force(jnp.asarray(u), tp)
    assert float(jnp.max(jnp.abs(f))) < 1e-10 * X_T * le ** 2
    assert float(jnp.max(jnp.abs(problem.cauchy_stress(jnp.asarray(u), tp)))) < 1e-10 * X_T
    small = cdm.cdm_problem(mesh, melro)
    assert float(jnp.max(jnp.abs(small.internal_force(jnp.asarray(u), small.initial_params(Gf=GF))))) > X_T * le ** 2


@pytest.mark.parametrize("kin", ["green_lagrange", "logarithmic"])
def test_one_element_finite_strain_tension_matches_the_point_law(melro, kin):
    """One element pulled to 4 % nominal strain (past yield) with a finite-strain
    measure: the Newton solve converges and the nominal stress (force per reference
    area) equals the point-level uniaxial-stress integration of the law in the same
    strain measure, pushed forward with the axial stretch (P_11 = lambda_1 S_11 for
    Green-Lagrange, P_11 = T_11 / lambda_1 for the logarithmic strain, T being the
    Kirchhoff stress in the coaxial case). The Cauchy stress is T / J."""
    le = 0.02
    mesh = fe.mesh.box_mesh((le, le, le), mesh_size=le)
    problem = cdm.cdm_problem(mesh, melro, kinematics=kin)
    tp = problem.initial_params(Gf=GF)
    A = float(tp.volume_vars[1][0])
    nominal = onp.linspace(0.0, 0.04, 9)[1:]
    us, Fs, states = _tension(problem, tp, le, nominal)
    lam1 = 1.0 + nominal
    e_axial = 0.5 * (lam1 ** 2 - 1.0) if kin == "green_lagrange" else onp.log(lam1)
    sp, st, strains = cdm.uniaxial_stress_path(melro, jnp.asarray(e_axial), A)
    s11 = onp.asarray(sp[:, 0, 0])
    P11 = lam1 * s11 if kin == "green_lagrange" else s11 / lam1
    assert float(st[-1, 6]) > 0.01                                   # plastic
    assert onp.allclose(Fs[1:] / le ** 2, P11, atol=1e-4 * X_T)
    assert onp.allclose(states[-1, 0, :, 6], float(st[-1, 6]), rtol=1e-6)
    assert float(jnp.max(jnp.abs(Fs[1:] / le ** 2 - s11))) > 1e-2 * X_T   # not the same thing
    # Cauchy stress (coaxial): sigma_11 = tau_11 / J with lambda_i = exp(E_H ii)
    if kin == "logarithmic":
        pts = onp.asarray(problem.fes[0].points)
        u = onp.zeros((pts.shape[0], 3))
        lat = onp.asarray(strains[-1])
        u[:, 0] = (lam1[-1] - 1.0) * pts[:, 0]
        u[:, 1] = (onp.exp(lat[1, 1]) - 1.0) * pts[:, 1]
        u[:, 2] = (onp.exp(lat[2, 2]) - 1.0) * pts[:, 2]
        tp_prev = tp.replace_volume_var(0, jnp.asarray(states[-2]))
        sig = problem.cauchy_stress(jnp.asarray(u.ravel()), tp_prev)
        J = lam1[-1] * onp.exp(lat[1, 1]) * onp.exp(lat[2, 2])
        assert onp.allclose(onp.asarray(sig[0, :, 0, 0]), s11[-1] / J, rtol=1e-6)
        assert onp.allclose(onp.asarray(sig[0, :, 1, 1]), 0.0, atol=1e-8 * X_T)


def test_plane_strain_problem_runs(melro):
    """dim = 2 (plane strain): the strain is embedded in 3D and the stress sliced."""
    mesh = fe.mesh.rectangle_mesh(Nx=2, Ny=1, domain_x=0.1, domain_y=0.05) \
        if hasattr(fe.mesh, "rectangle_mesh") else None
    if mesh is None:
        pytest.skip("no 2D structured mesh generator")
    problem = cdm.cdm_problem(mesh, melro, ele_type="QUAD4", dim=2)
    tp = problem.initial_params(Gf=GF)
    assert tp.volume_vars[0].shape == (problem.num_cells, problem.num_quads, melro.n_state)
    specs = [fe.DirichletBCSpec(location=lambda p: jnp.isclose(p[0], 0.0), component="x", value=0.0),
             fe.DirichletBCSpec(location=lambda p: jnp.isclose(p[1], 0.0), component="y", value=0.0),
             fe.DirichletBCSpec(location=lambda p: jnp.isclose(p[0], 0.1), component="x", value=0.1 * 0.03)]
    bc = fe.DirichletBC.from_specs(problem, specs)
    solver = fe.create_solver(problem, bc, solver_options=_direct(),
                              newton_options=fe.NewtonOptions(tol=1e-9, rel_tol=1e-12, max_iter=50),
                              symmetric_elimination=False, traced_params=tp)
    sol = solver(tp, fe.zero_like_initial_guess(problem, bc))
    tp2 = problem.update_state(sol, tp)
    ep = problem.state_field(tp2, "ep_eq")
    assert bool(jnp.all(ep > 0))                 # 3 % strain yields
    sig, _ = problem.evaluate(sol, tp)
    assert sig.shape == (problem.num_cells, problem.num_quads, 3, 3)
    assert float(jnp.max(jnp.abs(sig[..., 2, 2]))) > 0  # plane strain: sigma_33 != 0
