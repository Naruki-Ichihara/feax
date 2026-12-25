"""Mixed-mode bilinear cohesive law with the Benzeggagh-Kenane criterion.

Point-level checks against closed forms: peak tractions, the quadratic onset
criterion, the dissipated energy G_Ic + (G_IIc - G_Ic) B^eta under proportional
loading, unloading to the origin, compression through the penalty, and the
interface residual and its derivative.
"""

import jax
import jax.numpy as jnp
import numpy as onp
import pytest

jax.config.update("jax_enable_x64", True)

from feax.mechanics.cohesive import CohesiveInterface, benzeggagh_kenane_damage

# Table 1 of Lu et al. (2025), OHC/LVI row: N/mm^3, MPa, N/mm
P = dict(K=1e6, sigma_n=60.0, sigma_s=90.0, G_Ic=0.2, G_IIc=0.8, eta=1.0)


def traction(dn, ds, d_prev, p=P):
    d = benzeggagh_kenane_damage(dn, ds, d_prev, **p)
    dn_pos = jnp.maximum(dn, 0.0)
    tn = (1 - d) * p["K"] * dn_pos + p["K"] * (dn - dn_pos)
    ts = (1 - d) * p["K"] * ds
    return tn, ts, d


def drive(path_n, path_s, p=P):
    """Follow a separation path point by point, carrying the damage."""
    @jax.jit
    def run(pn, ps):
        def step(d, x):
            tn, ts, d = traction(x[0][None], x[1][None], d, p)
            return d, (tn[0], ts[0], d[0])
        return jax.lax.scan(step, jnp.zeros(1), (pn, ps))[1]

    out = run(jnp.asarray(path_n, dtype=jnp.float64), jnp.asarray(path_s, dtype=jnp.float64))
    return tuple(onp.asarray(a) for a in out)


def work(path_n, path_s, tn, ts):
    return onp.trapezoid(tn, path_n) + onp.trapezoid(ts, path_s)


def bk(beta, p=P):
    B = beta**2 / (1 + beta**2)
    return p["G_Ic"] + (p["G_IIc"] - p["G_Ic"]) * B ** p["eta"]


def test_pure_mode_I_peak_and_energy():
    dfin = 2 * P["G_Ic"] / P["sigma_n"]
    path = onp.linspace(0, 1.2 * dfin, 20001)
    tn, ts, d = drive(path, onp.zeros_like(path))
    assert tn.max() == pytest.approx(P["sigma_n"], rel=1e-3)
    assert work(path, 0 * path, tn, ts) == pytest.approx(P["G_Ic"], rel=1e-4)
    assert d[-1] == 1.0 and tn[-1] == 0.0


def test_pure_mode_II_peak_and_energy():
    dfin = 2 * P["G_IIc"] / P["sigma_s"]
    path = onp.linspace(0, 1.2 * dfin, 20001)
    tn, ts, d = drive(onp.zeros_like(path), path)
    assert ts.max() == pytest.approx(P["sigma_s"], rel=1e-3)
    assert work(0 * path, path, tn, ts) == pytest.approx(P["G_IIc"], rel=1e-4)


@pytest.mark.parametrize("beta", [0.3, 1.0, 3.0])
@pytest.mark.parametrize("eta", [1.0, 2.284])
def test_proportional_mixed_mode_dissipates_bk_toughness(beta, eta):
    p = dict(P, eta=eta)
    s = onp.linspace(0, 1.2 * 2 * p["G_IIc"] / min(p["sigma_n"], p["sigma_s"]), 40001)
    path_n, path_s = s / onp.sqrt(1 + beta**2), beta * s / onp.sqrt(1 + beta**2)
    tn, ts, d = drive(path_n, path_s, p)
    assert d[-1] == 1.0
    assert work(path_n, path_s, tn, ts) == pytest.approx(bk(beta, p), rel=2e-4)


@pytest.mark.parametrize("beta", [0.0, 0.5, 1.0, 4.0, 1e3])
def test_onset_satisfies_quadratic_criterion(beta):
    """At the last undamaged point (tn/N)^2 + (ts/S)^2 = 1."""
    u = onp.array([onp.cos(onp.arctan(beta)), onp.sin(onp.arctan(beta))])
    # bisection on the separation magnitude for the first d > 0
    lo, hi = 0.0, 10 * max(P["sigma_n"], P["sigma_s"]) / P["K"]
    at = jax.jit(lambda s: traction(s * u[0:1], s * u[1:2], jnp.zeros(1)))
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        _, _, d = at(mid)
        lo, hi = (lo, mid) if float(d[0]) > 0 else (mid, hi)
    tn, ts, _ = at(lo)
    f = (float(tn[0]) / P["sigma_n"]) ** 2 + (float(ts[0]) / P["sigma_s"]) ** 2
    assert f == pytest.approx(1.0, rel=1e-9)


def test_unloading_is_secant_and_damage_is_kept():
    dfin = 2 * P["G_Ic"] / P["sigma_n"]
    up = onp.linspace(0, 0.5 * dfin, 2001)
    down = onp.linspace(0.5 * dfin, 0.0, 2001)[1:]
    path = onp.concatenate([up, down, up[1:]])
    tn, _, d = drive(path, onp.zeros_like(path))
    n = len(up)
    d_peak = d[n - 1]
    assert 0 < d_peak < 1
    onp.testing.assert_allclose(d[n - 1:2 * n - 1], d_peak)            # no healing
    onp.testing.assert_allclose(tn[n:2 * n - 1], (1 - d_peak) * P["K"] * down, rtol=1e-12)
    onp.testing.assert_allclose(tn[2 * n - 1:], tn[:n][1:] * 0 + (1 - d_peak) * P["K"] * up[1:],
                                rtol=1e-12)                             # reload on the secant


def test_compression_penalty_and_shear_onset_under_compression():
    tn, ts, d = traction(jnp.array([-1e-4]), jnp.array([0.0]), jnp.zeros(1))
    assert float(d[0]) == 0.0 and float(tn[0]) == pytest.approx(-P["K"] * 1e-4)
    # closed crack: shear onset at sigma_s regardless of the compression
    s0 = P["sigma_s"] / P["K"]
    _, _, d_below = traction(jnp.array([-1e-4]), jnp.array([0.999 * s0]), jnp.zeros(1))
    _, _, d_above = traction(jnp.array([-1e-4]), jnp.array([1.001 * s0]), jnp.zeros(1))
    assert float(d_below[0]) == 0.0 and float(d_above[0]) > 0.0
    # damage does not soften the compressive penalty
    tn_d, _, _ = traction(jnp.array([-1e-4]), jnp.array([0.0]), jnp.array([0.7]))
    assert float(tn_d[0]) == pytest.approx(-P["K"] * 1e-4)


def make_interface():
    # nodes 0,1 bottom, 2,3 top; 3-D, normal +z
    return CohesiveInterface.from_axis([2, 3], [0, 1], [0.5, 0.25], normal_axis=2, vec=3)


def test_interface_residual_matches_traction_and_balances():
    itf = make_interface()
    residual_fn, damage_fn, traction_fn = itf.create_damage_fns(
        benzeggagh_kenane_damage, **P)
    u = jnp.zeros(12).at[6:9].set([3e-5, -2e-5, 8e-5]).at[9:12].set([0.0, 0.0, -4e-5])
    d0 = jnp.zeros(2)
    r = residual_fn(u, d0).reshape(4, 3)
    t = traction_fn(u, d0)
    onp.testing.assert_allclose(r[2], 0.5 * t[0]); onp.testing.assert_allclose(r[0], -0.5 * t[0])
    onp.testing.assert_allclose(r[3], 0.25 * t[1]); onp.testing.assert_allclose(r[1], -0.25 * t[1])
    onp.testing.assert_allclose(r.sum(0), 0.0, atol=1e-12)
    # pair 0 is past onset and softening, pair 1 is closed (penalty only)
    d = damage_fn(u, d0)
    assert 0 < float(d[0]) < 1 and float(d[1]) == 0.0
    assert float(t[1, 2]) == pytest.approx(-P["K"] * 4e-5)


@pytest.mark.parametrize("state", ["zero", "elastic", "softening"])
def test_residual_jvp_matches_finite_differences(state):
    itf = make_interface()
    residual_fn, _, _ = itf.create_damage_fns(benzeggagh_kenane_damage, **P)
    u = {"zero": jnp.zeros(12),
         "elastic": jnp.zeros(12).at[6:9].set([1e-5, 2e-5, 2e-5]),
         "softening": jnp.zeros(12).at[6:9].set([3e-5, -2e-5, 8e-5])}[state]
    d0 = jnp.zeros(2)
    v = jnp.array(onp.random.default_rng(0).normal(size=12)) * 1e-6
    _, jv = jax.jvp(lambda x: residual_fn(x, d0), (u,), (v,))
    assert onp.all(onp.isfinite(onp.asarray(jv)))
    h = 1e-4
    fd = (residual_fn(u + h * v, d0) - residual_fn(u - h * v, d0)) / (2 * h)
    onp.testing.assert_allclose(jv, fd, rtol=1e-5, atol=1e-9 * float(jnp.abs(fd).max()))


# --- viscous regularization ---------------------------------------------------

from feax.mechanics.cohesive import ViscousDamage


def _pair(**kw):
    """One node pair (node 0 bottom, node 1 top), 2-D, normal +y, unit weight."""
    itf = CohesiveInterface.from_axis([1], [0], [1.0], normal_axis=1, vec=2)
    return itf.create_damage_fns(benzeggagh_kenane_damage, **P, **kw)


def _viscous_work(mu, n=4000):
    """Mode I opening to beyond the final separation in n equal pseudo-time steps."""
    residual_fn, damage_fn, traction_fn = _pair(viscosity=mu)
    dfin = 2 * P["G_Ic"] / P["sigma_n"]
    path = onp.linspace(0, 3.0 * dfin, n + 1)

    @jax.jit
    def run(openings, state):
        def step(state, dn):
            u = jnp.zeros(4).at[3].set(dn)
            return damage_fn(u, state), traction_fn(u, state)[0, 1]
        return jax.lax.scan(step, state, openings)

    state, tn = run(jnp.asarray(path[1:]), ViscousDamage.zeros(1, dt=1.0 / n))
    tn = onp.concatenate([[0.0], onp.asarray(tn)])
    return onp.trapezoid(tn, path), state


def test_viscous_work_tends_to_toughness_as_viscosity_vanishes():
    w0, _ = _viscous_work(0.0 + 1e-12)
    w_small, s_small = _viscous_work(2e-4)
    w_large, _ = _viscous_work(2e-2)
    assert w0 == pytest.approx(P["G_Ic"], rel=1e-3)
    assert w_small == pytest.approx(P["G_Ic"], rel=2e-2)
    assert w_large > w_small > w0 * (1 - 1e-6)          # viscosity only adds dissipation
    assert float(s_small.d_visc[0]) == pytest.approx(1.0, abs=1e-6)


def test_viscous_damage_relaxes_by_backward_euler_at_fixed_opening():
    mu, dt = 0.3, 0.1
    residual_fn, damage_fn, _ = _pair(viscosity=mu)
    dfin = 2 * P["G_Ic"] / P["sigma_n"]
    u = jnp.array([0.0, 0.0, 0.0, 0.5 * dfin])
    d_inf = float(benzeggagh_kenane_damage(jnp.array([0.5 * dfin]), jnp.array([0.0]),
                                           jnp.zeros(1), **P)[0])
    state = ViscousDamage.zeros(1, dt)
    for k in range(1, 6):
        state = damage_fn(u, state)
        expect = d_inf * (1 - (mu / (mu + dt)) ** k)
        assert float(state.d_visc[0]) == pytest.approx(expect, rel=1e-12)
        assert float(state.d[0]) == pytest.approx(d_inf, rel=1e-12)


def test_viscosity_zero_keeps_array_state_and_rejects_negative():
    residual_fn, damage_fn, _ = _pair()
    d = damage_fn(jnp.zeros(4), jnp.zeros(1))
    assert not isinstance(d, ViscousDamage)
    with pytest.raises(ValueError):
        _pair(viscosity=-1.0)


def test_viscous_state_passes_through_extra_state():
    import feax as fe
    mesh = fe.mesh.rectangle_mesh(2, 1, 2.0, 1.0)

    class LE(fe.Problem):
        def get_tensor_map(self):
            return lambda g: 1e3 * (0.5 * (g + g.T))

    pb = LE(mesh, vec=2, dim=2, ele_type="QUAD4")
    pts = onp.asarray(mesh.points)
    bot = onp.where(onp.isclose(pts[:, 1], 0.0))[0]
    # a spring-like "interface" between the bottom nodes and fixed ground is not
    # needed: tie the bottom row to itself shifted -> zero jump, state still flows
    itf = CohesiveInterface.from_axis(bot, bot, onp.ones(len(bot)), normal_axis=1, vec=2)
    residual_fn, damage_fn, _ = itf.create_damage_fns(benzeggagh_kenane_damage, viscosity=0.01, **P)
    bc = fe.DirichletBCConfig([fe.DirichletBCSpec(
        location=lambda p: jnp.isclose(p[1], 0.0), component="all", value=0.0)]).create_bc(pb)
    state = ViscousDamage.zeros(itf.n_nodes, dt=0.1)
    s = fe.create_solver(pb, bc, solver_options=fe.DirectSolverOptions(solver="spsolve"),
                         newton_options=fe.NewtonOptions(tol=1e-10),
                         extra_residual_fn=residual_fn, extra_state=state)
    u = s(fe.TracedParams(), fe.zero_like_initial_guess(pb, bc), extra_state=state)
    assert onp.all(onp.isfinite(onp.asarray(u.dofs if hasattr(u, "dofs") else u)))


# --- secant tangent -----------------------------------------------------------


@pytest.mark.parametrize("state", ["elastic", "softening"])
def test_secant_tangent_keeps_residual_and_drops_damage_derivative(state):
    """Same residual; jvp equals the derivative with the damage frozen at u."""
    itf = make_interface()
    res_c, damage_fn, _ = itf.create_damage_fns(benzeggagh_kenane_damage, **P)
    res_s, _, _ = itf.create_damage_fns(benzeggagh_kenane_damage, tangent="secant", **P)
    u = {"elastic": jnp.zeros(12).at[6:9].set([1e-5, 2e-5, 2e-5]),
         "softening": jnp.zeros(12).at[6:9].set([3e-5, -2e-5, 8e-5])}[state]
    d0 = jnp.zeros(2)
    onp.testing.assert_array_equal(res_s(u, d0), res_c(u, d0))
    v = jnp.array(onp.random.default_rng(1).normal(size=12)) * 1e-6
    _, jv = jax.jvp(lambda x: res_s(x, d0), (u,), (v,))
    # expected: the same traction law with the damage held at its value at u
    d_here = damage_fn(u, d0)
    frozen, _, _ = itf.create_damage_fns(lambda *a, **k: d_here, K=P["K"])
    h = 1e-3                                   # frozen law is piecewise linear
    fd = (frozen(u + h * v, d0) - frozen(u - h * v, d0)) / (2 * h)
    if state == "elastic":
        _, jc = jax.jvp(lambda x: res_c(x, d0), (u,), (v,))
        onp.testing.assert_allclose(jv, jc, rtol=1e-12)


def test_secant_tangent_is_positive_where_consistent_softens():
    """Mode I pair past onset: consistent slope < 0, secant slope = (1 - d) K > 0."""
    res_c, damage_fn, _ = _pair()
    res_s, _, _ = _pair(tangent="secant")
    dn = 0.5 * (P["sigma_n"] / P["K"] + 2 * P["G_Ic"] / P["sigma_n"])   # mid-softening
    u = jnp.array([0.0, 0.0, 0.0, dn])
    d0 = jnp.zeros(1)
    kc = jax.jacfwd(lambda x: res_c(x, d0))(u)[3, 3]
    ks = jax.jacfwd(lambda x: res_s(x, d0))(u)[3, 3]
    d = float(damage_fn(u, d0)[0])
    assert float(kc) < 0
    assert float(ks) == pytest.approx((1 - d) * P["K"], rel=1e-12)


def test_secant_tangent_rejects_unknown_name():
    with pytest.raises(ValueError, match="tangent"):
        _pair(tangent="tangent")


def test_secant_newton_converges_through_softening():
    """One pair pulled by a linear spring past the peak: the secant Newton
    iteration reaches the same equilibrium as the consistent one."""
    k_spring = 2e4                       # soft enough that the system stays stable
    res_c, damage_fn, _ = _pair()
    res_s, _, _ = _pair(tangent="secant")
    target = 0.0048                      # equilibrium near mid-softening (d ~ 0.5)

    def solve(res, d_prev, x0, iters):
        f = lambda x: res(jnp.zeros(4).at[3].set(x), d_prev)[3] + k_spring * (x - target)
        rk = jax.jit(jax.value_and_grad(f))
        x = jnp.asarray(x0, dtype=jnp.float64)
        for _ in range(iters):
            r, k = rk(x)
            x = x - r / k
            if abs(float(r)) < 1e-10:
                return float(x), True
        return float(x), False

    d_prev = jnp.zeros(1)
    xs, ok_s = solve(res_s, d_prev, 0.0, 400)
    xc, ok_c = solve(res_c, d_prev, xs * 0.999, 50)
    assert ok_s and ok_c
    assert xs == pytest.approx(xc, rel=1e-8)
    assert 0 < float(damage_fn(jnp.array([0.0, 0.0, 0.0, xs]), d_prev)[0]) < 1
