"""Continuum damage mechanics (CDM) at the integration point, coupled to a feax Problem.

A CDM material here is a small-strain constitutive law with *history*: the stress at
an integration point depends on the strain and on internal variables (plastic strain,
hardening variable, damage threshold, damage) carried from the previous converged
step. The module separates the law into exchangeable parts, each an abstract class a
user can implement:

* :class:`IsotropicElasticity` — the undamaged elastic law;
* :class:`PlasticityModel` — the plastic corrector (return mapping) and its state.
  :class:`ParaboloidalPlasticity` is the pressure-dependent model of Melro et al.
  (IJSS 50, 2013): Tschoegl's paraboloidal yield surface in the tensile and compressive
  yield stresses, a non-associative flow potential set by the plastic Poisson's ratio,
  and two hardening curves. :class:`NoPlasticity` for elastic-damage laws;
* :class:`DamageActivation` — the loading function ``phi`` of the effective stress
  (damage starts at ``phi = 1``; the threshold ``r = max(1, max_t phi)`` is explicit,
  Simo–Ju). :class:`ParaboloidalActivation` (Melro, eq. 44, with the tensile and
  compressive strengths) and :class:`MaxPrincipalStressActivation` (Rankine);
* :class:`DamageEvolution` — the damage variable ``d(r, A)``; ``A`` is the per-element
  parameter that the crack band regularisation sets from the fracture energy and the
  element size. :class:`MelroEvolution` (eq. 53) and :class:`ExponentialEvolution`;
* :class:`DamageModel` — activation + evolution + how ``d`` degrades the stiffness
  (``"youngs"``: Melro's compliance, ``E`` and ``G`` scaled by ``1 - d`` with the
  Poisson terms untouched; ``"stiffness"``: the classical ``(1 - d) C0``);
* :class:`DamagePlasticity` — the material: elasticity, an optional plasticity and an
  optional damage model, with the Melro coupling (plastic flow stops once damage has
  started, so the crack band energy is dissipated by damage alone).

Everything is a pure JAX function of ``(strain, state_old, A)``; the Newton iteration
of the return mapping is a fixed trip-count loop with implicit differentiation, so the
consistent tangent is the forward-mode derivative feax takes of the tensor map, and the
law composes with ``jit``, ``vmap`` and ``grad``.

:class:`CDMProblem` is the feax Problem: the per-quadrature-point state and the
per-element ``A`` are volume variables of its :class:`~feax.TracedParams`. Inside a load
step the state of the last converged step is frozen; after the Newton solve
:meth:`CDMProblem.update_state` commits the new state::

    material = melro_epoxy(E=3760., nu=0.39, nu_p=0.3, X_t=93., X_c=124., Gf=0.09,
                           sigma_t=tabulated_hardening(...), sigma_c=tabulated_hardening(...))
    problem = cdm_problem(mesh, material)
    tp = problem.initial_params(Gf=0.09)          # state = 0, A from the element sizes
    solver = fe.create_solver(problem, bc, ..., newton_options=..., symmetric_elimination=False)
    for step in range(n):
        sol = solver(tp, sol, bc=bc.replace_vals(vals[step]))
        tp = problem.update_state(sol, tp)

Point-level drivers (:func:`integrate_strain_path`, :func:`uniaxial_stress_path`) run the
same law on a strain history without a mesh, for calibration and tests.

Finite strains
--------------
The law is written in small strains, but :class:`CDMProblem` can drive it with a
finite-strain measure (``kinematics``): the weak form of feax is total Lagrangian (the
tensor map takes ``grad u`` on the reference configuration and returns the first
Piola-Kirchhoff stress), so the material is kept and only the strain going in and the
stress coming out are transformed:

* ``"small"``: ``eps = sym(grad u)``, the returned stress is the Cauchy stress;
* ``"green_lagrange"``: ``eps = E = (F^T F - I) / 2``, the law gives the second
  Piola-Kirchhoff stress ``S`` and ``P = F S`` (the St. Venant-Kirchhoff extension:
  exact for large rotations, the law itself is meant for moderate strains);
* ``"logarithmic"``: ``eps = E_H = ln(C) / 2`` (the Lagrangian Hencky strain), the law
  gives the conjugate stress ``T`` (the rotated Kirchhoff stress for an isotropic law)
  and ``S = 2 T : dE_H/dC``, ``P = F S`` (the logarithmic strain space framework of
  Miehe, Apel and Lambrecht, 2002: the additive plastic split and the isotropic damage
  keep their meaning at large strains). ``ln C`` is :func:`log_spd`, a rational
  approximation that AD differentiates at repeated eigenvalues, where the derivative of
  an eigendecomposition is not defined.

In both finite-strain settings the crack band uses the reference element size and the
energies are per reference volume.
"""

from __future__ import annotations

import warnings
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from functools import partial
from typing import Callable, Optional, Sequence, Tuple

import jax
import jax.flatten_util
import jax.numpy as jnp
import numpy as onp
from jax import lax

import feax as fe
from feax.problem import Problem
from feax.traced_params import TracedParams

Array = jax.Array

# ============================================================================
# Tensor helpers (3x3 small strain; the state stores symmetric tensors as 6-vectors)
# ============================================================================

_I3 = jnp.eye(3)
_VOIGT = ((0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1))


def sym(h: Array) -> Array:
    """Symmetric part of a 3x3 tensor."""
    return 0.5 * (h + h.T)


def tr(a: Array) -> Array:
    return jnp.trace(a)


def dev(a: Array) -> Array:
    return a - tr(a) / 3.0 * _I3


def J2(a: Array) -> Array:
    """Second invariant of the deviator, ``J2 = S:S / 2``."""
    s = dev(a)
    return 0.5 * jnp.sum(s * s)


def to_voigt(a: Array) -> Array:
    """Symmetric 3x3 -> 6-vector (11, 22, 33, 23, 13, 12), tensor components."""
    return jnp.array([a[i, j] for i, j in _VOIGT])


def from_voigt(v: Array) -> Array:
    """6-vector (11, 22, 33, 23, 13, 12) -> symmetric 3x3."""
    return jnp.array([[v[0], v[5], v[4]],
                      [v[5], v[1], v[3]],
                      [v[4], v[3], v[2]]])


def _embed(eps: Array) -> Array:
    """2x2 (plane strain) or 3x3 strain -> 3x3."""
    if eps.shape == (3, 3):
        return eps
    out = jnp.zeros((3, 3))
    return out.at[:2, :2].set(eps)


# ============================================================================
# Elasticity
# ============================================================================

@dataclass(frozen=True)
class IsotropicElasticity:
    """Linear isotropic elasticity, ``sigma = lam tr(eps) I + 2 mu eps``."""

    E: float
    nu: float

    @property
    def G(self) -> float:
        return self.E / (2.0 * (1.0 + self.nu))

    @property
    def K(self) -> float:
        return self.E / (3.0 * (1.0 - 2.0 * self.nu))

    @property
    def lam(self) -> float:
        return self.E * self.nu / ((1.0 + self.nu) * (1.0 - 2.0 * self.nu))

    def stress(self, eps: Array) -> Array:
        return self.lam * tr(eps) * _I3 + 2.0 * self.G * eps

    def strain(self, sigma: Array) -> Array:
        """Compliance: ``eps = (1 + nu)/E sigma - nu/E tr(sigma) I``."""
        return (1.0 + self.nu) / self.E * sigma - self.nu / self.E * tr(sigma) * _I3


# ============================================================================
# Hardening curves: callables  eps_p_eq -> yield stress
# ============================================================================

Hardening = Callable[[Array], Array]


def tabulated_hardening(eps_p: Sequence[float], sigma: Sequence[float]) -> Hardening:
    """Piecewise-linear yield stress over the equivalent plastic strain, constant
    beyond the last point (the paper's piece-wise hardening functions, eq. 16)."""
    xp = jnp.asarray(onp.asarray(eps_p, dtype=float))
    fp = jnp.asarray(onp.asarray(sigma, dtype=float))
    if xp.ndim != 1 or xp.shape != fp.shape or xp.shape[0] < 2:
        raise ValueError("tabulated_hardening needs two 1-D tables of equal length >= 2")
    if onp.any(onp.diff(onp.asarray(eps_p)) <= 0):
        raise ValueError("eps_p must be strictly increasing")
    return lambda e: jnp.interp(e, xp, fp)


def linear_hardening(sigma_0: float, H: float = 0.0) -> Hardening:
    """``sigma_0 + H eps_p`` (``H = 0``: perfect plasticity)."""
    return lambda e: sigma_0 + H * e


def voce_hardening(sigma_0: float, sigma_inf: float, b: float, H: float = 0.0) -> Hardening:
    """Saturating ``sigma_inf - (sigma_inf - sigma_0) exp(-b eps_p) + H eps_p``."""
    return lambda e: sigma_inf - (sigma_inf - sigma_0) * jnp.exp(-b * e) + H * e


# ============================================================================
# Scalar Newton with implicit differentiation (the return-mapping equation)
# ============================================================================

@partial(jax.custom_jvp, nondiff_argnums=(0, 3))
def _implicit_root(f, x0, args, iters):
    """Root ``x >= 0`` of the scalar ``f(x, *args)``, decreasing through its root (as the
    return-mapping residual is: ``f(0) > 0`` on yielding and ``f -> f_inf < 0``).

    A bracket ``[0, hi]`` with ``f(hi) < 0`` is found by doubling ``hi`` from ``x0`` (or a
    small positive value), then ``iters`` steps of Newton safeguarded by the bracket
    (bisection when the Newton step leaves it), all with fixed trip counts. When
    ``f(0) <= 0`` the result is 0. Differentiated implicitly:
    ``dx = -(df/dargs . dargs) / (df/dx)`` at the root, so the derivative is exact when
    the iteration has converged and the loop itself is never differentiated through."""
    fdf = jax.value_and_grad(f)
    f0 = f(0.0, *args)
    active = f0 > 0.0

    # bracket: double hi until f(hi) < 0 (60 doublings span 18 decades)
    hi0 = jnp.where(x0 > 0.0, x0, 1e-12)

    def grow(_, hi):
        return jnp.where(f(hi, *args) > 0.0, 2.0 * hi, hi)

    hi = lax.fori_loop(0, 60, grow, hi0)

    def body(_, carry):
        lo, hi, x = carry
        fx, dfx = fdf(x, *args)
        lo = jnp.where(fx > 0.0, x, lo)
        hi = jnp.where(fx > 0.0, hi, x)
        dfx = jnp.where(jnp.abs(dfx) < 1e-300, -1e-300, dfx)
        xn = x - fx / dfx
        # the bracket test has a few ulp of slack: a converged Newton step lands on an
        # end of the bracket, and must not be thrown to the midpoint of a bracket whose
        # other end was never tightened (Newton converges from one side only)
        tol = 4e-16 * jnp.maximum(jnp.abs(x), hi)
        inside = (xn >= lo - tol) & (xn <= hi + tol)
        xn = jnp.where(inside, xn, 0.5 * (lo + hi))
        return lo, hi, xn

    x_start = jnp.clip(x0, 0.0, hi)
    _, _, x = lax.fori_loop(0, iters, body, (0.0, hi, x_start))
    return jnp.where(active, x, 0.0)


@_implicit_root.defjvp
def _implicit_root_jvp(f, iters, primals, tangents):
    x0, args = primals
    _, dargs = tangents
    x = _implicit_root(f, x0, args, iters)
    dfdx = jax.grad(f)(x, *args)
    dfdx = jnp.where(jnp.abs(dfdx) < 1e-300, -1.0, dfdx)
    _, df_args = jax.jvp(lambda a: f(x, *a), (args,), (dargs,))
    return x, -df_args / dfdx


# ============================================================================
# Plasticity
# ============================================================================

class PlasticityModel(ABC):
    """The plastic part of a CDM law: a state vector and a return mapping.

    Subclasses define a flat state of ``n_state`` entries holding at least the plastic
    strain, and :meth:`return_map`, the plastic corrector: given the trial elastic strain
    ``eps - eps_p_old`` and the old state it returns the new state. Everything must be
    pure JAX (traceable, ``vmap``-able over integration points).
    """

    n_state: int = 0

    @abstractmethod
    def initial_state(self) -> Array:
        """Initial state, shape ``(n_state,)``."""

    @abstractmethod
    def plastic_strain(self, state: Array) -> Array:
        """Plastic strain tensor (3x3) held in the state."""

    @abstractmethod
    def return_map(self, eps_e_trial: Array, state: Array, elastic: IsotropicElasticity) -> Array:
        """New state after the plastic corrector; unchanged when the trial state is elastic."""

    def equivalent_plastic_strain(self, state: Array) -> Array:
        """Equivalent plastic strain (0 when the model does not define one)."""
        return jnp.zeros(())

    def state_names(self) -> Tuple[str, ...]:
        return tuple(f"p{i}" for i in range(self.n_state))


class NoPlasticity(PlasticityModel):
    """No plastic flow (elastic-damage laws)."""

    n_state = 0

    def initial_state(self) -> Array:
        return jnp.zeros((0,))

    def plastic_strain(self, state: Array) -> Array:
        return jnp.zeros((3, 3))

    def return_map(self, eps_e_trial, state, elastic):
        return state

    def state_names(self):
        return ()


@dataclass(frozen=True)
class ParaboloidalPlasticity(PlasticityModel):
    """Melro's pressure-dependent plasticity (Melro et al. 2013, Sections 2.2-2.4).

    Yield function (Tschoegl's paraboloid, eq. 3)::

        Phi = 6 J2 + 2 I1 (sigma_c - sigma_t) - 2 sigma_c sigma_t

    non-associative flow potential ``g = sigma_vm^2 + alpha p^2`` with
    ``alpha = 9/2 (1 - 2 nu_p) / (1 + nu_p)`` from the plastic Poisson's ratio (eq. 13),
    both yield stresses hardening with the equivalent plastic strain
    ``d eps_p_eq = sqrt(k dEp:dEp)``, ``k = 1 / (1 + 2 nu_p^2)`` (eqs. 16-18).

    The return mapping is the paper's: the deviatoric and volumetric trial stresses are
    scaled by ``1 + 6 G dgamma`` and ``1 + 2 K alpha dgamma`` (eqs. 23-24), so the
    corrector is one scalar equation in ``dgamma`` (eq. 26), solved by Newton.

    State: plastic strain (6, Voigt tensor components) and the equivalent plastic strain.

    Parameters
    ----------
    sigma_t, sigma_c : Hardening
        Tensile and compressive yield stress over the equivalent plastic strain
        (:func:`tabulated_hardening`, :func:`voce_hardening`, ...).
    nu_p : float
        Plastic Poisson's ratio (0.5: isochoric flow).
    newton_iters : int
        Trip count of the scalar Newton iteration of the return mapping.
    """

    sigma_t: Hardening
    sigma_c: Hardening
    nu_p: float = 0.3
    newton_iters: int = 60

    n_state = 7

    @property
    def alpha(self) -> float:
        return 4.5 * (1.0 - 2.0 * self.nu_p) / (1.0 + self.nu_p)

    @property
    def k(self) -> float:
        return 1.0 / (1.0 + 2.0 * self.nu_p ** 2)

    def initial_state(self) -> Array:
        return jnp.zeros((7,))

    def plastic_strain(self, state: Array) -> Array:
        return from_voigt(state[:6])

    def equivalent_plastic_strain(self, state: Array) -> Array:
        return state[6]

    def state_names(self):
        return ("ep_11", "ep_22", "ep_33", "ep_23", "ep_13", "ep_12", "ep_eq")

    def yield_function(self, sigma: Array, eps_p_eq: Array) -> Array:
        """``Phi(sigma, eps_p_eq)`` of eq. 3; the material yields when ``Phi > 0``."""
        st, sc = self.sigma_t(eps_p_eq), self.sigma_c(eps_p_eq)
        return 6.0 * J2(sigma) + 2.0 * tr(sigma) * (sc - st) - 2.0 * sc * st

    def shear_yield_stress(self, eps_p_eq: Array = 0.0) -> Array:
        """Pure-shear yield stress ``sqrt(sigma_c sigma_t / 3)`` implied by the surface."""
        e = jnp.asarray(eps_p_eq)
        return jnp.sqrt(self.sigma_c(e) * self.sigma_t(e) / 3.0)

    def _residual(self, dgamma, J2_tr, I1_tr, ep_eq_n, G, K):
        alpha, k = self.alpha, self.k
        fs = 1.0 + 6.0 * G * dgamma
        fp = 1.0 + 2.0 * K * alpha * dgamma
        A = 18.0 * J2_tr / fs ** 2 + 4.0 * alpha ** 2 / 27.0 * (I1_tr / fp) ** 2
        ep_eq = ep_eq_n + dgamma * jnp.sqrt(k * A)
        st, sc = self.sigma_t(ep_eq), self.sigma_c(ep_eq)
        return 6.0 * J2_tr / fs ** 2 + 2.0 * (sc - st) * I1_tr / fp - 2.0 * sc * st

    def return_map(self, eps_e_trial, state, elastic):
        G, K = elastic.G, elastic.K
        alpha, k = self.alpha, self.k
        sig_tr = elastic.stress(eps_e_trial)
        S_tr, I1_tr = dev(sig_tr), tr(sig_tr)
        J2_tr = 0.5 * jnp.sum(S_tr * S_tr)
        ep_eq_n = state[6]

        phi_tr = self._residual(0.0, J2_tr, I1_tr, ep_eq_n, G, K)
        plastic = phi_tr > 0.0
        # In the elastic case the equation has no root >= 0; its arguments are replaced
        # by ones for which dgamma = 0 is the (trivially differentiable) answer.
        safe = lambda a, b: jnp.where(plastic, a, b)
        args = (safe(J2_tr, 0.0), safe(I1_tr, 0.0), ep_eq_n, G, K)
        # scale of dgamma: fs = 2 at 1 / (6 G)
        root = _implicit_root(self._residual, 1.0 / (6.0 * G), args, self.newton_iters)
        dgamma = jnp.where(plastic, root, 0.0)

        fs = 1.0 + 6.0 * G * dgamma
        fp = 1.0 + 2.0 * K * alpha * dgamma
        S, I1 = S_tr / fs, I1_tr / fp
        N = 3.0 * S + 2.0 / 9.0 * alpha * I1 * _I3                          # flow direction
        dEp = dgamma * N                                                    # eq. 14
        # eq. 17 as dgamma * |N|: the root never sees a zero argument, so the tangent
        # stays finite at the yield switch (dgamma -> 0 on the plastic side)
        ep_eq = ep_eq_n + dgamma * jnp.sqrt(k * jnp.maximum(jnp.sum(N * N), 1e-300))
        eps_p = from_voigt(state[:6]) + dEp
        return jnp.concatenate([to_voigt(eps_p), ep_eq[None]])


# ============================================================================
# Damage: activation (loading function), evolution law, degradation
# ============================================================================

class DamageActivation(ABC):
    """Loading function ``phi(sigma_eff, eps_e)``: damage starts when ``phi`` first
    reaches 1 and the threshold is ``r = max(1, max over the history of phi)``."""

    @abstractmethod
    def loading_function(self, sigma_eff: Array, eps_e: Array) -> Array:
        """``phi`` from the effective (undamaged) stress and the elastic strain."""

    def uniaxial_effective_stress(self, r: Array) -> Array:
        """Effective tensile stress ``s`` with ``phi(s e1 x e1) = r`` (the uniaxial
        tension path along which the crack band energy is integrated). The default
        inverts ``phi`` numerically; override with a closed form when there is one."""
        def phi_uni(s):
            sig = jnp.zeros((3, 3)).at[0, 0].set(s)
            return self.loading_function(sig, jnp.zeros((3, 3)))

        # _implicit_root wants a residual decreasing through its root
        return _implicit_root(lambda s, rr: rr - phi_uni(s), jnp.ones(()), (r,), 60)


@dataclass(frozen=True)
class ParaboloidalActivation(DamageActivation):
    """Melro's damage activation (eq. 44) in the final strengths ``X_t`` and ``X_c``::

        phi = 3 J2~ / (X_c X_t) + I1~ (X_c - X_t) / (X_c X_t)
    """

    X_t: float
    X_c: float

    def loading_function(self, sigma_eff, eps_e):
        xt, xc = self.X_t, self.X_c
        return (3.0 * J2(sigma_eff) + tr(sigma_eff) * (xc - xt)) / (xc * xt)

    def uniaxial_effective_stress(self, r):
        xt, xc = self.X_t, self.X_c
        return 0.5 * (-(xc - xt) + jnp.sqrt((xc - xt) ** 2 + 4.0 * xc * xt * r))


@dataclass(frozen=True)
class MaxPrincipalStressActivation(DamageActivation):
    """Rankine: ``phi = <sigma_1> / X_t`` (tensile principal effective stress)."""

    X_t: float

    def loading_function(self, sigma_eff, eps_e):
        s1 = jnp.linalg.eigvalsh(sigma_eff)[-1]
        return jnp.maximum(s1, 0.0) / self.X_t

    def uniaxial_effective_stress(self, r):
        return self.X_t * r


class DamageEvolution(ABC):
    """Damage variable ``d(r, A)`` of the threshold ``r >= 1`` and the regularisation
    parameter ``A`` (one per element, from :func:`crack_band_parameter`). Must give
    ``d(1, A) = 0``, ``d -> 1`` as ``r -> inf``, be non-decreasing in ``r`` and
    dissipate less for larger ``A`` (so the crack band bisection is monotone)."""

    @abstractmethod
    def damage(self, r: Array, A: Array) -> Array:
        ...


class MelroEvolution(DamageEvolution):
    """Melro's law (eq. 53)::

        d = 1 - exp(A (3 - sqrt(7 + 2 r^2))) / (sqrt(7 + 2 r^2) - 2)
    """

    def damage(self, r, A):
        s = jnp.sqrt(7.0 + 2.0 * r ** 2)
        return 1.0 - jnp.exp(A * (3.0 - s)) / (s - 2.0)


class ExponentialEvolution(DamageEvolution):
    """Classical exponential softening ``d = 1 - exp(-A (r - 1)) / r``."""

    def damage(self, r, A):
        return 1.0 - jnp.exp(-A * (r - 1.0)) / r


def _degrade_youngs(elastic: IsotropicElasticity, eps_e: Array, d: Array) -> Array:
    """Melro's damaged stiffness (eqs. 39-42): the compliance has ``E (1 - d)`` on the
    normal diagonal, ``G (1 - d)`` on the shear diagonal and the Poisson terms
    ``-nu / E`` unchanged, so the normal block is isotropic in ``E (1 - d)`` and
    ``nu (1 - d)`` while the shear modulus is ``G (1 - d)``."""
    E, nu = elastic.E, elastic.nu
    Ed, nud = E * (1.0 - d), nu * (1.0 - d)
    lam_d = Ed * nud / ((1.0 + nud) * (1.0 - 2.0 * nud))
    two_mu_d = Ed / (1.0 + nud)
    Gd = elastic.G * (1.0 - d)
    diag = jnp.diag(jnp.diag(eps_e))
    off = eps_e - diag
    return lam_d * tr(eps_e) * _I3 + two_mu_d * diag + 2.0 * Gd * off


def _degrade_stiffness(elastic: IsotropicElasticity, eps_e: Array, d: Array) -> Array:
    """Classical isotropic damage ``sigma = (1 - d) C0 : eps_e``."""
    return (1.0 - d) * elastic.stress(eps_e)


_DEGRADATIONS = {"youngs": _degrade_youngs, "stiffness": _degrade_stiffness}


@dataclass(frozen=True)
class DamageModel:
    """Isotropic damage with one variable: an activation, an evolution law and the
    degradation of the stiffness. State: ``(r, d)``.

    Parameters
    ----------
    activation : DamageActivation
    evolution : DamageEvolution
    degradation : str or callable
        ``"youngs"`` (Melro) or ``"stiffness"`` (``(1 - d) C0``), or a callable
        ``(elastic, eps_e, d) -> sigma``.
    d_max : float
        Cap on ``d`` that keeps a residual stiffness for the solver.
    """

    activation: DamageActivation
    evolution: DamageEvolution
    degradation: object = "youngs"
    d_max: float = 1.0 - 1e-6

    n_state = 2

    def __post_init__(self):
        if isinstance(self.degradation, str) and self.degradation not in _DEGRADATIONS:
            raise ValueError(f"degradation must be one of {tuple(_DEGRADATIONS)} or a callable")

    @property
    def _degrade(self):
        return _DEGRADATIONS[self.degradation] if isinstance(self.degradation, str) else self.degradation

    def initial_state(self) -> Array:
        return jnp.array([1.0, 0.0])

    def state_names(self):
        return ("r", "d")

    def update(self, elastic: IsotropicElasticity, eps_e: Array, state: Array, A: Array
               ) -> Tuple[Array, Array]:
        """Explicit (strain-driven) damage update: ``r = max(r_old, phi)``,
        ``d = max(d_old, d(r, A))`` and the degraded stress of the elastic strain."""
        r_old, d_old = state[0], state[1]
        sigma_eff = elastic.stress(eps_e)
        phi = self.activation.loading_function(sigma_eff, eps_e)
        r = jnp.maximum(r_old, phi)
        d = jnp.clip(self.evolution.damage(r, A), 0.0, self.d_max)
        d = jnp.maximum(d, d_old)
        sigma = self._degrade(elastic, eps_e, d)
        return sigma, jnp.array([r, d])

    def uniaxial_path(self, elastic: IsotropicElasticity, A: Array, r: Array, iters: int = 10,
                      d_max: Optional[float] = None) -> Tuple[Array, Array, Array]:
        """The damaged material under uniaxial stress, parametrised by the threshold ``r``
        (an array): axial strain, axial stress and damage at every ``r``, with
        ``d = d(r, A)`` and no plastic flow (Melro's coupling freezes it once damage has
        started). The degraded stress is linear in the strain, so the lateral strain that
        makes the lateral stress vanish is a ratio of the axial one; the axial strain
        then follows from ``phi(effective stress) = r`` by a scalar Newton iteration.
        ``d_max`` overrides the cap of the model (1.0: the uncapped law)."""
        E = elastic.E
        cap = self.d_max if d_max is None else d_max
        d_of_r = lambda rr: jnp.clip(self.evolution.damage(rr, A), 0.0, cap)

        def point(rr):
            d = d_of_r(rr)
            dd = jnp.minimum(d, 1.0 - 1e-9)          # the ratio is 0/0 at d = 1 exactly
            a = self._degrade(elastic, jnp.diag(jnp.array([1.0, 0.0, 0.0])), dd)[1, 1]
            b = self._degrade(elastic, jnp.diag(jnp.array([0.0, 1.0, 1.0])), dd)[1, 1]
            direction = jnp.diag(jnp.array([1.0, -a / b, -a / b]))

            def r_minus_phi(s, rr, direction):   # decreasing in s, as _implicit_root wants
                eps = s * direction                # (direction is an argument, not closed
                return rr - self.activation.loading_function(elastic.stress(eps), eps)
                                                   #  over: custom_jvp would leak its tracer)

            s0 = self.activation.uniaxial_effective_stress(rr) / E
            s = _implicit_root(r_minus_phi, s0, (rr, direction), iters)
            eps = s * direction
            return s, self._degrade(elastic, eps, d)[0, 0], d

        return jax.vmap(point)(jnp.asarray(r))

    @staticmethod
    def _r_grid(n: int) -> Array:
        """``r = 1 + 10^u``, ``u`` uniform in [-7, 6]: about 0.75 % relative spacing in
        ``r - 1`` everywhere, dense enough both for a brittle law (damage complete within
        ``r - 1 ~ 1e-6``) and for a ductile tail reaching ``r ~ 1e4``."""
        return 1.0 + jnp.logspace(-7.0, 6.0, n)

    def dissipated_energy(self, elastic: IsotropicElasticity, A: Array, path: str = "uniaxial",
                          n: int = 4000) -> Array:
        """Energy per unit volume dissipated by damage along uniaxial tension with the
        parameter ``A`` (the crack band integral, eq. 52).

        ``path="uniaxial"``: the uniaxial-stress response of the damaged material itself
        (:meth:`uniaxial_path`, uncapped ``d``): ``W = psi_onset + int sigma_11 d eps_11 -
        psi_end`` over the softening branch, which is exactly what a one-element tension
        test dissipates (no plastic work).

        ``path="effective"``: the paper's integral ``W = int_1^inf Y dd`` with
        ``Y = s(r)^2 / (2E)``, ``s(r)`` the uniaxial effective stress of the activation.
        It is exact for the ``"stiffness"`` degradation; with the ``"youngs"``
        degradation the effective stress is not uniaxial once ``d > 0``, and the energy
        actually dissipated differs by up to about 20 % (less for brittle, more for
        ductile elements).

        Integrated on a grid of ``r`` from 1 to ``1e6`` (trapezoid, log-spaced in
        ``r - 1``)."""
        r = self._r_grid(n)
        if path == "uniaxial":
            eps, sig, _ = self.uniaxial_path(elastic, A, r, d_max=1.0)
            work = jnp.sum(0.5 * (sig[1:] + sig[:-1]) * jnp.diff(eps))
            return 0.5 * eps[0] * sig[0] + work - 0.5 * eps[-1] * sig[-1]
        if path == "effective":
            s = self.activation.uniaxial_effective_stress(r)
            Y = s ** 2 / (2.0 * elastic.E)
            d = jnp.clip(self.evolution.damage(r, A), 0.0, 1.0)
            return jnp.sum(0.5 * (Y[1:] + Y[:-1]) * jnp.diff(d))
        raise ValueError("path must be 'uniaxial' or 'effective'")


# ============================================================================
# Crack band regularisation
# ============================================================================

def _chunked(fn, x: Array, chunk: int = 512) -> Array:
    """``jax.vmap(fn)(x)`` evaluated ``chunk`` entries at a time (bounded memory)."""
    n = x.shape[0]
    m = -(-n // chunk) * chunk
    xp = jnp.concatenate([x, jnp.full((m - n,), x[0] if n else 0.0, dtype=x.dtype)])
    out = lax.map(jax.vmap(fn), xp.reshape(-1, chunk))
    return out.reshape(-1)[:n]


_W_TABLES: dict = {}


def _dissipation_table(damage, elastic, path, lo, hi, grid):
    """``W(log10 A)`` of the law on a grid, memoised on the (hashable) law."""
    key = (damage, elastic, path, lo, hi, grid)
    try:
        hit = _W_TABLES.get(key)
    except TypeError:                     # unhashable user objects: no memo
        key, hit = None, None
    if hit is None:
        la_grid = jnp.linspace(lo, hi, grid)
        W_grid = _chunked(lambda la: damage.dissipated_energy(elastic, 10.0 ** la, path), la_grid)
        hit = (la_grid, W_grid)
        if key is not None:
            _W_TABLES[key] = hit
    return hit


def crack_band_parameter(damage: DamageModel, elastic: IsotropicElasticity, Gf: float,
                         length, path: str = "uniaxial", log10_bounds=(-6.0, 6.0),
                         grid: int = 1025, refine: int = 0) -> Array:
    """The per-element parameter ``A`` with ``W(A) = Gf / length`` (Bazant's crack band,
    eq. 52): the damage law dissipates the fracture energy over one element width.
    ``length`` may be an array (one entry per element). ``path`` selects the integral
    (:meth:`DamageModel.dissipated_energy`).

    ``W(A)`` is tabulated once (memoised per law) on ``grid`` points of ``log10 A`` in
    ``log10_bounds`` (it must decrease with ``A``) and inverted by monotone cubic
    interpolation of ``log10 A`` against ``log W`` (the table alone matches ``W`` to about
    1e-8); ``refine`` Newton steps per element can follow (costly for many elements).
    Warns when ``Gf / length`` is below what
    the law dissipates at the upper bound of ``A`` (the element is too large for the
    given ``Gf``: the local response would snap back; see :func:`snap_back_length`), or
    above what it dissipates at the lower bound; ``A`` is then clipped to the bound."""
    length = jnp.asarray(length, dtype=float).reshape(-1)
    target = Gf / length
    lo, hi = (float(b) for b in log10_bounds)
    la_grid, W_grid = _dissipation_table(damage, elastic, path, lo, hi, grid)
    if bool(jnp.any(W_grid[-1] > target)):
        bad = int(jnp.sum(W_grid[-1] > target))
        warnings.warn(f"crack_band_parameter: {bad} element(s) are too large for this Gf: "
                      f"Gf / l_e is below what the law dissipates even at A = 1e{hi:g} "
                      f"(the brittle limit, about X_t^2 / 2E; see snap_back_length). "
                      "A is set to the upper bound there (the local response snaps back).")
    if bool(jnp.any(W_grid[0] < target)):
        bad = int(jnp.sum(W_grid[0] < target))
        warnings.warn(f"crack_band_parameter: {bad} element(s) need more dissipation than "
                      f"the law gives at A = 1e{lo:g} (largest ratio "
                      f"{float(jnp.max(target / W_grid[0])):.3g}): too small for this Gf. "
                      "A is set to the lower bound there.")
    # W decreases with A: interpolate log10 A against log W on the finite entries of the
    # table (a law that is not integrable for small A gives inf there), in increasing
    # order of W; PCHIP keeps the inverse monotone
    from scipy.interpolate import PchipInterpolator
    W_np, la_np = onp.asarray(W_grid), onp.asarray(la_grid)
    ok = onp.isfinite(W_np) & (W_np > 0)
    logW, la_ok = onp.log(W_np[ok]), la_np[ok]
    order = onp.argsort(logW)
    logW, la_ok = logW[order], la_ok[order]
    keep = onp.concatenate([[True], onp.diff(logW) > 0])      # strictly increasing
    inverse = PchipInterpolator(logW[keep], la_ok[keep], extrapolate=False)
    la = jnp.asarray(onp.nan_to_num(inverse(onp.clip(onp.log(onp.asarray(target)),
                                                     logW[keep][0], logW[keep][-1]))))

    if refine > 0:
        W_log = lambda la: damage.dissipated_energy(elastic, 10.0 ** la, path)

        def newton(la, tgt):
            def body(_, la):
                w, dw = jax.value_and_grad(W_log)(la)
                dw = jnp.where(jnp.abs(dw) < 1e-300, -1e-300, dw)
                return jnp.clip(la - (w - tgt) / dw, lo, hi)
            return lax.fori_loop(0, refine, body, la)

        la = _chunked_pairs(newton, la, target)
    return 10.0 ** la


def _chunked_pairs(fn, a: Array, b: Array, chunk: int = 512) -> Array:
    n = a.shape[0]
    m = -(-n // chunk) * chunk
    pad = lambda x: jnp.concatenate([x, jnp.full((m - n,), x[0], dtype=x.dtype)])
    out = lax.map(lambda ab: jax.vmap(fn)(ab[0], ab[1]),
                  (pad(a).reshape(-1, chunk), pad(b).reshape(-1, chunk)))
    return out.reshape(-1)[:n]


def snap_back_length(elastic: IsotropicElasticity, X_t: float, Gf: float) -> float:
    """Largest element size without snap-back of the local tensile response,
    ``2 Gf E / X_t^2`` (eq. 63)."""
    return 2.0 * Gf * elastic.E / X_t ** 2


# ============================================================================
# The material: elasticity + plasticity + damage
# ============================================================================

@dataclass(frozen=True)
class DamagePlasticity:
    """A CDM material at one integration point.

    ``update(eps, state, A)`` runs the elastic predictor, the plastic corrector of
    ``plasticity`` and the damage update of ``damage`` (Table 1 of Melro et al.) and
    returns the stress and the new state. With ``freeze_plasticity_after_damage`` (the
    paper's step (ii)) no plastic flow happens at a point whose damage has started.

    State layout: ``[plasticity state, damage state]``.
    """

    elastic: IsotropicElasticity
    plasticity: PlasticityModel = field(default_factory=NoPlasticity)
    damage: Optional[DamageModel] = None
    freeze_plasticity_after_damage: bool = True

    @property
    def n_state(self) -> int:
        return self.plasticity.n_state + (self.damage.n_state if self.damage else 0)

    @property
    def needs_regularisation(self) -> bool:
        return self.damage is not None

    def state_names(self) -> Tuple[str, ...]:
        return self.plasticity.state_names() + (self.damage.state_names() if self.damage else ())

    def initial_state(self) -> Array:
        parts = [self.plasticity.initial_state()]
        if self.damage is not None:
            parts.append(self.damage.initial_state())
        return jnp.concatenate(parts) if parts else jnp.zeros((0,))

    def split_state(self, state: Array) -> Tuple[Array, Array]:
        n = self.plasticity.n_state
        return state[:n], state[n:]

    def damage_variable(self, state: Array) -> Array:
        return state[-1] if self.damage is not None else jnp.zeros(())

    def update(self, eps: Array, state: Array, A: Optional[Array] = None) -> Tuple[Array, Array]:
        """Stress and new state from the strain (3x3, or 2x2 plane strain) and the state
        of the last converged step."""
        eps = _embed(jnp.asarray(eps))
        sp, sd = self.split_state(state)
        eps_e_trial = eps - self.plasticity.plastic_strain(sp)
        sp_new = self.plasticity.return_map(eps_e_trial, sp, self.elastic)
        if self.damage is not None and self.freeze_plasticity_after_damage:
            sp_new = jnp.where(sd[1] > 0.0, sp, sp_new)
        eps_e = eps - self.plasticity.plastic_strain(sp_new)
        if self.damage is None:
            return self.elastic.stress(eps_e), sp_new
        if A is None:
            raise ValueError("a damage model needs the regularisation parameter A")
        sigma, sd_new = self.damage.update(self.elastic, eps_e, sd, jnp.asarray(A))
        return sigma, jnp.concatenate([sp_new, sd_new])

    def stress(self, eps: Array, state: Array, A: Optional[Array] = None) -> Array:
        return self.update(eps, state, A)[0]


def melro_epoxy(E: float, nu: float, nu_p: float, X_t: float, X_c: float,
                sigma_t: Hardening, sigma_c: Hardening, d_max: float = 1.0 - 1e-6,
                newton_iters: int = 60) -> DamagePlasticity:
    """The complete Melro et al. (2013) epoxy law: paraboloidal plasticity with the
    hardening curves ``sigma_t``, ``sigma_c``, paraboloidal activation in ``X_t``, ``X_c``,
    the evolution law of eq. 53 and the Young's-modulus degradation."""
    return DamagePlasticity(
        elastic=IsotropicElasticity(E, nu),
        plasticity=ParaboloidalPlasticity(sigma_t, sigma_c, nu_p, newton_iters),
        damage=DamageModel(ParaboloidalActivation(X_t, X_c), MelroEvolution(), "youngs", d_max),
    )


# ============================================================================
# Point-level drivers
# ============================================================================

def integrate_strain_path(material: DamagePlasticity, strains: Array, A=None,
                          state0: Optional[Array] = None) -> Tuple[Array, Array]:
    """Stress and state along a prescribed strain history ``strains`` (n, 3, 3)."""
    state0 = material.initial_state() if state0 is None else state0

    def step(state, eps):
        sigma, new = material.update(eps, state, A)
        return new, (sigma, new)

    _, (sig, st) = lax.scan(step, state0, jnp.asarray(strains))
    return sig, st


def uniaxial_stress_path(material: DamagePlasticity, eps_axial: Array, A=None, axis: int = 0,
                         state0: Optional[Array] = None, iters: int = 20
                         ) -> Tuple[Array, Array, Array]:
    """Uniaxial *stress* history: the strain along ``axis`` is prescribed and the two
    lateral normal strains are found (Newton, ``iters`` steps) so the lateral stresses
    vanish. Returns the stress (n, 3, 3), the state (n, n_state) and the strain
    (n, 3, 3)."""
    state0 = material.initial_state() if state0 is None else state0
    lat = [i for i in range(3) if i != axis]

    def strain(e_ax, e_lat):
        return jnp.diag(jnp.zeros(3).at[axis].set(e_ax).at[lat[0]].set(e_lat[0]).at[lat[1]].set(e_lat[1]))

    def step(carry, e_ax):
        state, e_lat = carry

        def lateral_stress(el):
            s = material.stress(strain(e_ax, el), state, A)
            return jnp.array([s[lat[0], lat[0]], s[lat[1], lat[1]]])

        def newton(_, el):
            f, Jm = lateral_stress(el), jax.jacfwd(lateral_stress)(el)
            return el - jnp.linalg.solve(Jm, f)

        e_lat = lax.fori_loop(0, iters, newton, e_lat)
        eps = strain(e_ax, e_lat)
        sigma, new = material.update(eps, state, A)
        return (new, e_lat), (sigma, new, eps)

    _, out = lax.scan(step, (state0, jnp.zeros(2)), jnp.asarray(eps_axial))
    return out


# ============================================================================
# Finite-strain kinematics
# ============================================================================

KINEMATICS = ("small", "green_lagrange", "logarithmic")


def deformation_gradient(u_grad: Array) -> Array:
    """``F = I + grad u`` as 3x3 (a 2x2 gradient is plane strain: ``F_33 = 1``)."""
    d = u_grad.shape[0]
    return _I3.at[:d, :d].add(u_grad)


def sqrt_spd(C: Array, iters: int = 8) -> Array:
    """Square root of a symmetric positive definite 3x3 by the Denman-Beavers iteration
    (``iters`` steps, quadratic convergence: 6 steps reach machine precision for
    eigenvalues between 1/16 and 16). Rational in ``C``: differentiable everywhere."""
    Y, Z = C, _I3
    for _ in range(iters):
        Y, Z = 0.5 * (Y + jnp.linalg.inv(Z)), 0.5 * (Z + jnp.linalg.inv(Y))
    return Y


def log_spd(C: Array, roots: int = 3, terms: int = 8) -> Array:
    """``ln C`` of a symmetric positive definite 3x3 by inverse scaling and squaring:
    ``roots`` square roots (:func:`sqrt_spd`), then the Gregory series
    ``ln X = 2 sum_{k odd} Z^k / k`` with ``Z = (X - I)(X + I)^{-1}`` (``terms`` terms),
    and ``ln C = 2^roots ln X``. Rational in ``C``, so AD differentiates it to any order
    everywhere, including at ``C = I`` and at repeated eigenvalues, where the derivative
    of an eigendecomposition does not exist. Accurate to about 1e-13 for eigenvalues
    between 1/16 and 16 (stretches 1/4 to 4) with the defaults."""
    X = C
    for _ in range(roots):
        X = sqrt_spd(X)
    Z = (X - _I3) @ jnp.linalg.inv(X + _I3)
    Z2 = Z @ Z
    term, acc = Z, Z
    for k in range(3, 2 * terms, 2):
        term = term @ Z2
        acc = acc + term / k
    return 2.0 ** (roots + 1) * acc


def strain_measure(u_grad: Array, kinematics: str = "small") -> Array:
    """The strain the law is driven with, 3x3: ``sym(grad u)``, the Green-Lagrange
    strain or the Lagrangian logarithmic (Hencky) strain ``ln(C) / 2``."""
    if kinematics == "small":
        return sym(_embed(u_grad))
    F = deformation_gradient(u_grad)
    C = F.T @ F
    if kinematics == "green_lagrange":
        return 0.5 * (C - _I3)
    if kinematics == "logarithmic":
        return 0.5 * log_spd(C)
    raise ValueError(f"kinematics must be one of {KINEMATICS}, got {kinematics!r}")


def first_piola_kirchhoff(u_grad: Array, stress_of_strain: Callable[[Array], Array],
                          kinematics: str = "small") -> Array:
    """The stress the weak form of feax wants (3x3) from the small-strain law
    ``stress_of_strain(eps)`` driven with the strain of ``kinematics``: the Cauchy
    stress (``"small"``); ``P = F S`` with ``S`` the law's stress at the Green-Lagrange
    strain; ``P = F S`` with ``S = 2 T : dE_H/dC``, ``T`` the law's stress at the
    logarithmic strain (the pull-back is the vector-Jacobian product of ``ln C``)."""
    if kinematics == "small":
        return stress_of_strain(sym(_embed(u_grad)))
    F = deformation_gradient(u_grad)
    C = F.T @ F
    if kinematics == "green_lagrange":
        return F @ stress_of_strain(0.5 * (C - _I3))
    if kinematics == "logarithmic":
        E_H, pull_back = jax.vjp(lambda c: 0.5 * log_spd(c), C)
        T = stress_of_strain(E_H)
        G, = pull_back(T)                 # G : dC = T : dE_H for any dC
        return F @ (G + G.T)              # S = 2 sym(G); only sym(dC) is reachable
    raise ValueError(f"kinematics must be one of {KINEMATICS}, got {kinematics!r}")


# ============================================================================
# The feax Problem
# ============================================================================

class CDMProblem(Problem):
    """Solid with a :class:`DamagePlasticity` law. ``dim=3``, or ``dim=2`` for plane
    strain. ``kinematics`` (see the module docstring): ``"small"`` (the default),
    ``"green_lagrange"`` or ``"logarithmic"``. Volume variables: ``(state, A)`` with
    ``state`` of shape ``(num_cells, num_quads, n_state)`` and ``A`` of shape
    ``(num_cells,)`` (``A`` only with a damage model)."""

    def custom_init(self, material: DamagePlasticity, kinematics: str = "small"):
        if kinematics not in KINEMATICS:
            raise ValueError(f"kinematics must be one of {KINEMATICS}, got {kinematics!r}")
        self.material = material
        self.kinematics = kinematics

    def get_tensor_map(self):
        material, dim, kin = self.material, self.dim, self.kinematics

        def stress(u_grad, state, *cell_params):
            A = cell_params[0] if cell_params else None
            P = first_piola_kirchhoff(u_grad, lambda e: material.stress(e, state, A), kin)
            return P[:dim, :dim]

        return stress

    # -- state and parameters -------------------------------------------------
    @property
    def num_quads(self) -> int:
        return self.fes[0].num_quads

    def initial_state(self) -> Array:
        s0 = self.material.initial_state()
        return jnp.broadcast_to(s0, (self.num_cells, self.num_quads, s0.shape[0]))

    def characteristic_length(self) -> Array:
        """Per-element length ``volume ** (1/dim)`` (``area ** 1/2`` in 2D)."""
        vol = jnp.sum(self.fes[0].JxW, axis=1)
        return vol ** (1.0 / self.dim)

    def regularisation_parameter(self, Gf: float, length=None, path: str = "uniaxial") -> Array:
        """Per-element ``A`` for the fracture energy ``Gf`` (crack band on the element
        sizes, or on ``length`` per element); see :func:`crack_band_parameter`."""
        if self.material.damage is None:
            raise ValueError("the material has no damage model")
        le = self.characteristic_length() if length is None else jnp.asarray(length)
        return crack_band_parameter(self.material.damage, self.material.elastic, Gf, le, path)

    def initial_params(self, Gf: Optional[float] = None, A=None, *extra,
                       path: str = "uniaxial") -> TracedParams:
        """``TracedParams`` of the initial state, with ``A`` from ``Gf`` (crack band on the
        element sizes) or given per element."""
        vols = [self.initial_state()]
        if self.material.damage is not None:
            if A is None:
                if Gf is None:
                    raise ValueError("give Gf (crack band) or A per element")
                A = self.regularisation_parameter(Gf, path=path)
            A = jnp.broadcast_to(jnp.asarray(A, dtype=float), (self.num_cells,))
            vols.append(A)
        return TracedParams(volume_vars=tuple(vols) + tuple(extra))

    def internal_force(self, sol, traced_params: TracedParams) -> Array:
        """The flat internal force vector ``f_int(sol)`` (the raw residual, no boundary
        conditions applied): summed over the constrained DOFs of a face it is the
        reaction on that face."""
        from feax.assembler import get_res
        dofs = sol.dofs if hasattr(sol, "dofs") else sol
        res = get_res(self, self.unflatten_fn_sol_list(dofs), traced_params)
        return jax.flatten_util.ravel_pytree(res)[0]

    def displacement_gradients(self, sol) -> Array:
        """``grad u`` at the quadrature points, ``(num_cells, num_quads, dim, dim)``."""
        u = sol.field(0) if hasattr(sol, "field") else self.unflatten_fn_sol_list(sol)[0]
        return self.fes[0].sol_to_grad(u)

    def strains(self, sol) -> Array:
        """The strain the law is driven with (small, Green-Lagrange or logarithmic, by
        ``kinematics``) at the quadrature points, ``(num_cells, num_quads, 3, 3)``."""
        grads = self.displacement_gradients(sol)
        return jax.vmap(jax.vmap(lambda g: strain_measure(g, self.kinematics)))(grads)

    def evaluate(self, sol, traced_params: TracedParams) -> Tuple[Array, Array]:
        """The law's stress ``(num_cells, num_quads, 3, 3)`` and new state at every
        quadrature point for the solution ``sol`` with the frozen state of
        ``traced_params``. The stress is the one conjugate to :meth:`strains`: Cauchy
        (``"small"``), second Piola-Kirchhoff (``"green_lagrange"``) or the rotated
        Kirchhoff stress (``"logarithmic"``); see :meth:`cauchy_stress`."""
        eps = self.strains(sol)
        state = traced_params.volume_vars[0]
        cp = traced_params.volume_vars[1:]
        if self.material.damage is not None:
            A = cp[0]
            per_quad = jax.vmap(lambda e, s, a: self.material.update(e, s, a), (0, 0, None))
            return jax.vmap(per_quad)(eps, state, A)
        per_quad = jax.vmap(lambda e, s: self.material.update(e, s, None))
        return jax.vmap(per_quad)(eps, state)

    def cauchy_stress(self, sol, traced_params: TracedParams) -> Array:
        """The Cauchy stress ``(num_cells, num_quads, 3, 3)`` at every quadrature point:
        ``P F^T / J`` with ``P`` the stress of the tensor map (for ``"small"`` the law's
        stress itself)."""
        state = traced_params.volume_vars[0]
        cp = traced_params.volume_vars[1:]
        A = cp[0] if self.material.damage is not None else None
        kin = self.kinematics

        def point(g, s, a):
            P = first_piola_kirchhoff(g, lambda e: self.material.stress(e, s, a), kin)
            if kin == "small":
                return P
            F = deformation_gradient(g)
            return P @ F.T / jnp.linalg.det(F)

        grads = self.displacement_gradients(sol)
        per_cell = jax.vmap(point, (0, 0, None))
        return jax.vmap(per_cell)(grads, state, A)

    def update_state(self, sol, traced_params: TracedParams) -> TracedParams:
        """Commit the state at the converged ``sol`` (the start of the next step)."""
        _, new_state = self.evaluate(sol, traced_params)
        return traced_params.replace_volume_var(0, new_state)

    def state_field(self, traced_params: TracedParams, name: str, reduce: str = "mean") -> Array:
        """A state component by name, per element (``reduce``: ``"mean"`` or ``"max"``
        over the quadrature points)."""
        names = self.material.state_names()
        if name not in names:
            raise KeyError(f"unknown state {name!r}; have {names}")
        v = traced_params.volume_vars[0][..., names.index(name)]
        return jnp.max(v, axis=1) if reduce == "max" else jnp.mean(v, axis=1)


def cdm_problem(mesh, material: DamagePlasticity, ele_type: str = "HEX8", dim: int = 3,
                kinematics: str = "small", problem_cls=CDMProblem, **kwargs) -> CDMProblem:
    """Build a :class:`CDMProblem` (or a subclass) for ``material`` on ``mesh`` with the
    given ``kinematics`` (``"small"``, ``"green_lagrange"`` or ``"logarithmic"``)."""
    if not issubclass(problem_cls, CDMProblem):
        raise TypeError("problem_cls must subclass CDMProblem")
    return problem_cls(mesh=mesh, vec=dim, dim=dim, ele_type=ele_type,
                       additional_info=(material, kinematics), **kwargs)


__all__ = [
    "IsotropicElasticity",
    "Hardening", "tabulated_hardening", "linear_hardening", "voce_hardening",
    "PlasticityModel", "NoPlasticity", "ParaboloidalPlasticity",
    "DamageActivation", "ParaboloidalActivation", "MaxPrincipalStressActivation",
    "DamageEvolution", "MelroEvolution", "ExponentialEvolution",
    "DamageModel", "crack_band_parameter", "snap_back_length",
    "DamagePlasticity", "melro_epoxy",
    "integrate_strain_path", "uniaxial_stress_path",
    "CDMProblem", "cdm_problem",
    "KINEMATICS", "deformation_gradient", "sqrt_spd", "log_spd", "strain_measure",
    "first_piola_kirchhoff",
    "sym", "dev", "J2", "to_voigt", "from_voigt",
]
