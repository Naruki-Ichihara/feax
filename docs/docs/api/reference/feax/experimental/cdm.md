---
sidebar_label: cdm
title: feax.experimental.cdm
---

Continuum damage mechanics (CDM) at the integration point, coupled to a feax Problem.

A CDM material here is a small-strain constitutive law with *history*: the stress at
an integration point depends on the strain and on internal variables (plastic strain,
hardening variable, damage threshold, damage) carried from the previous converged
step. The module separates the law into exchangeable parts, each an abstract class a
user can implement:

* :class:`IsotropicElasticity` — the undamaged elastic law;
* :class:`PlasticityModel` — the plastic corrector (return mapping) and its state.
  :class:`ParaboloidalPlasticity` is the pressure-dependent model of Melro et al.
  (IJSS 50, 2013): Tschoegl&#x27;s paraboloidal yield surface in the tensile and compressive
  yield stresses, a non-associative flow potential set by the plastic Poisson&#x27;s ratio,
  and two hardening curves. :class:`NoPlasticity` for elastic-damage laws;
* :class:`DamageActivation` — the loading function ``phi`` of the effective stress
  (damage starts at ``phi = 1``; the threshold ``r = max(1, max_t phi)`` is explicit,
  Simo–Ju). :class:`PlasticityModel`1 (Melro, eq. 44, with the tensile and
  compressive strengths) and :class:`PlasticityModel`2 (Rankine);
* :class:`PlasticityModel`3 — the damage variable ``d(r, A)``; ``A`` is the per-element
  parameter that the crack band regularization sets from the fracture energy and the
  element size. :class:`PlasticityModel`8 (eq. 53) and :class:`PlasticityModel`9;
* :class:`ParaboloidalPlasticity`0 — activation + evolution + how ``d`` degrades the stiffness
  (``&quot;youngs&quot;``: Melro&#x27;s compliance, ``E`` and ``G`` scaled by ``1 - d`` with the
  Poisson terms untouched; ``&quot;stiffness&quot;``: the classical ``(1 - d) C0``);
* :class:`NoPlasticity`5 — the material: elasticity, an optional plasticity and an
  optional damage model, with the Melro coupling (plastic flow stops once damage has
  started, so the crack band energy is dissipated by damage alone).

Everything is a pure JAX function of ``(strain, state_old, A)``; the Newton iteration
of the return mapping is a fixed trip-count loop with implicit differentiation, so the
consistent tangent is the forward-mode derivative feax takes of the tensor map, and the
law composes with ``jit``, ``vmap`` and ``grad``.

:class:`DamageActivation`4 is the feax Problem: the per-quadrature-point state and the
per-element ``A`` are volume variables of its :class:`DamageActivation`7. Inside a load
step the state of the last converged step is frozen; after the Newton solve
:meth:`DamageActivation`8 commits the new state::

    material = melro_epoxy(E=3760., nu=0.39, nu_p=0.3, X_t=93., X_c=124., Gf=0.09,
                           sigma_t=tabulated_hardening(...), sigma_c=tabulated_hardening(...))
    problem = cdm_problem(mesh, material)
    tp = problem.initial_params(Gf=0.09)          # state = 0, A from the element sizes
    solver = fe.create_solver(problem, bc, ..., newton_options=..., symmetric_elimination=False)
    for step in range(n):
        sol = solver(tp, sol, bc=bc.replace_vals(vals[step]))
        tp = problem.update_state(sol, tp)

Point-level drivers (:func:`DamageActivation`9, :func:``0) run the
same law on a strain history without a mesh, for calibration and tests.

Finite strains
--------------
The law is written in small strains, but :class:`DamageActivation`4 can drive it with a
finite-strain measure (``kinematics``): the weak form of feax is total Lagrangian (the
tensor map takes ``grad u`` on the reference configuration and returns the first
Piola-Kirchhoff stress), so the material is kept and only the strain going in and the
stress coming out are transformed:

* ``&quot;small&quot;``: ``eps = sym(grad u)``, the returned stress is the Cauchy stress;
* ``&quot;green_lagrange&quot;``: ``eps = E = (F^T F - I) / 2``, the law gives the second
  Piola-Kirchhoff stress ``S`` and ``P = F S`` (the St. Venant-Kirchhoff extension:
  exact for large rotations, the law itself is meant for moderate strains);
* ``&quot;logarithmic&quot;``: ``eps = E_H = ln(C) / 2`` (the Lagrangian Hencky strain), the law
  gives the conjugate stress ``T`` (the rotated Kirchhoff stress for an isotropic law)
  and ``S = 2 T : dE_H/dC``, ``P = F S`` (the logarithmic strain space framework of
  Miehe, Apel and Lambrecht, 2002: the additive plastic split and the isotropic damage
  keep their meaning at large strains). ``ln C`` is :func:``0, a rational
  approximation that AD differentiates at repeated eigenvalues, where the derivative of
  an eigendecomposition is not defined.

In both finite-strain settings the crack band uses the reference element size and the
energies are per reference volume.

#### sym

```python
def sym(h: Array) -> Array
```

Symmetric part of a 3x3 tensor.

#### J2

```python
def J2(a: Array) -> Array
```

Second invariant of the deviator, ``J2 = S:S / 2``.

#### to\_voigt

```python
def to_voigt(a: Array) -> Array
```

Symmetric 3x3 -&gt; 6-vector (11, 22, 33, 23, 13, 12), tensor components.

#### from\_voigt

```python
def from_voigt(v: Array) -> Array
```

6-vector (11, 22, 33, 23, 13, 12) -&gt; symmetric 3x3.

## IsotropicElasticity Objects

```python
@dataclass(frozen=True)
class IsotropicElasticity()
```

Linear isotropic elasticity, ``sigma = lam tr(eps) I + 2 mu eps``.

#### strain

```python
def strain(sigma: Array) -> Array
```

Compliance: ``eps = (1 + nu)/E sigma - nu/E tr(sigma) I``.

#### tabulated\_hardening

```python
def tabulated_hardening(eps_p: Sequence[float],
                        sigma: Sequence[float]) -> Hardening
```

Piecewise-linear yield stress over the equivalent plastic strain, constant
beyond the last point (the paper&#x27;s piece-wise hardening functions, eq. 16).

#### linear\_hardening

```python
def linear_hardening(sigma_0: float, H: float = 0.0) -> Hardening
```

``sigma_0 + H eps_p`` (``H = 0``: perfect plasticity).

#### voce\_hardening

```python
def voce_hardening(sigma_0: float,
                   sigma_inf: float,
                   b: float,
                   H: float = 0.0) -> Hardening
```

Saturating ``sigma_inf - (sigma_inf - sigma_0) exp(-b eps_p) + H eps_p``.

## PlasticityModel Objects

```python
class PlasticityModel(ABC)
```

The plastic part of a CDM law: a state vector and a return mapping.

Subclasses define a flat state of ``n_state`` entries holding at least the plastic
strain, and :meth:`return_map`, the plastic corrector: given the trial elastic strain
``eps - eps_p_old`` and the old state it returns the new state. Everything must be
pure JAX (traceable, ``vmap``-able over integration points).

#### initial\_state

```python
@abstractmethod
def initial_state() -> Array
```

Initial state, shape ``(n_state,)``.

#### plastic\_strain

```python
@abstractmethod
def plastic_strain(state: Array) -> Array
```

Plastic strain tensor (3x3) held in the state.

#### return\_map

```python
@abstractmethod
def return_map(eps_e_trial: Array, state: Array,
               elastic: IsotropicElasticity) -> Array
```

New state after the plastic corrector; unchanged when the trial state is elastic.

#### equivalent\_plastic\_strain

```python
def equivalent_plastic_strain(state: Array) -> Array
```

Equivalent plastic strain (0 when the model does not define one).

## NoPlasticity Objects

```python
class NoPlasticity(PlasticityModel)
```

No plastic flow (elastic-damage laws).

## ParaboloidalPlasticity Objects

```python
@dataclass(frozen=True)
class ParaboloidalPlasticity(PlasticityModel)
```

Melro&#x27;s pressure-dependent plasticity (Melro et al. 2013, Sections 2.2-2.4).

Yield function (Tschoegl&#x27;s paraboloid, eq. 3)::

    Phi = 6 J2 + 2 I1 (sigma_c - sigma_t) - 2 sigma_c sigma_t

non-associative flow potential ``g = sigma_vm^2 + alpha p^2`` with
``alpha = 9/2 (1 - 2 nu_p) / (1 + nu_p)`` from the plastic Poisson&#x27;s ratio (eq. 13),
both yield stresses hardening with the equivalent plastic strain
``d eps_p_eq = sqrt(k dEp:dEp)``, ``k = 1 / (1 + 2 nu_p^2)`` (eqs. 16-18).

The return mapping is the paper&#x27;s: the deviatoric and volumetric trial stresses are
scaled by ``1 + 6 G dgamma`` and ``1 + 2 K alpha dgamma`` (eqs. 23-24), so the
corrector is one scalar equation in ``dgamma`` (eq. 26), solved by Newton.

State: plastic strain (6, Voigt tensor components) and the equivalent plastic strain.

Parameters
----------
- **nu_p** (*float*): Plastic Poisson&#x27;s ratio (0.5: isochoric flow).
- **newton_iters** (*int*): Trip count of the scalar Newton iteration of the return mapping.


#### yield\_function

```python
def yield_function(sigma: Array, eps_p_eq: Array) -> Array
```

``Phi(sigma, eps_p_eq)`` of eq. 3; the material yields when ``Phi &gt; 0``.

#### shear\_yield\_stress

```python
def shear_yield_stress(eps_p_eq: Array = 0.0) -> Array
```

Pure-shear yield stress ``sqrt(sigma_c sigma_t / 3)`` implied by the surface.

## DamageActivation Objects

```python
class DamageActivation(ABC)
```

Loading function ``phi(sigma_eff, eps_e)``: damage starts when ``phi`` first
reaches 1 and the threshold is ``r = max(1, max over the history of phi)``.

#### loading\_function

```python
@abstractmethod
def loading_function(sigma_eff: Array, eps_e: Array) -> Array
```

``phi`` from the effective (undamaged) stress and the elastic strain.

#### uniaxial\_effective\_stress

```python
def uniaxial_effective_stress(r: Array) -> Array
```

Effective tensile stress ``s`` with ``phi(s e1 x e1) = r`` (the uniaxial
tension path along which the crack band energy is integrated). The default
inverts ``phi`` numerically; override with a closed form when there is one.

## ParaboloidalActivation Objects

```python
@dataclass(frozen=True)
class ParaboloidalActivation(DamageActivation)
```

Melro&#x27;s damage activation (eq. 44) in the final strengths ``X_t`` and ``X_c``::

phi = 3 J2~ / (X_c X_t) + I1~ (X_c - X_t) / (X_c X_t)

## MaxPrincipalStressActivation Objects

```python
@dataclass(frozen=True)
class MaxPrincipalStressActivation(DamageActivation)
```

Rankine: ``phi = &lt;sigma_1&gt; / X_t`` (tensile principal effective stress).

## DamageEvolution Objects

```python
class DamageEvolution(ABC)
```

Damage variable ``d(r, A)`` of the threshold ``r &gt;= 1`` and the regularization
parameter ``A`` (one per element, from :func:`crack_band_parameter`). Must give
``d(1, A) = 0``, ``d -&gt; 1`` as ``r -&gt; inf``, be non-decreasing in ``r`` and
dissipate less for larger ``A`` (so the crack band bisection is monotone).

## MelroEvolution Objects

```python
class MelroEvolution(DamageEvolution)
```

Melro&#x27;s law (eq. 53)::

d = 1 - exp(A (3 - sqrt(7 + 2 r^2))) / (sqrt(7 + 2 r^2) - 2)

## ExponentialEvolution Objects

```python
class ExponentialEvolution(DamageEvolution)
```

Classical exponential softening ``d = 1 - exp(-A (r - 1)) / r``.

## DamageModel Objects

```python
@dataclass(frozen=True)
class DamageModel()
```

Isotropic damage with one variable: an activation, an evolution law and the
degradation of the stiffness. State: ``(r, d)``.

Parameters
----------
- **activation** (*DamageActivation*)
- **evolution** (*DamageEvolution*)
- **degradation** (*str or callable*): ``&quot;youngs&quot;`` (Melro) or ``&quot;stiffness&quot;`` (``(1 - d) C0``), or a callable ``(elastic, eps_e, d) -&gt; sigma``.
- **d_max** (*float*): Cap on ``d`` that keeps a residual stiffness for the solver.


#### update

```python
def update(elastic: IsotropicElasticity, eps_e: Array, state: Array,
           A: Array) -> Tuple[Array, Array]
```

Explicit (strain-driven) damage update: ``r = max(r_old, phi)``,
``d = max(d_old, d(r, A))`` and the degraded stress of the elastic strain.

#### uniaxial\_path

```python
def uniaxial_path(elastic: IsotropicElasticity,
                  A: Array,
                  r: Array,
                  iters: int = 10,
                  d_max: Optional[float] = None) -> Tuple[Array, Array, Array]
```

The damaged material under uniaxial stress, parametrized by the threshold ``r``
(an array): axial strain, axial stress and damage at every ``r``, with
``d = d(r, A)`` and no plastic flow (Melro&#x27;s coupling freezes it once damage has
started). The degraded stress is linear in the strain, so the lateral strain that
makes the lateral stress vanish is a ratio of the axial one; the axial strain
then follows from ``phi(effective stress) = r`` by a scalar Newton iteration.
``d_max`` overrides the cap of the model (1.0: the uncapped law).

#### dissipated\_energy

```python
def dissipated_energy(elastic: IsotropicElasticity,
                      A: Array,
                      path: str = "uniaxial",
                      n: int = 4000) -> Array
```

Energy per unit volume dissipated by damage along uniaxial tension with the
parameter ``A`` (the crack band integral, eq. 52).

``path=&quot;uniaxial&quot;``: the uniaxial-stress response of the damaged material itself
(:meth:`uniaxial_path`, uncapped ``d``): ``W = psi_onset + int sigma_11 d eps_11 -
psi_end`` over the softening branch, which is exactly what a one-element tension
test dissipates (no plastic work).

``path=&quot;effective&quot;``: the paper&#x27;s integral ``W = int_1^inf Y dd`` with
``Y = s(r)^2 / (2E)``, ``s(r)`` the uniaxial effective stress of the activation.
It is exact for the ``&quot;stiffness&quot;`` degradation; with the ``&quot;youngs&quot;``
degradation the effective stress is not uniaxial once ``d &gt; 0``, and the energy
actually dissipated differs by up to about 20 % (less for brittle, more for
ductile elements).

Integrated on a grid of ``r`` from 1 to ``1e6`` (trapezoid, log-spaced in
``r - 1``).

#### crack\_band\_parameter

```python
def crack_band_parameter(damage: DamageModel,
                         elastic: IsotropicElasticity,
                         Gf: float,
                         length,
                         path: str = "uniaxial",
                         log10_bounds=(-6.0, 6.0),
                         grid: int = 1025,
                         refine: int = 0) -> Array
```

The per-element parameter ``A`` with ``W(A) = Gf / length`` (Bazant&#x27;s crack band,
eq. 52): the damage law dissipates the fracture energy over one element width.
``length`` may be an array (one entry per element). ``path`` selects the integral
(:meth:`DamageModel.dissipated_energy`).

``W(A)`` is tabulated once (memoized per law) on ``grid`` points of ``log10 A`` in
``log10_bounds`` (it must decrease with ``A``) and inverted by monotone cubic
interpolation of ``log10 A`` against ``log W`` (the table alone matches ``W`` to about
1e-8); ``refine`` Newton steps per element can follow (costly for many elements).
Warns when ``Gf / length`` is below what
the law dissipates at the upper bound of ``A`` (the element is too large for the
given ``Gf``: the local response would snap back; see :func:``3), or
above what it dissipates at the lower bound; ``A`` is then clipped to the bound.

#### snap\_back\_length

```python
def snap_back_length(elastic: IsotropicElasticity, X_t: float,
                     Gf: float) -> float
```

Largest element size without snap-back of the local tensile response,
``2 Gf E / X_t^2`` (eq. 63).

## DamagePlasticity Objects

```python
@dataclass(frozen=True)
class DamagePlasticity()
```

A CDM material at one integration point.

``update(eps, state, A)`` runs the elastic predictor, the plastic corrector of
``plasticity`` and the damage update of ``damage`` (Table 1 of Melro et al.) and
returns the stress and the new state. With ``freeze_plasticity_after_damage`` (the
paper&#x27;s step (ii)) no plastic flow happens at a point whose damage has started.

State layout: ``[plasticity state, damage state]``.

#### update

```python
def update(eps: Array,
           state: Array,
           A: Optional[Array] = None) -> Tuple[Array, Array]
```

Stress and new state from the strain (3x3, or 2x2 plane strain) and the state
of the last converged step.

#### melro\_epoxy

```python
def melro_epoxy(E: float,
                nu: float,
                nu_p: float,
                X_t: float,
                X_c: float,
                sigma_t: Hardening,
                sigma_c: Hardening,
                d_max: float = 1.0 - 1e-6,
                newton_iters: int = 60) -> DamagePlasticity
```

The complete Melro et al. (2013) epoxy law: paraboloidal plasticity with the
hardening curves ``sigma_t``, ``sigma_c``, paraboloidal activation in ``X_t``, ``X_c``,
the evolution law of eq. 53 and the Young&#x27;s-modulus degradation.

#### integrate\_strain\_path

```python
def integrate_strain_path(
        material: DamagePlasticity,
        strains: Array,
        A=None,
        state0: Optional[Array] = None) -> Tuple[Array, Array]
```

Stress and state along a prescribed strain history ``strains`` (n, 3, 3).

#### uniaxial\_stress\_path

```python
def uniaxial_stress_path(material: DamagePlasticity,
                         eps_axial: Array,
                         A=None,
                         axis: int = 0,
                         state0: Optional[Array] = None,
                         iters: int = 20) -> Tuple[Array, Array, Array]
```

Uniaxial *stress* history: the strain along ``axis`` is prescribed and the two
lateral normal strains are found (Newton, ``iters`` steps) so the lateral stresses
vanish. Returns the stress (n, 3, 3), the state (n, n_state) and the strain
(n, 3, 3).

#### deformation\_gradient

```python
def deformation_gradient(u_grad: Array) -> Array
```

``F = I + grad u`` as 3x3 (a 2x2 gradient is plane strain: ``F_33 = 1``).

#### sqrt\_spd

```python
def sqrt_spd(C: Array, iters: int = 8) -> Array
```

Square root of a symmetric positive definite 3x3 by the Denman-Beavers iteration
(``iters`` steps, quadratic convergence: 6 steps reach machine precision for
eigenvalues between 1/16 and 16). Rational in ``C``: differentiable everywhere.

#### log\_spd

```python
def log_spd(C: Array, roots: int = 3, terms: int = 8) -> Array
```

``ln C`` of a symmetric positive definite 3x3 by inverse scaling and squaring:
``roots`` square roots (:func:`sqrt_spd`), then the Gregory series
``ln X = 2 sum_{`k odd`} Z^k / k`` with ``Z = (X - I)(X + I)^{`-1`}`` (``terms`` terms),
and ``ln C = 2^roots ln X``. Rational in ``C``, so AD differentiates it to any order
everywhere, including at ``C = I`` and at repeated eigenvalues, where the derivative
of an eigendecomposition does not exist. Accurate to about 1e-13 for eigenvalues
between 1/16 and 16 (stretches 1/4 to 4) with the defaults.

#### strain\_measure

```python
def strain_measure(u_grad: Array, kinematics: str = "small") -> Array
```

The strain the law is driven with, 3x3: ``sym(grad u)``, the Green-Lagrange
strain or the Lagrangian logarithmic (Hencky) strain ``ln(C) / 2``.

#### first\_piola\_kirchhoff

```python
def first_piola_kirchhoff(u_grad: Array,
                          stress_of_strain: Callable[[Array], Array],
                          kinematics: str = "small") -> Array
```

The stress the weak form of feax wants (3x3) from the small-strain law
``stress_of_strain(eps)`` driven with the strain of ``kinematics``: the Cauchy
stress (``&quot;small&quot;``); ``P = F S`` with ``S`` the law&#x27;s stress at the Green-Lagrange
strain; ``P = F S`` with ``S = 2 T : dE_H/dC``, ``T`` the law&#x27;s stress at the
logarithmic strain (the pull-back is the vector-Jacobian product of ``ln C``).

## CDMProblem Objects

```python
class CDMProblem(Problem)
```

Solid with a :class:`DamagePlasticity` law. ``dim=3``, or ``dim=2`` for plane
strain. ``kinematics`` (see the module docstring): ``&quot;small&quot;`` (the default),
``&quot;green_lagrange&quot;`` or ``&quot;logarithmic&quot;``. Volume variables: ``(state, A)`` with
``state`` of shape ``(num_cells, num_quads, n_state)`` and ``A`` of shape
``(num_cells,)`` (``A`` only with a damage model).

#### characteristic\_length

```python
def characteristic_length() -> Array
```

Per-element length ``volume ** (1/dim)`` (``area ** 1/2`` in 2D).

#### regularisation\_parameter

```python
def regularisation_parameter(Gf: float,
                             length=None,
                             path: str = "uniaxial") -> Array
```

Per-element ``A`` for the fracture energy ``Gf`` (crack band on the element
sizes, or on ``length`` per element); see :func:`crack_band_parameter`.

#### initial\_params

```python
def initial_params(Gf: Optional[float] = None,
                   A=None,
                   *extra,
                   path: str = "uniaxial") -> TracedParams
```

``TracedParams`` of the initial state, with ``A`` from ``Gf`` (crack band on the
element sizes) or given per element.

#### internal\_force

```python
def internal_force(sol, traced_params: TracedParams) -> Array
```

The flat internal force vector ``f_int(sol)`` (the raw residual, no boundary
conditions applied): summed over the constrained DOFs of a face it is the
reaction on that face.

#### displacement\_gradients

```python
def displacement_gradients(sol) -> Array
```

``grad u`` at the quadrature points, ``(num_cells, num_quads, dim, dim)``.

#### strains

```python
def strains(sol) -> Array
```

The strain the law is driven with (small, Green-Lagrange or logarithmic, by
``kinematics``) at the quadrature points, ``(num_cells, num_quads, 3, 3)``.

#### evaluate

```python
def evaluate(sol, traced_params: TracedParams) -> Tuple[Array, Array]
```

The law&#x27;s stress ``(num_cells, num_quads, 3, 3)`` and new state at every
quadrature point for the solution ``sol`` with the frozen state of
``traced_params``. The stress is the one conjugate to :meth:`strains`: Cauchy
(``&quot;small&quot;``), second Piola-Kirchhoff (``&quot;green_lagrange&quot;``) or the rotated
Kirchhoff stress (``&quot;logarithmic&quot;``); see :meth:``3.

#### cauchy\_stress

```python
def cauchy_stress(sol, traced_params: TracedParams) -> Array
```

The Cauchy stress ``(num_cells, num_quads, 3, 3)`` at every quadrature point:
``P F^T / J`` with ``P`` the stress of the tensor map (for ``&quot;small&quot;`` the law&#x27;s
stress itself).

#### update\_state

```python
def update_state(sol, traced_params: TracedParams) -> TracedParams
```

Commit the state at the converged ``sol`` (the start of the next step).

#### state\_field

```python
def state_field(traced_params: TracedParams,
                name: str,
                reduce: str = "mean") -> Array
```

A state component by name, per element (``reduce``: ``&quot;mean&quot;`` or ``&quot;max&quot;``
over the quadrature points).

#### cdm\_problem

```python
def cdm_problem(mesh,
                material: DamagePlasticity,
                ele_type: str = "HEX8",
                dim: int = 3,
                kinematics: str = "small",
                problem_cls=CDMProblem,
                **kwargs) -> CDMProblem
```

Build a :class:`CDMProblem` (or a subclass) for ``material`` on ``mesh`` with the
given ``kinematics`` (``&quot;small&quot;``, ``&quot;green_lagrange&quot;`` or ``&quot;logarithmic&quot;``).

