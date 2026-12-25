"""Cohesive zone interface for matrix-free fracture simulations.

This module separates two concerns:

1. **Cohesive potential** (material model):
   Pure functions ``potential(delta, delta_max, **params) -> phi_per_node``
   that define the traction-separation law.

2. **CohesiveInterface** (geometry):
   Holds node pairs, integration weights, and interface normals.
   Composes with a potential to produce an energy function
   ``(u_flat, delta_max) -> scalar`` for use with ``newton_solve``.

Supports mixed-mode fracture by decomposing the displacement jump
into normal and tangential components:

```python
δ_n = jump · n          (normal opening, scalar)
δ_t = |jump - δ_n · n|  (tangential sliding, scalar)
δ   = sqrt(⟨δ_n⟩₊² + β² δ_t²)  (effective opening)
```

where β is the mode-mixity ratio (default 1.0).

Usage:

```python
from feax.mechanics.cohesive import CohesiveInterface, exponential_potential

# Axis-aligned interface (simple)
interface = CohesiveInterface.from_axis(
    top_nodes, bottom_nodes, weights, normal_axis=1, vec=2)

# Arbitrary interface with per-node normals
interface = CohesiveInterface(
    top_nodes, bottom_nodes, weights, normals=normals, vec=2)

cohesive_energy = interface.create_energy_fn(
    exponential_potential, Gamma=15.0, sigma_c=20000.0,
)

def total_energy(u, delta_max):
    return elastic_energy(u) + cohesive_energy(u, delta_max)
```
"""

from typing import NamedTuple

import numpy as onp

import jax.numpy as np
import jax


class ViscousDamage(NamedTuple):
    """State of a viscously regularized damage law (a JAX pytree).

    ``d``: damage of the rate-independent law at the last converged step (its
    irreversibility history); ``d_visc``: the regularized damage that acts on
    the traction; ``dt``: the (pseudo-)time increment of the coming step.
    """
    d: np.ndarray
    d_visc: np.ndarray
    dt: float

    @classmethod
    def zeros(cls, n, dt):
        """Undamaged state of ``n`` node pairs, with the step ``dt``."""
        z = np.zeros(n)
        return cls(d=z, d_visc=z, dt=np.asarray(dt, dtype=z.dtype))


# ============================================================================
# Cohesive potentials (pure functions)
# ============================================================================

def exponential_potential(delta, delta_max, *, Gamma, sigma_c):
    """Xu-Needleman exponential cohesive potential with irreversibility.

    Loading:

    ```python
    φ(δ) = Γ [1 - (1 + δ/δc) exp(-δ/δc)]
    ```

    where ``δc = Γ / (e · σc)``.

    Unloading follows a secant path back to the origin:

    ```python
    φ_unload(δ) = φ(δ_max) / δ_max² · δ²
    ```

    Parameters
    ----------
    delta : jax.Array
        Current effective opening, shape ``(n_nodes,)``.
    delta_max : jax.Array
        Historical maximum opening, shape ``(n_nodes,)``.
    Gamma : float
        Fracture energy [J/m²].
    sigma_c : float
        Critical cohesive traction [Pa].

    Returns
    -------
    phi : jax.Array
        Cohesive energy density per node, shape ``(n_nodes,)``.
    """
    delta_c = Gamma / (np.e * sigma_c)

    phi_load = Gamma * (1 - (1 + delta / delta_c) * np.exp(-delta / delta_c))

    phi_max = Gamma * (1 - (1 + delta_max / delta_c) * np.exp(-delta_max / delta_c))
    k_secant = np.where(delta_max > 1e-15, phi_max / (delta_max**2 + 1e-30), 0.0)
    phi_unload = k_secant * delta**2

    is_loading = delta >= delta_max - 1e-15
    return np.where(is_loading, phi_load, phi_unload)


def bilinear_potential(delta, delta_max, *, Gamma, sigma_c):
    """Bilinear cohesive potential with irreversibility.

    Loading:

    ```python
    φ(δ) = 0.5 k₀ δ²                                  for δ < δ₀
    φ(δ) = Γ - 0.5 σc (δ_f - δ)² / (δ_f - δ₀)        for δ₀ ≤ δ < δ_f
    φ(δ) = Γ                                            for δ ≥ δ_f
    ```

    where ``δ_f = 2Γ / σc``, ``δ₀ = σc / k₀``, ``k₀ = σc² / (2Γ)``.

    Unloading follows a secant path back to the origin.

    Parameters
    ----------
    delta : jax.Array
        Current effective opening, shape ``(n_nodes,)``.
    delta_max : jax.Array
        Historical maximum opening, shape ``(n_nodes,)``.
    Gamma : float
        Fracture energy [J/m²].
    sigma_c : float
        Critical cohesive traction [Pa].

    Returns
    -------
    phi : jax.Array
        Cohesive energy density per node, shape ``(n_nodes,)``.
    """
    delta_f = 2.0 * Gamma / sigma_c
    delta_0 = 2.0 * Gamma / (sigma_c * delta_f)

    k0 = sigma_c / delta_0
    phi_ascending = 0.5 * k0 * delta**2
    phi_descending = Gamma - 0.5 * sigma_c * (delta_f - delta)**2 / (delta_f - delta_0 + 1e-30)
    phi_full = Gamma * np.ones_like(delta)

    phi_load = np.where(delta < delta_0, phi_ascending,
               np.where(delta < delta_f, phi_descending, phi_full))

    phi_at_max = np.where(delta_max < delta_0, 0.5 * k0 * delta_max**2,
                 np.where(delta_max < delta_f,
                          Gamma - 0.5 * sigma_c * (delta_f - delta_max)**2 / (delta_f - delta_0 + 1e-30),
                          Gamma))
    k_secant = np.where(delta_max > 1e-15, phi_at_max / (delta_max**2 + 1e-30), 0.0)
    phi_unload = k_secant * delta**2

    is_loading = delta >= delta_max - 1e-15
    return np.where(is_loading, phi_load, phi_unload)


# ============================================================================
# Damage-based traction laws (not potentials)
# ============================================================================

def benzeggagh_kenane_damage(delta_n, delta_s, d_prev, *, K, sigma_n, sigma_s,
                             G_Ic, G_IIc, eta):
    """Damage of the bilinear mixed-mode law with the B-K propagation criterion.

    The law of Camanho, Davila and de Moura (J Compos Mater 37, 2003), as used
    for intra- and inter-laminar cracks in laminates (e.g. Lu et al., Compos
    Part A 198, 2025, eqs. 3-10). One penalty stiffness ``K`` for all modes;
    the shear components are combined, ``delta_s = |jump_t|``:

    ```python
    δm = sqrt(⟨δn⟩² + δs²)                  effective separation (eq. 5)
    B  = δs² / δm²                          mode mixity G_shear / G_total
    δ0 = δn0 δs0 δm / sqrt(δs0² ⟨δn⟩² + δn0² δs²)   onset, quadratic criterion (eq. 4)
    δf = 2 [G_Ic + (G_IIc - G_Ic) B^η] / (K δ0)    final separation, B-K law (eqs. 8, 10)
    d  = δf (δm - δ0) / (δm (δf - δ0))      clipped to [0, 1]   (eq. 7)
    ```

    with ``δn0 = sigma_n / K`` and ``δs0 = sigma_s / K``. The onset expression is the
    usual ``β = δs/δn`` form multiplied through by ``δn``, so it is smooth at
    ``δn → 0`` and gives ``δ0 = δs0`` in pure shear and under compression.
    Damage never heals: the result is ``max(d_prev, d_trial)``.

    The law is not the gradient of a potential when the mixity changes along the
    path, so it enters a solve as a traction (see
    :meth:`CohesiveInterface.create_damage_fns`), not as an energy.

    Parameters
    ----------
    delta_n : jax.Array
        Signed normal separation, shape ``(n,)``.
    delta_s : jax.Array
        Magnitude of the tangential separation, shape ``(n,)``.
    d_prev : jax.Array
        Damage at the last converged step, shape ``(n,)``.
    K : float
        Penalty stiffness [force / length³].
    sigma_n, sigma_s : float
        Normal (mode I) and shear (mode II = III) strengths.
    G_Ic, G_IIc : float
        Mode I and mode II fracture toughness. ``G_Ic > sigma_n² / (2K)`` and
        ``G_IIc > sigma_s² / (2K)`` are required (softening branch exists).
    eta : float
        B-K exponent.

    Returns
    -------
    d : jax.Array
        Damage, shape ``(n,)``.
    """
    dn0 = sigma_n / K
    ds0 = sigma_s / K
    dn_pos = np.maximum(delta_n, 0.0)
    dm2 = dn_pos**2 + delta_s**2
    tiny = 1e-30
    safe = dm2 > 1e-36
    dm2_s = np.where(safe, dm2, 1.0)
    dm = np.sqrt(dm2_s)
    B = np.where(safe, delta_s**2 / dm2_s, 0.0)
    den = ds0**2 * dn_pos**2 + dn0**2 * delta_s**2
    d0 = dn0 * ds0 * dm / np.sqrt(np.where(safe, den, 1.0))
    Gc = G_Ic + (G_IIc - G_Ic) * np.power(np.where(safe, B, 0.0) + tiny, eta)
    df = 2.0 * Gc / (K * d0)
    d_trial = df * (dm - d0) / (dm * (df - d0))
    d_trial = np.where(safe, np.clip(d_trial, 0.0, 1.0), 0.0)
    return np.maximum(d_prev, d_trial)


# ============================================================================
# Interface geometry
# ============================================================================

def compute_trapezoidal_weights(coords_1d):
    """Compute trapezoidal integration weights from sorted 1D coordinates.

    For 2D cohesive interfaces where nodes are arranged along a line.

    Parameters
    ----------
    coords_1d : array_like
        Sorted 1D coordinates of interface nodes.

    Returns
    -------
    weights : jax.Array
        Integration weights, shape ``(n,)``.
    """
    x = onp.asarray(coords_1d)
    n = len(x)
    dx = onp.zeros(n)
    for i in range(n):
        left = (x[i] - x[i - 1]) / 2 if i > 0 else 0.0
        right = (x[i + 1] - x[i]) / 2 if i < n - 1 else 0.0
        dx[i] = left + right
    return np.array(dx)


def compute_lumped_area_weights(node_ids, coords, quads):
    """Compute lumped area weights from quad elements on a planar interface.

    For 3D cohesive interfaces where quad elements define the surface.
    Each quad contributes 1/4 of its area to each of its 4 nodes.

    Parameters
    ----------
    node_ids : array_like
        Node indices for which to compute weights, shape ``(n,)``.
    coords : array_like
        Full coordinate array, shape ``(n_total, 3)``.
    quads : array_like
        Quad element connectivity (indices into ``coords``), shape ``(n_quads, 4)``.

    Returns
    -------
    weights : jax.Array
        Area weights per node, shape ``(n,)``.
    """
    node_ids = onp.asarray(node_ids)
    coords = onp.asarray(coords)
    quads = onp.asarray(quads)

    node_to_local = {int(n): i for i, n in enumerate(node_ids)}
    w = onp.zeros(len(node_ids))

    for quad in quads:
        pts = coords[quad]
        d1 = pts[2] - pts[0]
        d2 = pts[3] - pts[1]
        area = 0.5 * onp.linalg.norm(onp.cross(d1, d2))
        for nid in quad:
            idx = node_to_local.get(int(nid))
            if idx is not None:
                w[idx] += area / 4.0

    return np.array(w)


class CohesiveInterface:
    """Cohesive zone interface with mixed-mode support.

    Decomposes the displacement jump into normal and tangential components
    and computes an effective opening for the cohesive potential:

    ```python
    δ_n = jump · n                     (normal)
    δ_t = |jump - δ_n · n|             (tangential)
    δ   = sqrt(⟨δ_n⟩₊² + β² δ_t²)    (effective)
    ```

    where ``⟨·⟩₊ = max(·, 0)`` is the Macaulay bracket (no energy in
    compression) and β is the mode-mixity ratio.

    Parameters
    ----------
    top_nodes : array_like
        Node indices on the ``+`` side of the interface, shape ``(n,)``.
    bottom_nodes : array_like
        Node indices on the ``-`` side of the interface, shape ``(n,)``.
    weights : array_like
        Integration weights per node pair, shape ``(n,)``.
    normals : array_like
        Unit normal vectors pointing from bottom to top, shape ``(n, vec)``.
    vec : int
        Number of displacement components per node (2 or 3).
    beta : float, optional
        Mode-mixity ratio for tangential contribution (default 1.0).
        β=0 gives pure Mode I; β=1 gives equal weight to Mode I and II.

    Examples
    --------
    >>> # Axis-aligned interface (convenience)
    >>> interface = CohesiveInterface.from_axis(
    ...     top_nodes, bottom_nodes, weights, normal_axis=1, vec=2)
    >>>
    >>> # Arbitrary normals
    >>> normals = compute_normals(...)  # (n, 2)
    >>> interface = CohesiveInterface(
    ...     top_nodes, bottom_nodes, weights, normals, vec=2, beta=0.5)
    """

    def __init__(self, top_nodes, bottom_nodes, weights, normals, vec,
                 beta=1.0):
        self.top_nodes = np.asarray(top_nodes)
        self.bottom_nodes = np.asarray(bottom_nodes)
        self.weights = np.asarray(weights)
        self.normals = np.asarray(normals)
        self.vec = vec
        self.beta = beta
        self.n_nodes = len(self.top_nodes)

        if self.normals.shape != (self.n_nodes, vec):
            raise ValueError(
                f"normals shape {self.normals.shape} does not match "
                f"expected ({self.n_nodes}, {vec})"
            )

    @classmethod
    def from_axis(cls, top_nodes, bottom_nodes, weights, normal_axis, vec, beta=1.0):
        """Create interface with axis-aligned normal.

        Convenience constructor for interfaces aligned with a coordinate
        axis (e.g., y=0 plane with normal in y-direction).

        Parameters
        ----------
        normal_axis : int
            Coordinate axis index for the normal direction
            (0=x, 1=y, 2=z).
        """
        n = len(top_nodes)
        normals = onp.zeros((n, vec))
        normals[:, normal_axis] = 1.0
        return cls(top_nodes, bottom_nodes, weights, normals, vec, beta)

    def get_jump(self, u_flat):
        """Compute displacement jump at interface nodes.

        Parameters
        ----------
        u_flat : jax.Array
            Flat displacement vector.

        Returns
        -------
        jump : jax.Array
            Displacement jump (top - bottom), shape ``(n_nodes, vec)``.
        """
        u = u_flat.reshape(-1, self.vec)
        return u[self.top_nodes] - u[self.bottom_nodes]

    def get_opening(self, u_flat):
        """Compute effective opening at interface nodes.

        Returns the mixed-mode effective opening:

        ```python
        δ = sqrt(⟨δ_n⟩₊² + β² δ_t²)
        ```

        Parameters
        ----------
        u_flat : jax.Array
            Flat displacement vector.

        Returns
        -------
        delta : jax.Array
            Effective opening, shape ``(n_nodes,)``.
        """
        jump = self.get_jump(u_flat)
        return self._effective_opening(jump)

    def get_opening_components(self, u_flat):
        """Compute normal and tangential opening components.

        Parameters
        ----------
        u_flat : jax.Array
            Flat displacement vector.

        Returns
        -------
        delta_n : jax.Array
            Normal opening (signed), shape ``(n_nodes,)``.
        delta_t : jax.Array
            Tangential opening (unsigned), shape ``(n_nodes,)``.
        """
        jump = self.get_jump(u_flat)
        delta_n = np.sum(jump * self.normals, axis=1)
        jump_t = jump - delta_n[:, None] * self.normals
        delta_t = np.linalg.norm(jump_t, axis=1)
        return delta_n, delta_t

    def _effective_opening(self, jump):
        """Compute effective opening from jump vectors."""
        delta_n = np.sum(jump * self.normals, axis=1)
        jump_t = jump - delta_n[:, None] * self.normals
        delta_t_sq = np.sum(jump_t**2, axis=1)
        delta_n_pos = np.maximum(delta_n, 0.0)

        return np.sqrt(delta_n_pos**2 + self.beta**2 * delta_t_sq + 1e-30)

    def create_energy_fn(self, potential, **params):
        """Create a cohesive energy function.

        Parameters
        ----------
        potential : callable
            Cohesive potential function with signature
            ``potential(delta, delta_max, **params) -> phi_per_node``.
        **params
            Keyword arguments forwarded to ``potential``
            (e.g., ``Gamma=15.0, sigma_c=20000.0``).

        Returns
        -------
        energy_fn : callable
            Function ``energy_fn(u_flat, delta_max) -> scalar``
            suitable for use with ``newton_solve``.
        """
        top = self.top_nodes
        bottom = self.bottom_nodes
        normals = self.normals
        beta = self.beta
        vec = self.vec
        w = self.weights

        def energy_fn(u_flat, delta_max):
            u = u_flat.reshape(-1, vec)
            jump = u[top] - u[bottom]

            delta_n = np.sum(jump * normals, axis=1)
            jump_t = jump - delta_n[:, None] * normals
            delta_t_sq = np.sum(jump_t**2, axis=1)
            delta_n_pos = np.maximum(delta_n, 0.0)
            delta = np.sqrt(delta_n_pos**2 + beta**2 * delta_t_sq + 1e-30)

            phi = potential(delta, delta_max, **params)
            return np.sum(phi * w)

        return energy_fn

    def create_damage_fns(self, damage_law, *, K, viscosity=0.0, tangent="consistent",
                          **params):
        """Residual and state update of a damage-based traction law.

        The traction on the ``+`` face (minus on the ``-`` face) is

        ```python
        t = [(1 - d) K ⟨δn⟩ + K (δn - ⟨δn⟩)] n + (1 - d) K jump_t
        ```

        (eq. 3 of Lu et al. 2025): damage acts on opening and sliding, while a
        closed crack carries compression through the undamaged penalty.
        ``d = damage_law(δn, |jump_t|, d_prev, K=K, **params)`` is evaluated at
        the current jump. With ``tangent="consistent"`` the Newton tangent
        (``jax.jvp`` or the assembled Jacobian of ``extra_residual_fn``)
        includes the softening; with ``tangent="secant"`` it does not (see
        below).

        Parameters
        ----------
        damage_law : callable
            ``damage_law(delta_n, delta_s, d_prev, *, K, **params) -> d``, e.g.
            :func:`benzeggagh_kenane_damage`.
        K : float
            Penalty stiffness.
        viscosity : float, default 0
            Viscous regularization ``μ`` (in units of the pseudo-time of the
            load steps). With ``μ > 0`` the traction uses the regularized damage
            ``d_v``, ``ḋ_v = (d - d_v)/μ``, integrated by backward Euler over the
            step ``Δt``:

            ```python
            d_v = (μ d_v,prev + Δt d) / (μ + Δt)
            ```

            with ``d`` the rate-independent damage. It smooths the kinks of the
            law (onset, ``d = 1``) and the snap of each failing node, at the
            price of some extra dissipation that vanishes as ``μ/Δt → 0``. The
            state is then a :class:`ViscousDamage` (``ViscousDamage.zeros(n, dt)``),
            not a bare damage array.
        tangent : {"consistent", "secant"}, default "consistent"
            ``"consistent"`` differentiates through the damage, so Newton
            converges quadratically but the tangent turns indefinite where the
            interface softens. ``"secant"`` holds the damage fixed in the
            derivative (``jax.lax.stop_gradient``): the residual is unchanged,
            and the tangent becomes the total secant stiffness ``(1 - d) K``,
            which stays positive definite (Lu, Higuchi & Yokozeki, Adv. Eng.
            Softw. 216 (2026) 104136, eq. 17). Newton then converges only
            linearly, so allow more iterations, but it does not break down on
            the negative softening slope. Because the tangent is not the true
            derivative, gradients taken through a solve with ``"secant"`` are
            only approximate.
        **params
            Forwarded to ``damage_law``.

        Returns
        -------
        residual_fn : callable
            ``residual_fn(u_flat, d_prev) -> r_flat``, the internal force of the
            interface (add it to the bulk residual, e.g. as
            ``extra_residual_fn=lambda u: residual_fn(u, d_prev)``).
        damage_fn : callable
            ``damage_fn(u_flat, d_prev) -> d``: the damage (or
            :class:`ViscousDamage`) to carry to the next step once a step has
            converged.
        traction_fn : callable
            ``traction_fn(u_flat, d_prev) -> (n_nodes, vec)`` traction vectors.
        """
        top = self.top_nodes
        bottom = self.bottom_nodes
        normals = self.normals
        vec = self.vec
        w = self.weights

        def split(u_flat):
            u = u_flat.reshape(-1, vec)
            jump = u[top] - u[bottom]
            dn = np.sum(jump * normals, axis=1)
            jt = jump - dn[:, None] * normals
            ds = np.sqrt(np.sum(jt**2, axis=1) + 1e-40)   # smooth at zero sliding
            return dn, jt, ds

        mu = float(viscosity)
        if mu < 0:
            raise ValueError("viscosity must be >= 0")
        if tangent not in ("consistent", "secant"):
            raise ValueError(f"tangent must be 'consistent' or 'secant', got {tangent!r}")
        hold = jax.lax.stop_gradient if tangent == "secant" else (lambda x: x)

        def damage_fn(u_flat, d_prev):
            dn, _, ds = split(u_flat)
            if mu == 0.0:
                return damage_law(dn, ds, d_prev, K=K, **params)
            d = damage_law(dn, ds, d_prev.d, K=K, **params)
            d_visc = (mu * d_prev.d_visc + d_prev.dt * d) / (mu + d_prev.dt)
            return ViscousDamage(d=d, d_visc=d_visc, dt=d_prev.dt)

        def acting_damage(dn, ds, d_prev):
            if mu == 0.0:
                return damage_law(dn, ds, d_prev, K=K, **params)
            d = damage_law(dn, ds, d_prev.d, K=K, **params)
            return (mu * d_prev.d_visc + d_prev.dt * d) / (mu + d_prev.dt)

        def traction_fn(u_flat, d_prev):
            dn, jt, ds = split(u_flat)
            d = hold(acting_damage(dn, ds, d_prev))
            dn_pos = np.maximum(dn, 0.0)
            tn = (1.0 - d) * K * dn_pos + K * (dn - dn_pos)
            return tn[:, None] * normals + ((1.0 - d) * K)[:, None] * jt

        def residual_fn(u_flat, d_prev):
            f = traction_fn(u_flat, d_prev) * w[:, None]
            r = np.zeros_like(u_flat).reshape(-1, vec)
            r = r.at[top].add(f).at[bottom].add(-f)
            return r.reshape(-1)

        return residual_fn, damage_fn, traction_fn
