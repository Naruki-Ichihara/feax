---
sidebar_label: smoothed_strain
title: feax.experimental.smoothed_strain
---

Smoothed-strain linear tetrahedra: edge-based smoothing and nodal volumetric strain.

Linear tetrahedra (TET4) lock in bending (shear locking) and near incompressibility
(volumetric locking). Two cures that keep the mesh as it is:

* **edge-based smoothed strain (ES-FEM)** — the gradient is averaged over the
  smoothing domain of each edge (the parts of the elements around the edge), so the
  energy is ``Σ_k Σ_p w_p ψ_p(H_k)``: a domain ``k`` has one gradient ``H_k``, and its
  parts ``p`` (one sixth of each element around the edge) keep their own material.
  ``&quot;edge-phase&quot;`` splits a domain by the phase of its parts, so the smoothing never
  crosses a material interface (smoothing across a stiff/soft interface makes the
  model much stiffer than the conforming one).
* **nodal volumetric strain** (averaged nodal pressure, ANP) — for the phases listed
  in ``nodal_phases`` the volumetric energy is taken on the node patches,
  ``Σ_a κ V_a θ̄_a² / 2`` with ``θ = tr E`` (Green–Lagrange) averaged over the
  elements of the patch. The energy density of those phases must then leave out its
  own volumetric part.

:class:``6 is a :class:``7 whose energy is built this
way from the usual ``get_energy_density()`` (``ψ(∇u, *volume_vars)``), or, for a law
that is not the derivative of an energy (plasticity, damage: history-dependent, with
a non-symmetric tangent), from ``get_tensor_map()`` (``P(∇u, *volume_vars)``, the
first Piola-Kirchhoff stress of the gradient): the internal force is then
``Σ_k (Σ_p w_p P_p(H_k)) : ∂H_k/∂u``. The coupling between elements is not of the
element-wise kind feax assembles, so the problem brings its own pieces instead of the
parent&#x27;s assembly:

* :meth:``8 / :meth:``9
  (``jax.grad`` of the energy, or the stresses pulled back through the smoothing);
* :meth:``2 — the exact tangent, assembled on
  the device on a pattern fixed once, Dirichlet rows and columns set to identity, and
  optionally projected (``PᵀKP`` by :func:``5).

The parent&#x27;s CSR assembly structure (the largest host structure of a feax problem)
is not built, so the solvers that assemble through it (``create_solver``,
``TracedStructure``) do not apply; use the residual / tangent with a Newton or
arc-length loop that takes them as functions.

Volume variables are per cell ``(num_cells, ...)`` (gathered onto the pieces) or per
piece ``(n_pieces, ...)``: a history variable of a stress law lives on the pieces, since
each piece of an element sees the strain of its own domain
(:attr:``4, :meth:``5,
:attr:``6). The nodal volumetric strain splits the
volumetric energy off the law, so it needs an energy density.

The smoothing domains and the tangent follow, e.g., Liu, Nguyen-Thoi &amp; Lam (2009),
*An edge-based smoothed finite element method (ES-FEM) for static, free and forced
vibration analyses of solids*, J. Sound Vib. 320, and Bonet &amp; Burton (1998), *A simple
average nodal pressure tetrahedral element for incompressible and nearly
incompressible dynamic explicit applications*, Commun. Numer. Meth. Eng. 14.

## SmoothingOptions Objects

```python
@dataclass(frozen=True)
class SmoothingOptions()
```

How :class:`SmoothedStrainProblem` smooths the strain.

Parameters
----------
- **mode** (*str*): ``&quot;element&quot;`` (no smoothing: the plain TET4 energy), ``&quot;edge&quot;`` (ES-FEM) or ``&quot;edge-phase&quot;`` (ES-FEM with domains split by phase).
- **phase** (*array (num_cells,), optional*): Integer phase of every cell. Needed for ``&quot;edge-phase&quot;`` and for ``nodal_phases``.
- **nodal_phases** (*tuple of int*): Phases whose volumetric energy is taken on node patches (ANP). Empty: none.
- **nodal_bulk** (*float*): Bulk modulus ``κ`` of the nodal volumetric energy.


#### tet\_geometry

```python
def tet_geometry(points, cells)
```

Volumes ``(n,)`` and shape-function gradients ``(n, 4, 3)`` of linear tetrahedra.

## SmoothingDomains Objects

```python
class SmoothingDomains()
```

Smoothing domains of a TET4 mesh and their gradient operators.

A domain ``k`` (an element, or the parts of the elements around an edge) has the
gradient ``H_k = Σ_a u_a ⊗ g_ka`` over its nodes ``a``; its parts ``p`` (element
``piece_elem[p]``, weight = volume ``piece_w[p]``) share it. Entries
``(dn_dom, dn_node, g)`` list the (domain, node) pairs, grouped by domain.

## NodalPatches Objects

```python
class NodalPatches()
```

Node patches of the nodal volumetric strain over the cells ``cells_sel``.

``θ̄_a = Σ_{`e ∋ a`} (V_e / 4) θ_e / V_a``; its gradient ``g_a`` couples node ``a`` with
the nodes ``b`` of its patch: entries ``(pe_a, pe_b)`` grouped by ``a``.

## \_Kernel Objects

```python
class _Kernel()
```

The energy kernels of a :class:`SmoothedStrainProblem`, given its device
arrays. Holds only static data; compared by identity, so a
:class:`jax.tree_util.Partial` of its methods keeps one jit cache key.

#### law

```python
def law()
```

``(laws, kind)``: the energy density (``&quot;energy&quot;``) or, without one, the stress
map (``&quot;stress&quot;``: first Piola-Kirchhoff stress of the gradient), as a dict
``{`phase: fn`}`` — ``{`None: fn`}`` for one law on every piece.

#### per\_piece

```python
def per_piece(data, laws, H, pvars, shape)
```

``out[p] = laws[phase(p)](H[p], *pvars[p])`` for every piece, each law
evaluated on its own pieces only.

#### piece\_stresses

```python
def piece_stresses(data, u, traced_params=None)
```

The law&#x27;s stress on every piece ``(n_pieces, 3, 3)`` (``∂ψ/∂H`` for an
energy).

## SmoothedStrainProblem Objects

```python
@jax.tree_util.register_pytree_node_class

@dataclass
class SmoothedStrainProblem(Problem)
```

A TET4 solid mechanics :class:`~feax.Problem` with smoothed strain.

Define ``get_energy_density()`` as for any feax problem, ``ψ(∇u, *volume_vars)``,
or ``get_tensor_map()``, ``P(∇u, *volume_vars)`` (the first Piola-Kirchhoff stress
of the gradient) for a law without an energy; the volume variables are per cell or
per piece (see the module docstring). Pass the :class:`SmoothingOptions` as
``additional_info=(options,)`` (or use :func:``2).
Subclasses that override ``custom_init`` must call ``super().custom_init(options)``.

Provides :meth:``7, :meth:``8 (and :meth:``9, the
same as a pytree to pass into a jitted solver), :meth:``0,
:meth:``1, :meth:``2 and :meth:``3; the
parent&#x27;s assembly structure is not built.

#### phase\_pieces

```python
def phase_pieces() -> dict
```

``{`phase: piece indices`}`` (host arrays) from ``SmoothingOptions.phase``; empty
without phases.

#### residual\_function

```python
def residual_function() -> jax.tree_util.Partial
```

``r(u, traced_params)``: the residual as a pytree (a
:class:`jax.tree_util.Partial` over the device arrays), to pass *into* a
jitted function as an argument — :func:`feax.experimental.arclength_solver`
does — instead of closing over it (which would compile the arrays in).

#### domain\_gradients

```python
def domain_gradients(u)
```

Smoothed displacement gradient ``H_k`` of every domain ``(n_dom, 3, 3)``.

#### cell\_gradients

```python
def cell_gradients(u)
```

Gradient of every cell ``(num_cells, 3, 3)``: the volume average of the
smoothed gradients of its parts (the plain element gradient for
``mode=&quot;element&quot;``), for post-processing.

#### n\_pieces

```python
@property
def n_pieces() -> int
```

Pieces: one per element (``&quot;element&quot;``), six per element otherwise.

#### piece\_elements

```python
@property
def piece_elements()
```

The element of every piece ``(n_pieces,)`` (``jnp.repeat(arange, 6)`` for
the edge modes).

#### piece\_weights

```python
@property
def piece_weights()
```

The volume of every piece ``(n_pieces,)``.

#### piece\_gradients

```python
def piece_gradients(u)
```

The smoothed gradient every piece sees ``(n_pieces, 3, 3)``: the strain a
per-piece history variable is updated with.

#### piece\_stresses

```python
def piece_stresses(u, traced_params=None)
```

The law&#x27;s stress on every piece ``(n_pieces, 3, 3)``.

#### nodal\_volumetric\_strain

```python
def nodal_volumetric_strain(u)
```

``θ̄_a`` of every node (zero off the nodal phases).

#### energy

```python
def energy(u, traced_params=None)
```

Total energy: smoothed-strain energy plus the nodal volumetric energy.

#### residual

```python
def residual(u, traced_params=None)
```

Internal force ``∂E/∂u`` (no boundary conditions applied).

#### tangent\_assembler

```python
def tangent_assembler(bc=None,
                      projection=None,
                      *,
                      verbose: bool = False) -> "SmoothedTangent"
```

The exact tangent ``∂²E/∂u²`` as a :class:`SmoothedTangent`, on a pattern
built once: ``assemble(u, traced_params) -&gt; CSRMatrix``. With ``bc`` (a
:class:`feax.DirichletBC`) its rows and columns are identity; with
``projection`` ``P`` the result is ``PᵀKP``.

## SmoothedTangent Objects

```python
class SmoothedTangent()
```

Assembled tangent of a :class:`SmoothedStrainProblem` (see
:meth:`SmoothedStrainProblem.tangent_assembler`).

The pattern is the union of the node pairs of every domain and nodal patch,
expanded to 3×3 dof blocks (columns sorted within a row). Values:

* domains: ``g_ka · C_k · g_kb`` with ``C_k = Σ_p w_p ∂²ψ_p/∂H²`` (``Σ_p w_p ∂P_p/∂H``
  for a stress law: then not symmetric in general);
* nodal volumetric strain: ``κ V_a g_a g_aᵀ`` per patch, plus
  ``s_e (∇N_i · ∇N_j) δ`` per element, ``s_e = κ V_e / 4 Σ_{`a ∈ e`} θ̄_a``.

Attributes ``indptr``, ``indices``, ``shape`` describe the (reduced, if projected)
result; ``assemble`` is jitted, and its arguments are ``(u, traced_params)``.

#### assemble

```python
def assemble(u, traced_params=None) -> CSRMatrix
```

The tangent at ``u`` (full vector of the problem&#x27;s dofs).

#### smoothed\_strain\_problem

```python
def smoothed_strain_problem(problem_cls, mesh, options: SmoothingOptions,
                            **kwargs) -> SmoothedStrainProblem
```

Build ``problem_cls`` (a :class:`SmoothedStrainProblem` subclass) on a TET4
``mesh`` with the given smoothing ``options``.

