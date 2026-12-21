"""Smoothed-strain linear tetrahedra: edge-based smoothing and nodal volumetric strain.

Linear tetrahedra (TET4) lock in bending (shear locking) and near incompressibility
(volumetric locking). Two cures that keep the mesh as it is:

* **edge-based smoothed strain (ES-FEM)** — the gradient is averaged over the
  smoothing domain of each edge (the parts of the elements around the edge), so the
  energy is ``Σ_k Σ_p w_p ψ_p(H_k)``: a domain ``k`` has one gradient ``H_k``, and its
  parts ``p`` (one sixth of each element around the edge) keep their own material.
  ``"edge-phase"`` splits a domain by the phase of its parts, so the smoothing never
  crosses a material interface (smoothing across a stiff/soft interface makes the
  model much stiffer than the conforming one).
* **nodal volumetric strain** (averaged nodal pressure, ANP) — for the phases listed
  in ``nodal_phases`` the volumetric energy is taken on the node patches,
  ``Σ_a κ V_a θ̄_a² / 2`` with ``θ = tr E`` (Green–Lagrange) averaged over the
  elements of the patch. The energy density of those phases must then leave out its
  own volumetric part.

:class:`SmoothedStrainProblem` is a :class:`feax.Problem` whose energy is built this
way from the usual ``get_energy_density()`` (``ψ(∇u, *volume_vars)``), or, for a law
that is not the derivative of an energy (plasticity, damage: history-dependent, with
a non-symmetric tangent), from ``get_tensor_map()`` (``P(∇u, *volume_vars)``, the
first Piola-Kirchhoff stress of the gradient): the internal force is then
``Σ_k (Σ_p w_p P_p(H_k)) : ∂H_k/∂u``. The coupling between elements is not of the
element-wise kind feax assembles, so the problem brings its own pieces instead of the
parent's assembly:

* :meth:`~SmoothedStrainProblem.energy` / :meth:`~SmoothedStrainProblem.residual`
  (``jax.grad`` of the energy, or the stresses pulled back through the smoothing);
* :meth:`~SmoothedStrainProblem.tangent_assembler` — the exact tangent, assembled on
  the device on a pattern fixed once, Dirichlet rows and columns set to identity, and
  optionally projected (``PᵀKP`` by :func:`feax.asd.galerkin_slot_map`).

The parent's CSR assembly structure (the largest host structure of a feax problem)
is not built, so the solvers that assemble through it (``create_solver``,
``TracedStructure``) do not apply; use the residual / tangent with a Newton or
arc-length loop that takes them as functions.

Volume variables are per cell ``(num_cells, ...)`` (gathered onto the pieces) or per
piece ``(n_pieces, ...)``: a history variable of a stress law lives on the pieces, since
each piece of an element sees the strain of its own domain
(:attr:`~SmoothedStrainProblem.n_pieces`, :meth:`~SmoothedStrainProblem.piece_gradients`,
:attr:`~SmoothedStrainProblem.piece_elements`). The nodal volumetric strain splits the
volumetric energy off the law, so it needs an energy density.

The smoothing domains and the tangent follow, e.g., Liu, Nguyen-Thoi & Lam (2009),
*An edge-based smoothed finite element method (ES-FEM) for static, free and forced
vibration analyses of solids*, J. Sound Vib. 320, and Bonet & Burton (1998), *A simple
average nodal pressure tetrahedral element for incompressible and nearly
incompressible dynamic explicit applications*, Commun. Numer. Meth. Eng. 14.
"""

from __future__ import annotations

import dataclasses
import time
from dataclasses import dataclass
from typing import Callable, Optional, Tuple

import jax
import jax.numpy as jnp
import numpy as onp

from ..csr import CSRMatrix
from ..problem import Problem

EDGES = ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))
MODES = ("element", "edge", "edge-phase")
# tangent values computed at a time (bounds the transient device memory)
CHUNK = 40_000_000


@dataclass(frozen=True)
class SmoothingOptions:
    """How :class:`SmoothedStrainProblem` smooths the strain.

    Parameters
    ----------
    mode : str
        ``"element"`` (no smoothing: the plain TET4 energy), ``"edge"`` (ES-FEM) or
        ``"edge-phase"`` (ES-FEM with domains split by phase).
    phase : array (num_cells,), optional
        Integer phase of every cell. Needed for ``"edge-phase"`` and for
        ``nodal_phases``.
    nodal_phases : tuple of int
        Phases whose volumetric energy is taken on node patches (ANP). Empty: none.
    nodal_bulk : float
        Bulk modulus ``κ`` of the nodal volumetric energy.
    """
    mode: str = "edge"
    phase: Optional[onp.ndarray] = None
    nodal_phases: Tuple[int, ...] = ()
    nodal_bulk: float = 0.0

    def __post_init__(self):
        if self.mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {self.mode!r}")
        if (self.mode == "edge-phase" or self.nodal_phases) and self.phase is None:
            raise ValueError("phase is needed for mode='edge-phase' and for nodal_phases")
        object.__setattr__(self, "nodal_phases", tuple(int(p) for p in self.nodal_phases))

    def __eq__(self, other):
        return self is other

    def __hash__(self):
        return id(self)


def tet_geometry(points, cells):
    """Volumes ``(n,)`` and shape-function gradients ``(n, 4, 3)`` of linear tetrahedra."""
    x = onp.asarray(points, onp.float64)[onp.asarray(cells)]
    d = x[:, 1:] - x[:, :1]
    vol = onp.abs(onp.linalg.det(d)) / 6.0
    g = onp.linalg.inv(d).transpose(0, 2, 1)
    return vol, onp.concatenate([-g.sum(1, keepdims=True), g], 1)


class SmoothingDomains:
    """Smoothing domains of a TET4 mesh and their gradient operators.

    A domain ``k`` (an element, or the parts of the elements around an edge) has the
    gradient ``H_k = Σ_a u_a ⊗ g_ka`` over its nodes ``a``; its parts ``p`` (element
    ``piece_elem[p]``, weight = volume ``piece_w[p]``) share it. Entries
    ``(dn_dom, dn_node, g)`` list the (domain, node) pairs, grouped by domain.
    """

    def __init__(self, points, cells, mode, phase=None):
        n_nodes = len(points)
        cells = onp.asarray(cells)
        vol, grads = tet_geometry(points, cells)
        if mode == "element":
            pe = onp.arange(len(cells))
            key = pe.copy()
            w = vol.copy()
        else:
            pe = onp.repeat(onp.arange(len(cells)), 6)
            pairs = onp.sort(cells[:, EDGES], axis=2).reshape(-1, 2)
            _, key = onp.unique(pairs[:, 0].astype(onp.int64) * n_nodes + pairs[:, 1],
                                return_inverse=True)
            key = key.ravel()
            if mode == "edge-phase":
                ph = onp.asarray(phase)[pe]
                _, ph = onp.unique(ph, return_inverse=True)
                key = key.astype(onp.int64) * (int(ph.max()) + 1) + ph.ravel()
                _, key = onp.unique(key, return_inverse=True)
                key = key.ravel()
            w = onp.repeat(vol / 6.0, 6)
        n_dom = int(key.max()) + 1
        v_dom = onp.bincount(key, weights=w, minlength=n_dom)
        wn = w / v_dom[key]
        # g_ka = Σ_p (w_p / V_k) ∇N_a(e_p)
        dn = onp.repeat(key.astype(onp.int64), 4) * n_nodes + cells[pe].ravel()
        dn_key, inv = onp.unique(dn, return_inverse=True)
        inv = inv.ravel()
        vec = (wn[:, None, None] * grads[pe]).reshape(-1, 3)
        self.g = onp.stack([onp.bincount(inv, weights=vec[:, k], minlength=len(dn_key))
                            for k in range(3)], 1)
        self.n_nodes, self.n_dom = n_nodes, n_dom
        self.dn_dom = (dn_key // n_nodes).astype(onp.int64)
        self.dn_node = (dn_key % n_nodes).astype(onp.int64)
        self.piece_dom, self.piece_elem, self.piece_w = key, pe, w
        self.m = onp.bincount(self.dn_dom, minlength=n_dom)           # nodes per domain
        self.start = onp.concatenate([[0], onp.cumsum(self.m)[:-1]])


class NodalPatches:
    """Node patches of the nodal volumetric strain over the cells ``cells_sel``.

    ``θ̄_a = Σ_{e ∋ a} (V_e / 4) θ_e / V_a``; its gradient ``g_a`` couples node ``a`` with
    the nodes ``b`` of its patch: entries ``(pe_a, pe_b)`` grouped by ``a``.
    """

    def __init__(self, points, cells, cells_sel):
        n_nodes = len(points)
        c = onp.asarray(cells)[cells_sel]
        vol, grads = tet_geometry(points, c)
        v_node = onp.bincount(c.ravel(), weights=onp.repeat(vol / 4.0, 4), minlength=n_nodes)
        # entries (a, b, e, i): g_a[b] += (V_e / 4 / V_a) F_e ∇N_i(e), a, b = nodes of e
        e_idx = onp.repeat(onp.arange(len(c)), 16)
        a = onp.repeat(c, 4, axis=1).ravel()
        ib = onp.tile(onp.arange(4), 4 * len(c))
        b = c[e_idx, ib]
        coef = (vol[e_idx] / 4.0) / v_node[a]
        pk, inv = onp.unique(a.astype(onp.int64) * n_nodes + b, return_inverse=True)
        self.n_nodes = n_nodes
        self.cells, self.vol, self.grads, self.v_node = c, vol, grads, v_node
        self.entry_pe, self.entry_e, self.entry_i, self.entry_coef = inv.ravel(), e_idx, ib, coef
        self.pe_a = (pk // n_nodes).astype(onp.int64)
        self.pe_b = (pk % n_nodes).astype(onp.int64)
        self.patch_nodes = onp.unique(self.pe_a)
        self.m = onp.bincount(self.pe_a, minlength=n_nodes)
        self.start = onp.concatenate([[0], onp.cumsum(self.m)[:-1]])


def _buckets(m, start, ids):
    """Group ``ids`` by their size ``m``: ``{size: (ids, entry index matrix (n, size))}``."""
    out = {}
    for size in onp.unique(m[ids]):
        sel = ids[m[ids] == size]
        out[int(size)] = (sel, start[sel][:, None] + onp.arange(size)[None, :])
    return out


def _per_cell(var, num_cells):
    """A cell-based volume variable ``(num_cells, ...)`` (a quadrature axis of one,
    as feax stores TET4 cell data, is dropped)."""
    var = jnp.asarray(var)
    if var.shape[:1] != (num_cells,):
        raise ValueError("SmoothedStrainProblem takes cell-based or piece-based volume "
                         f"variables (leading dimension num_cells={num_cells} or n_pieces), "
                         f"got shape {var.shape}")
    if var.ndim >= 2 and var.shape[1] == 1:
        var = var[:, 0]
    return var


def _per_piece(var, num_cells, piece_elem):
    """A volume variable on the pieces: per piece ``(n_pieces, ...)`` as it is, per cell
    ``(num_cells, ...)`` gathered by ``piece_elem``."""
    var = jnp.asarray(var)
    n_pieces = piece_elem.shape[0]
    if n_pieces != num_cells and var.shape[:1] == (n_pieces,):
        return var
    return _per_cell(var, num_cells)[piece_elem]


class _Kernel:
    """The energy kernels of a :class:`SmoothedStrainProblem`, given its device
    arrays. Holds only static data; compared by identity, so a
    :class:`jax.tree_util.Partial` of its methods keeps one jit cache key."""
    __eq__ = object.__eq__
    __hash__ = object.__hash__

    def __init__(self, problem):
        self.problem = problem
        self.n_dom = problem.domains.n_dom
        self.num_cells = problem.num_cells
        self.n_nodes = problem.domains.n_nodes
        self.nodal = problem.nodal is not None
        self.kappa = float(problem.options.nodal_bulk)

    def psi(self):
        psi = self.problem.get_energy_density()
        if psi is None:
            raise ValueError(f"{type(self.problem).__name__}.get_energy_density() returned None")
        return psi

    def law(self):
        """``(laws, kind)``: the energy density (``"energy"``) or, without one, the stress
        map (``"stress"``: first Piola-Kirchhoff stress of the gradient), as a dict
        ``{phase: fn}`` — ``{None: fn}`` for one law on every piece."""
        psi = self.problem.get_energy_density()
        if psi is not None:
            fn, kind = psi, "energy"
        else:
            fn, kind = self.problem.get_tensor_map(), "stress"
            if fn is None:
                raise ValueError(f"{type(self.problem).__name__} defines neither "
                                 "get_energy_density() nor get_tensor_map()")
            if self.nodal:
                raise ValueError("the nodal volumetric strain splits the volumetric energy off "
                                 "the law, so it needs get_energy_density(); a stress law "
                                 "(get_tensor_map) can only be smoothed")
        laws = fn if isinstance(fn, dict) else {None: fn}
        if isinstance(fn, dict) and self.problem.options.phase is None:
            raise ValueError("a law per phase needs SmoothingOptions.phase")
        return laws, kind

    def piece_vars(self, data, traced_params):
        if traced_params is None:
            return ()
        return tuple(_per_piece(v, self.num_cells, data["piece_elem"])
                     for v in traced_params.volume_vars)

    def piece_gradients(self, data, u):
        return self.domain_gradients(data, u)[data["piece_dom"]]

    def per_piece(self, data, laws, H, pvars, shape):
        """``out[p] = laws[phase(p)](H[p], *pvars[p])`` for every piece, each law
        evaluated on its own pieces only."""
        if None in laws:
            return jax.vmap(laws[None])(H, *pvars)
        out = jnp.zeros((H.shape[0],) + shape, H.dtype)
        for ph, fn in laws.items():
            ids = data["phase_pieces"][ph]
            out = out.at[ids].set(jax.vmap(fn)(H[ids], *(v[ids] for v in pvars)))
        return out

    def piece_stresses(self, data, u, traced_params=None):
        """The law's stress on every piece ``(n_pieces, 3, 3)`` (``∂ψ/∂H`` for an
        energy)."""
        laws, kind = self.law()
        if kind == "energy":
            laws = {ph: jax.grad(fn) for ph, fn in laws.items()}
        return self.per_piece(data, laws, self.piece_gradients(data, u),
                              self.piece_vars(data, traced_params), (3, 3))

    def domain_gradients(self, data, u):
        uu = jnp.reshape(u, (-1, 3))[data["dn_node"]]
        return jax.ops.segment_sum(uu[:, :, None] * data["g"][:, None, :], data["dn_dom"],
                                   num_segments=self.n_dom)

    def cell_gradients(self, data, u):
        H = self.domain_gradients(data, u)[data["piece_dom"]]
        w, pe = data["piece_w"], data["piece_elem"]
        s = jax.ops.segment_sum(w[:, None, None] * H, pe, num_segments=self.num_cells)
        return s / jax.ops.segment_sum(w, pe, num_segments=self.num_cells)[:, None, None]

    def nodal_volumetric_strain(self, data, u):
        if not self.nodal:
            return jnp.zeros(self.n_nodes)
        c = data["n_cells"]
        h = jnp.einsum("eij,eik->ejk", jnp.reshape(u, (-1, 3))[c], data["n_grads"])
        theta = jnp.trace(h, axis1=1, axis2=2) + 0.5 * jnp.sum(h * h, axis=(1, 2))
        s = jax.ops.segment_sum(jnp.repeat(data["n_vol"] / 4.0 * theta, 4), c.reshape(-1),
                                num_segments=self.n_nodes)
        v = data["v_node"]
        return jnp.where(v > 0, s / jnp.where(v > 0, v, 1.0), 0.0)

    def energy(self, data, u, traced_params=None):
        laws, _ = self.law()
        H = self.piece_gradients(data, u)
        e = jnp.sum(data["piece_w"] * self.per_piece(data, laws, H, self.piece_vars(data, traced_params), ()))
        if self.nodal:
            th = self.nodal_volumetric_strain(data, u)
            e = e + 0.5 * self.kappa * jnp.sum(data["v_node"] * th ** 2)
        return e

    def residual(self, data, u, traced_params=None):
        laws, kind = self.law()
        if kind == "energy":
            return jax.grad(self.energy, argnums=1)(data, u, traced_params)
        # stress law: the internal force is the pull-back of the weighted piece stresses
        # through the (linear) smoothing operator
        H_dom, pull_back = jax.vjp(lambda uu: self.domain_gradients(data, uu), u)
        P = self.per_piece(data, laws, H_dom[data["piece_dom"]],
                           self.piece_vars(data, traced_params), (3, 3))
        G = jax.ops.segment_sum(data["piece_w"][:, None, None] * P, data["piece_dom"],
                                num_segments=self.n_dom)
        return pull_back(G)[0]


@jax.tree_util.register_pytree_node_class
@dataclass
class SmoothedStrainProblem(Problem):
    """A TET4 solid mechanics :class:`~feax.Problem` with smoothed strain.

    Define ``get_energy_density()`` as for any feax problem, ``ψ(∇u, *volume_vars)``,
    or ``get_tensor_map()``, ``P(∇u, *volume_vars)`` (the first Piola-Kirchhoff stress
    of the gradient) for a law without an energy; the volume variables are per cell or
    per piece (see the module docstring). Pass the :class:`SmoothingOptions` as
    ``additional_info=(options,)`` (or use :func:`smoothed_strain_problem`).
    Subclasses that override ``custom_init`` must call ``super().custom_init(options)``.

    Provides :meth:`energy`, :meth:`residual` (and :meth:`residual_function`, the
    same as a pytree to pass into a jitted solver), :meth:`domain_gradients`,
    :meth:`piece_gradients`, :meth:`piece_stresses` and :meth:`tangent_assembler`; the
    parent's assembly structure is not built.
    """

    def _build_csr_assembly_structure(self) -> None:
        # The parent's element-wise CSR assembly maps are not used here; skipping
        # them avoids the largest host allocation of a feax problem.
        pass

    def custom_init(self, options: SmoothingOptions = SmoothingOptions()) -> None:
        if self.num_vars != 1 or self.vec[0] != 3 or self.dim != 3 or self.ele_type[0] != "TET4":
            raise ValueError("SmoothedStrainProblem needs one TET4 displacement variable "
                             "(vec=3, dim=3)")
        if self.fes[0].num_quads != 1:
            raise ValueError("SmoothedStrainProblem needs the one-point rule of TET4")
        # assembly-only index arrays of the parent (the size of the element Jacobians)
        for name in ("I", "J", "I_filtered", "J_filtered", "filter_indices",
                     "_res_scatter_dofs_np"):
            self.__dict__.pop(name, None)
        self.options = options
        points = onp.asarray(self.mesh[0].points)
        cells = onp.asarray(self.cells_list[0])
        self._points, self._cells = points, cells
        self.domains = SmoothingDomains(points, cells, options.mode, options.phase)
        self.nodal = None
        if options.nodal_phases:
            sel = onp.flatnonzero(onp.isin(onp.asarray(options.phase), options.nodal_phases))
            if sel.size:
                self.nodal = NodalPatches(points, cells, sel)
        self._device_data()

    # -- energy ---------------------------------------------------------------
    #
    # The arrays of the domains and patches live on the device once (``_data``);
    # the kernels take them as an argument, so a jitted caller that receives
    # them as an argument (``residual_function()``) does not compile them in.

    def _device_data(self):
        if "_data_cache" not in self.__dict__:
            d, nv = self.domains, self.nodal
            data = dict(dn_node=d.dn_node, dn_dom=d.dn_dom, g=d.g, piece_dom=d.piece_dom,
                        piece_w=d.piece_w, piece_elem=d.piece_elem,
                        phase_pieces=self.phase_pieces())
            if nv is not None:
                data.update(n_cells=nv.cells, n_grads=nv.grads, n_vol=nv.vol, v_node=nv.v_node)
            with jax.ensure_compile_time_eval():     # concrete even if first used in a trace
                self.__dict__["_data_cache"] = jax.tree_util.tree_map(jax.device_put, data)
            self.__dict__["_kernel_cache"] = _Kernel(self)
        return self.__dict__["_data_cache"], self.__dict__["_kernel_cache"]

    def phase_pieces(self) -> dict:
        """``{phase: piece indices}`` (host arrays) from ``SmoothingOptions.phase``; empty
        without phases."""
        if self.options.phase is None:
            return {}
        ph = onp.asarray(self.options.phase)[self.domains.piece_elem]
        return {int(p): onp.flatnonzero(ph == p) for p in onp.unique(ph)}

    def residual_function(self) -> jax.tree_util.Partial:
        """``r(u, traced_params)``: the residual as a pytree (a
        :class:`jax.tree_util.Partial` over the device arrays), to pass *into* a
        jitted function as an argument — :func:`feax.experimental.arclength_solver`
        does — instead of closing over it (which would compile the arrays in)."""
        data, kernel = self._device_data()
        return jax.tree_util.Partial(kernel.residual, data)

    def domain_gradients(self, u):
        """Smoothed displacement gradient ``H_k`` of every domain ``(n_dom, 3, 3)``."""
        data, kernel = self._device_data()
        return kernel.domain_gradients(data, u)

    def cell_gradients(self, u):
        """Gradient of every cell ``(num_cells, 3, 3)``: the volume average of the
        smoothed gradients of its parts (the plain element gradient for
        ``mode="element"``), for post-processing."""
        data, kernel = self._device_data()
        return kernel.cell_gradients(data, u)

    @property
    def n_pieces(self) -> int:
        """Pieces: one per element (``"element"``), six per element otherwise."""
        return int(self.domains.piece_elem.shape[0])

    @property
    def piece_elements(self):
        """The element of every piece ``(n_pieces,)`` (``jnp.repeat(arange, 6)`` for
        the edge modes)."""
        return self.domains.piece_elem

    @property
    def piece_weights(self):
        """The volume of every piece ``(n_pieces,)``."""
        return self.domains.piece_w

    def piece_gradients(self, u):
        """The smoothed gradient every piece sees ``(n_pieces, 3, 3)``: the strain a
        per-piece history variable is updated with."""
        data, kernel = self._device_data()
        return kernel.piece_gradients(data, u)

    def piece_stresses(self, u, traced_params=None):
        """The law's stress on every piece ``(n_pieces, 3, 3)``."""
        data, kernel = self._device_data()
        return kernel.piece_stresses(data, u, traced_params)

    def nodal_volumetric_strain(self, u):
        """``θ̄_a`` of every node (zero off the nodal phases)."""
        data, kernel = self._device_data()
        return kernel.nodal_volumetric_strain(data, u)

    def energy(self, u, traced_params=None):
        """Total energy: smoothed-strain energy plus the nodal volumetric energy."""
        data, kernel = self._device_data()
        return kernel.energy(data, u, traced_params)

    def residual(self, u, traced_params=None):
        """Internal force ``∂E/∂u`` (no boundary conditions applied)."""
        data, kernel = self._device_data()
        return kernel.residual(data, u, traced_params)

    # -- tangent --------------------------------------------------------------

    def tangent_assembler(self, bc=None, projection=None, *, verbose: bool = False
                          ) -> "SmoothedTangent":
        """The exact tangent ``∂²E/∂u²`` as a :class:`SmoothedTangent`, on a pattern
        built once: ``assemble(u, traced_params) -> CSRMatrix``. With ``bc`` (a
        :class:`feax.DirichletBC`) its rows and columns are identity; with
        ``projection`` ``P`` the result is ``PᵀKP``."""
        return SmoothedTangent(self, bc, projection, verbose=verbose)


class SmoothedTangent:
    """Assembled tangent of a :class:`SmoothedStrainProblem` (see
    :meth:`SmoothedStrainProblem.tangent_assembler`).

    The pattern is the union of the node pairs of every domain and nodal patch,
    expanded to 3×3 dof blocks (columns sorted within a row). Values:

    * domains: ``g_ka · C_k · g_kb`` with ``C_k = Σ_p w_p ∂²ψ_p/∂H²`` (``Σ_p w_p ∂P_p/∂H``
      for a stress law: then not symmetric in general);
    * nodal volumetric strain: ``κ V_a g_a g_aᵀ`` per patch, plus
      ``s_e (∇N_i · ∇N_j) δ`` per element, ``s_e = κ V_e / 4 Σ_{a ∈ e} θ̄_a``.

    Attributes ``indptr``, ``indices``, ``shape`` describe the (reduced, if projected)
    result; ``assemble`` is jitted, and its arguments are ``(u, traced_params)``.
    """

    def __init__(self, problem: SmoothedStrainProblem, bc=None, projection=None, *,
                 verbose: bool = False):
        t0 = time.perf_counter()
        laws, kind = problem._device_data()[1].law()
        self.problem = problem
        d, nodal = problem.domains, problem.nodal
        n_nodes = d.n_nodes
        # the (3, 3, 3, 3) moduli of a piece: d2 psi / dH dH, or dP / dH, per phase law
        moduli = {ph: jax.vmap(jax.hessian(fn) if kind == "energy" else jax.jacfwd(fn))
                  for ph, fn in laws.items()}
        phase_pieces = problem.phase_pieces()
        n_p = d.piece_dom.shape[0]
        self._moduli, self._pieces = {}, {}
        for ph, fn in moduli.items():
            ids = onp.arange(n_p) if ph is None else phase_pieces[ph]
            self._moduli[ph] = fn
            self._pieces[ph] = self._chunks(ids, max(1, CHUNK // 81))
        A = dict(dn_dom=d.dn_dom, dn_node=d.dn_node, g=d.g, key=d.piece_dom, w=d.piece_w,
                 pe=d.piece_elem)

        # node-pair pattern
        dom_buckets = _buckets(d.m, d.start, onp.arange(d.n_dom))
        keys = [self._pair_keys(d.dn_node, ix, n_nodes) for _, ix in dom_buckets.values()]
        if nodal is not None:
            patch_buckets = _buckets(nodal.m, nodal.start, nodal.patch_nodes)
            keys += [self._pair_keys(nodal.pe_b, ix, n_nodes) for _, ix in patch_buckets.values()]
        pair_keys = onp.unique(onp.concatenate(keys))
        del keys
        rows = (pair_keys // n_nodes).astype(onp.int64)
        cols = (pair_keys % n_nodes).astype(onp.int64)
        length = onp.bincount(rows, minlength=n_nodes)
        ip = onp.concatenate([[0], onp.cumsum(length)])
        self._pair_keys_sorted = pair_keys
        n_full = 3 * n_nodes
        indptr = onp.concatenate([[0], onp.cumsum(onp.repeat(3 * length, 3))]).astype(onp.int64)
        nnz = int(indptr[-1])
        within = onp.arange(len(pair_keys)) - ip[rows]
        # slot of (a, j; b, q) = 9 ip[a] + 3 j len[a] + 3 within + q
        base = 9 * ip[rows] + 3 * within
        j = onp.arange(3)
        slots = (base[:, None, None] + 3 * j[None, :, None] * length[rows][:, None, None]
                 + j[None, None, :])                                    # (pairs, j, q)
        indices = onp.empty(nnz, onp.int64)
        indices[slots.reshape(-1)] = onp.broadcast_to(
            3 * cols[:, None, None] + j[None, None, :], slots.shape).reshape(-1)
        row_of = onp.empty(nnz, onp.int64)
        row_of[slots.reshape(-1)] = onp.broadcast_to(
            3 * rows[:, None, None] + j[None, :, None], slots.shape).reshape(-1)
        del slots, rows, cols, within
        self.nnz, self.n_full = nnz, n_full
        A.update(length=length, base=base)

        # Dirichlet rows and columns: identity
        if bc is not None and onp.asarray(bc.bc_rows).size:
            is_bc = onp.zeros(n_full, bool)
            is_bc[onp.asarray(bc.bc_rows)] = True
            touched = is_bc[row_of] | is_bc[indices]
            A.update(bc_slots=onp.flatnonzero(touched),
                     bc_diag=(row_of[touched] == indices[touched]).astype(onp.float64))
        del row_of

        A["dom"] = {}
        for s, (ids, ix) in dom_buckets.items():
            q, nd = self._bucket_data(d.dn_node, ix, n_nodes)
            A["dom"][s] = self._chunks(onp.arange(ids.shape[0]), max(1, CHUNK // (s * s * 9)),
                                       q, nd, ids, d.g[ix])
        A["pieces"] = self._pieces
        if nodal is not None:
            A["patch"] = {s: self._bucket_data(nodal.pe_b, ix, n_nodes) + (ids, ix)
                          for s, (ids, ix) in patch_buckets.items()}
            c = nodal.cells
            pr = onp.repeat(c, 4, axis=1).reshape(-1, 16)
            pc = onp.tile(c, (1, 4)).reshape(-1, 16)
            A.update(
                elem_pairs=self._pair_index(pr.astype(onp.int64) * n_nodes + pc),
                elem_rows=pr,
                elem_nn=onp.einsum("eik,ejk->eij", nodal.grads, nodal.grads).reshape(-1, 16),
                n_cells=c, n_grads=nodal.grads, n_vol=nodal.vol, v_node=nodal.v_node,
                inv_v=onp.where(nodal.v_node > 0,
                                1.0 / onp.where(nodal.v_node > 0, nodal.v_node, 1.0), 0.0),
                e_pe=nodal.entry_pe, e_e=nodal.entry_e, e_i=nodal.entry_i, e_coef=nodal.entry_coef)
            self.n_pe = len(nodal.pe_a)
        self._A = jax.tree_util.tree_map(jnp.asarray, A)

        self._maps = None
        if projection is None:
            self.indptr = jnp.asarray(indptr.astype(onp.int32))
            self.indices = jnp.asarray(indices.astype(onp.int32))
            self.shape = (n_full, n_full)
        else:
            from ..asd import galerkin_device_arrays, galerkin_slot_map
            maps = galerkin_slot_map(projection, indptr, indices)
            self._A["galerkin"] = galerkin_device_arrays(maps)      # a jit argument
            # only the static part stays on the host
            self._maps = {k: maps[k] for k in ("nnz", "fanin", "shape", "terms")}
            del maps
            self.indptr = self._A["galerkin"]["indptr"]
            self.indices = self._A["galerkin"]["indices"]
            self.shape = self._maps["shape"]
        del indices
        self._values = jax.jit(self._values_impl)
        self.build_seconds = time.perf_counter() - t0
        if verbose:
            red = "" if self._maps is None else f", reduced {self._maps['nnz']:,}"
            print(f"smoothed tangent: {nnz:,} slots ({len(pair_keys):,} node pairs){red}; "
                  f"built in {self.build_seconds:.0f} s", flush=True)

    @staticmethod
    def _chunks(ids, step, *arrays):
        """``(mask, *arrays[ids])`` cut into equal chunks ``(n_chunks, step, ...)`` for a
        ``lax.scan`` (one compiled body whatever the number of chunks): the last chunk
        is padded by repeating the last entry, with ``mask`` zero there."""
        n = ids.shape[0]
        step = min(step, max(n, 1))
        m = -(-n // step) * step
        pad = onp.concatenate([ids, onp.full(m - n, ids[-1] if n else 0, ids.dtype)])
        mask = (onp.arange(m) < n).astype(onp.float64).reshape(-1, step)
        out = [mask, pad.reshape(-1, step)]
        for a in arrays:
            out.append(a[pad].reshape((-1, step) + a.shape[1:]))
        return tuple(out)

    @staticmethod
    def _pair_keys(node_of_entry, ix, n_nodes):
        nd = node_of_entry[ix]
        return (nd[:, :, None].astype(onp.int64) * n_nodes + nd[:, None, :]).reshape(-1)

    def _pair_index(self, keys):
        return onp.searchsorted(self._pair_keys_sorted, keys).astype(onp.int64)

    def _bucket_data(self, node_of_entry, ix, n_nodes):
        nd = node_of_entry[ix]
        return (self._pair_index(nd[:, :, None].astype(onp.int64) * n_nodes + nd[:, None, :]), nd)

    @staticmethod
    def _scatter(A, data, q, rows, vals):
        """Add ``vals`` (..., 3, 3) of node pairs ``q`` (row nodes ``rows``) into ``data``."""
        j = jnp.arange(3)
        slots = (A["base"][q][..., None, None] + 3 * j[:, None] * A["length"][rows][..., None, None]
                 + j[None, :])
        return data.at[slots.reshape(-1)].add(vals.reshape(-1))

    def _values_impl(self, A, u, volume_vars):
        problem = self.problem
        n_dom = problem.domains.n_dom
        dtype = jnp.result_type(u, float)
        data = jnp.zeros(self.nnz, dtype)
        uu = jnp.reshape(u, (-1, 3))[A["dn_node"]]
        H = jax.ops.segment_sum(uu[:, :, None] * A["g"][:, None, :], A["dn_dom"],
                                num_segments=n_dom)
        pvars = tuple(_per_piece(v, problem.num_cells, A["pe"]) for v in volume_vars)
        # C_k = sum over the pieces of w_p (moduli of the law of the piece), each law on
        # its own pieces, in fixed-size chunks scanned over (compile time does not grow
        # with the mesh)
        C = jnp.zeros((n_dom, 3, 3, 3, 3), dtype)
        for ph, moduli in self._moduli.items():
            def add_pieces(C, chunk, moduli=moduli):
                mask, p = chunk
                k = A["key"][p]
                hp = moduli(H[k], *(v[p] for v in pvars))
                return C.at[k].add((A["w"][p] * mask)[:, None, None, None, None] * hp), None
            C, _ = jax.lax.scan(add_pieces, C, A["pieces"][ph])
        for size, (mask, _, q, nd, ids, g) in A["dom"].items():
            def add_domains(data, chunk):
                mask, q, nd, ids, g = chunk
                vals = jnp.einsum("kal,kjlmn,kbn->kabjm", g, C[ids], g) * mask[:, None, None, None, None]
                return self._scatter(A, data, q, jnp.broadcast_to(nd[:, :, None], q.shape), vals), None
            data, _ = jax.lax.scan(add_domains, data, (mask, q, nd, ids, g))
        if problem.nodal is not None:
            kappa = problem.options.nodal_bulk
            u3 = jnp.reshape(u, (-1, 3))
            h = jnp.einsum("eij,eik->ejk", u3[A["n_cells"]], A["n_grads"])
            F = h + jnp.eye(3)
            theta = jnp.trace(h, axis1=1, axis2=2) + 0.5 * jnp.sum(h * h, axis=(1, 2))
            tn = jax.ops.segment_sum(jnp.repeat(A["n_vol"] / 4.0 * theta, 4),
                                     A["n_cells"].reshape(-1),
                                     num_segments=problem.nodal.n_nodes) * A["inv_v"]
            vec = A["e_coef"][:, None] * jnp.einsum(
                "ejk,ek->ej", F[A["e_e"]], A["n_grads"][A["e_e"], A["e_i"]])
            ga = jax.ops.segment_sum(vec, A["e_pe"], num_segments=self.n_pe)       # (n_pe, 3)
            for size, (q, nd, ids, ix) in A["patch"].items():
                n = ids.shape[0]
                step = max(1, CHUNK // (size * size * 9))
                for s0 in range(0, n, step):
                    sl = slice(s0, min(n, s0 + step))
                    gg = ga[ix[sl]]
                    wk = kappa * A["v_node"][ids[sl]]
                    vals = wk[:, None, None, None, None] * jnp.einsum("kaj,kbm->kabjm", gg, gg)
                    data = self._scatter(A, data, q[sl],
                                         jnp.broadcast_to(nd[sl][:, :, None], q[sl].shape), vals)
            s = kappa * A["n_vol"] / 4.0 * tn[A["n_cells"]].sum(1)
            vals = (s[:, None] * A["elem_nn"])[:, :, None, None] * jnp.eye(3)
            data = self._scatter(A, data, A["elem_pairs"], A["elem_rows"], vals)
        if "bc_slots" in A:
            data = data.at[A["bc_slots"]].set(A["bc_diag"].astype(dtype))
        if self._maps is None:
            return data
        from ..asd import galerkin_apply
        return galerkin_apply(data, self._maps, A["galerkin"]).data

    def assemble(self, u, traced_params=None) -> CSRMatrix:
        """The tangent at ``u`` (full vector of the problem's dofs)."""
        vv = () if traced_params is None else tuple(traced_params.volume_vars)
        return CSRMatrix(self._values(self._A, u, vv), self.indptr, self.indices, self.shape)

    __call__ = assemble


def smoothed_strain_problem(problem_cls, mesh, options: SmoothingOptions, **kwargs
                            ) -> SmoothedStrainProblem:
    """Build ``problem_cls`` (a :class:`SmoothedStrainProblem` subclass) on a TET4
    ``mesh`` with the given smoothing ``options``."""
    if not issubclass(problem_cls, SmoothedStrainProblem):
        raise TypeError("problem_cls must subclass SmoothedStrainProblem")
    return problem_cls(mesh=mesh, vec=3, dim=3, ele_type="TET4",
                       additional_info=(options,), **kwargs)


__all__ = [
    "SmoothingOptions",
    "SmoothedStrainProblem",
    "SmoothedTangent",
    "SmoothingDomains",
    "NodalPatches",
    "smoothed_strain_problem",
    "tet_geometry",
]
