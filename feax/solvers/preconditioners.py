"""Preconditioners for the Krylov solvers: one callable, one contract.

A preconditioner is a function ``preconditioner(op) -> M`` that is called
*inside* the solve, with the operator of that solve, and returns the
preconditioner action ``M(r) -> z`` (an approximate inverse) for the Krylov
method. ``op`` is a :class:`LinearOperator`: its matvec is always available,
and its assembled CSR values / diagonal are assembled on demand, so a
preconditioner can be built from the current operator even on the matrix-free
Krylov path. Because it runs under tracing, anything built from ``op`` (a
Jacobi diagonal, a factorization of a batch mean, ...) is rebuilt for every
solve and never goes stale.

This single entry point is passed as ``preconditioner=`` to
:func:`feax.create_solver` (and may be overridden per call,
``solver(tp, u0, preconditioner=P)``); it replaces the former option fields and
the preconditioner state that used to ride along ``TracedStructure``.

Built-in preconditioners
------------------------
* :func:`jacobi` — diagonal scaling from the current operator.
* :func:`amg` — a smoothed-aggregation AMG hierarchy built once on the host
  (PyAMG, from a sample operator) and applied as one multigrid cycle. The
  result, :class:`AMGPreconditioner`, is a pytree, so it can be a traced
  argument of a jitted solve instead of a closure constant.
* a fixed ``M``: ``lambda op: M``.
"""

import dataclasses
from dataclasses import dataclass
from typing import Any, Callable, Optional

import jax
import jax.numpy as jnp
import numpy as onp

from ..csr import CSRMatrix, CSRTranspose


# ---------------------------------------------------------------------------
# The operator handed to a preconditioner
# ---------------------------------------------------------------------------

class LinearOperator:
    """The operator of one linear solve, as a preconditioner sees it.

    Attributes
    ----------
    matvec : callable
        ``A @ v`` (also available as ``op @ v`` / ``op(v)``).
    csr : CSRMatrix
        The assembled, BC-applied operator. Assembled on first access when the
        solve is matrix-free (one assembly; the matvec stays matrix-free).
    values, indptr, indices : arrays
        The CSR triple of ``csr``.
    diag : array
        The diagonal of ``csr`` (gathered through the problem's diagonal slot
        map when available).
    structure, problem, bc :
        The :class:`feax.TracedStructure` (or None), the Problem and the
        DirichletBC of the solve, for preconditioners that need them.
    transpose : bool
        True for the adjoint operator ``Jᵀ``. ``csr`` then still holds ``J``
        (its diagonal is the same; AMG and Jacobi do not need the transpose).
    batched : bool
        True inside :func:`feax.vmap` over a design batch: ``values`` is then
        ``(N, nnz)`` (one matrix per case on the shared pattern), ``diag`` is
        ``(N, n)``, and the ``M`` a preconditioner returns must act on the
        whole batch, ``M(R) -> Z`` with ``R`` of shape ``(N, n)``.
    """

    def __init__(self, matvec=None, csr=None, assemble=None, structure=None,
                 problem=None, bc=None, transpose=False, *, values=None,
                 indptr=None, indices=None, batched=False):
        if matvec is None and csr is None and values is None:
            raise ValueError("LinearOperator needs a matvec, a CSR matrix or CSR values.")
        if values is not None and (indptr is None or indices is None):
            raise ValueError("values need their pattern: pass indptr and indices.")
        self._matvec = matvec
        self._csr = csr
        self._assemble = assemble
        self._values = values
        self._indptr = indptr
        self._indices = indices
        self.structure = structure
        self.problem = problem
        self.bc = bc
        self.transpose = transpose
        self.batched = batched

    @classmethod
    def wrap(cls, A, **kw):
        """Wrap whatever a solve function receives (CSRMatrix, its transpose,
        a matvec callable, a sparse/dense matrix) into a LinearOperator."""
        if isinstance(A, cls):
            return A
        if isinstance(A, CSRTranspose):
            return cls(matvec=lambda v: A @ v, csr=A.parent, transpose=True, **kw)
        if isinstance(A, CSRMatrix):
            return cls(csr=A, **kw)
        if callable(A):
            return cls(matvec=A, **kw)
        return cls(matvec=lambda v: A @ v, **kw)

    # -- action --------------------------------------------------------------
    def matvec(self, v):
        if self._matvec is not None:
            return self._matvec(v)
        if self._csr is not None:
            return self._csr @ v
        from .batched import batched_spmv
        spmv = batched_spmv(self._values, self._indptr, self._indices)
        return spmv(self._values, v) if self.batched else spmv(self._values, v[None])[0]

    def __matmul__(self, v):
        return self.matvec(v)

    def __call__(self, v):
        return self.matvec(v)

    # -- assembled form ------------------------------------------------------
    @property
    def has_csr(self) -> bool:
        return self._csr is not None

    def assembled_matvec(self):
        """``v -> A @ v`` from the assembled CSR values (assembling them if this
        operator is matrix-free), or ``None`` where that does not apply (the
        transposed or batched operator, or a pattern whose row width is not
        static).

        When the rows are about equally wide (structured FE patterns), the
        values are laid out once as ELL -- every row padded to the widest --
        and the product is one gather and a dense row sum: no scatter and no
        segmented reduction, about 2-4x faster on a GPU than the CSR forms and
        than the residual-JVP matvec. Otherwise it is :func:`feax.assembler.csr_matvec`.
        The layout costs ``n * width`` values and indices; it is made here,
        outside the Krylov loop."""
        from feax.assembler import csr_matvec, csr_row_fanin
        if self.transpose or self.batched:
            return None
        csr = self.csr
        if csr.data.ndim != 1:
            return None
        indptr, indices, data = csr.indptr, csr.indices, csr.data
        fan = csr_row_fanin(indptr)
        if fan is None:                                  # traced pattern: take the problem's
            src = self.structure if self.structure is not None else self.problem
            ref = getattr(src, "csr_indptr", None) if src is not None else None
            if ref is None or not self.has_csr_pattern_of(src):
                ref = getattr(self.problem, "csr_indptr", None)
            fan = csr_row_fanin(ref) if ref is not None else None
            if fan is None:
                return None
        n, nnz = indptr.shape[0] - 1, indices.shape[0]
        if fan == 0 or n * fan > 2 * nnz:                # ragged rows: padding would dominate
            return lambda v: csr_matvec(data, v, indptr, indices, fan)
        start = indptr[:-1]
        j = jnp.arange(fan, dtype=indptr.dtype)
        slot = jnp.minimum(start[:, None] + j[None, :], max(nnz - 1, 0))
        live = j[None, :] < (indptr[1:] - start)[:, None]
        ell = jnp.where(live, data[slot], 0.0)
        col = jnp.where(live, indices[slot], 0)
        return lambda v: (ell * v[col]).sum(axis=1)

    @property
    def csr(self) -> CSRMatrix:
        if self._csr is None:
            if self._assemble is None:
                raise ValueError(
                    "This operator is matrix-free and cannot be assembled here, so a "
                    "preconditioner that needs its values (e.g. jacobi) is unavailable "
                    "on this path. Use a fixed preconditioner (lambda op: M) or a "
                    "direct solver.")
            self._csr = self._assemble()
        return self._csr

    @property
    def values(self):
        """CSR values: ``(nnz,)``, or ``(N, nnz)`` when ``batched``."""
        return self._values if self._values is not None else self.csr.data

    @property
    def indptr(self):
        return self._indptr if self._indptr is not None else self.csr.indptr

    @property
    def indices(self):
        return self._indices if self._indices is not None else self.csr.indices

    @property
    def shape(self):
        n = self.indptr.shape[0] - 1
        return (n, n)

    @property
    def diag(self):
        """Diagonal of the operator: ``(n,)``, or ``(N, n)`` when ``batched``."""
        src = self.structure if self.structure is not None else self.problem
        slots = getattr(src, "csr_diag_slots", None) if src is not None else None
        if slots is not None and self.has_csr_pattern_of(src):
            return self.values[..., slots]
        values, indptr, indices = self.values, self.indptr, self.indices
        n = indptr.shape[0] - 1
        nnz = indices.shape[0]
        rows = jnp.repeat(jnp.arange(n), jnp.diff(indptr), total_repeat_length=nnz)
        on_diag = rows == indices
        target = jnp.where(on_diag, rows, n)

        def one(v):
            return jnp.zeros(n, v.dtype).at[target].add(jnp.where(on_diag, v, 0.0))
        return jax.vmap(one)(values) if values.ndim == 2 else one(values)

    def has_csr_pattern_of(self, src) -> bool:
        """Whether the operator is on the problem's own CSR pattern (so the
        slot maps of ``src`` apply) rather than e.g. a merged or reduced pattern."""
        indptr = getattr(src, "csr_indptr", None)
        if indptr is None:
            return False
        return self.indptr.shape == jnp.shape(indptr) and \
            self.indices.shape == jnp.shape(getattr(src, "csr_indices"))


# ---------------------------------------------------------------------------
# Passing a preconditioner through custom_vjp / jit as an argument
# ---------------------------------------------------------------------------

@jax.tree_util.register_pytree_node_class
class _StaticPreconditioner:
    """A plain callable as a leafless pytree, so it can be an argument of the
    custom_vjp solve (it is kept static; a pytree preconditioner such as
    :class:`AMGPreconditioner` passes its arrays as traced leaves instead)."""

    def __init__(self, fn):
        self.fn = fn

    def tree_flatten(self):
        return (), (self.fn,)

    @classmethod
    def tree_unflatten(cls, aux, children):
        return cls(aux[0])

    def __call__(self, op):
        return self.fn(op)

    def __repr__(self):
        return f"_StaticPreconditioner({self.fn!r})"


def as_pytree(preconditioner):
    """Return ``preconditioner`` in a form whose pytree leaves are all arrays
    (``None`` passes through)."""
    if preconditioner is None:
        return None
    leaves = jax.tree_util.tree_leaves(preconditioner)
    if all(isinstance(l, (jax.Array, onp.ndarray, onp.generic, int, float, bool))
           for l in leaves):
        return preconditioner
    if not callable(preconditioner):
        raise TypeError(
            f"preconditioner must be callable (preconditioner(op) -> M), got "
            f"{type(preconditioner).__name__}.")
    return _StaticPreconditioner(preconditioner)


# ---------------------------------------------------------------------------
# Jacobi
# ---------------------------------------------------------------------------

def jacobi(shift: float = 1e-12) -> Callable:
    """Diagonal (Jacobi) preconditioner, ``M = diag(A)⁻¹``, from the current operator.

    The diagonal is read from the assembled operator of *each* solve (one
    assembly on the matrix-free Krylov path), so it follows the parameters —
    e.g. the SIMP stiffness contrast in topology optimization. ``shift``
    regularizes near-zero diagonal entries.
    """
    def preconditioner(op: LinearOperator):
        inv = 1.0 / (op.diag + shift)          # (n,) or, batched, (N, n)
        return lambda r: inv * r

    preconditioner.__name__ = "jacobi"
    return preconditioner


# ---------------------------------------------------------------------------
# Shared factorization (design batches)
# ---------------------------------------------------------------------------

_CUDSS_MTYPE = {"general": 0, "symmetric": 1, "spd": 3}


def shared_factor(matrix_type: str = "spd", *, device_id: int = 0, scaling: bool = False,
                  precision: str = "float64") -> Callable:
    """One factorization shared by a batch: ``M = K_avg⁻¹`` with
    ``K_avg = mean_i K_i``.

    Meant for :func:`feax.vmap` over a design batch (``op.values`` of shape
    ``(N, nnz)``): the values are averaged over the batch, the mean matrix is
    factorized once with cuDSS, and ``M`` applies its back-substitution to all
    ``N`` right-hand sides at once. When the ``K_i`` are close to each other
    the preconditioned CG converges in a few iterations, so the batch costs
    about one factorization plus a few batched SpMV / back-substitutions —
    instead of ``N`` factorizations. On a single operator (``(nnz,)`` values)
    the "mean" is the operator itself and CG converges in one iteration.

    Known as a mean-based preconditioner (stochastic FEM) / approximate
    reanalysis; it is only as good as the spread of the batch — watch the
    iteration counts :func:`feax.vmap` returns. In :func:`feax.vmap` the mean
    is accumulated chunk by chunk (``chunk=``), so one factorization can serve
    a batch whose operators do not fit in memory together (``share=``), and
    the groups of a batch and the adjoint solve re-factorize one cuDSS entry
    in place: one symbolic analysis and one factorization's memory per
    evaluation, and no factorization at all in the adjoint of a single group.

    Memory: feax-cudss keeps up to ``FEAX_CUDSS_FACTOR_CACHE`` entries (1 as
    ``import feax`` sets it) and cannot free one inside ``jit``, so each
    evaluation's entry stays resident until a later one evicts it.

    Parameters
    ----------
    matrix_type : {"spd", "symmetric", "general"}
        cuDSS factorization of the mean matrix (an SPD elasticity / diffusion
        operator after symmetric Dirichlet elimination is ``"spd"``).
    device_id : int
        CUDA device of the factorization.
    scaling : bool
        Apply the shared factorization with a per-case symmetric diagonal
        scaling, ``M_i = S_i K̄⁻¹ S_i`` with ``S_i = sqrt(diag K̄ / diag K_i)``.
        One diagonal product per application; it keeps the shared
        preconditioner effective when the cases' stiffness differs by orders of
        magnitude in places (lattice struts vs void, SIMP designs that have
        separated): a batch of BCC lattices went from up to 2086 CG iterations
        to 68. Default ``False`` (the plain mean preconditioner).
    precision : {"float64", "float32"}
        Precision of the shared factorization. ``"float32"`` factorizes an fp32
        copy of the mean matrix (half the memory; several times faster on GPUs
        with few fp64 units) and applies it to fp32 copies of the residuals; the
        CG itself stays fp64, so only the iteration count can change. No
        refinement: the CG corrects the preconditioner's rounding.

    Requires cuDSS (``feax-cudss``).
    """
    if matrix_type not in _CUDSS_MTYPE:
        raise ValueError(f"matrix_type must be one of {tuple(_CUDSS_MTYPE)}, got {matrix_type!r}.")
    if precision not in ("float64", "float32"):
        raise ValueError(f"precision must be 'float64' or 'float32', got {precision!r}.")
    mtype_id = _CUDSS_MTYPE[matrix_type]
    low = precision == "float32"

    def _cast(values):
        return values.astype(jnp.float32) if low else values

    def _solver(token, solve_with):
        if not low:
            return lambda r: solve_with(token, r, device_id=device_id)
        return lambda r: solve_with(token, r.astype(jnp.float32),
                                    device_id=device_id).astype(r.dtype)

    def preconditioner(op: LinearOperator):
        try:
            from ._cudss_compat import factorize, solve_with
        except ImportError as e:  # pragma: no cover - optional dependency
            raise ImportError(
                "shared_factor() needs cuDSS (pip install feax-cudss); use fe.jacobi() "
                "or an AMG preconditioner otherwise.") from e
        values = op.values
        if values.ndim == 2:
            values = jnp.mean(values, axis=0)
        token = factorize(_cast(values), op.indptr, op.indices,
                          device_id=device_id, mtype_id=mtype_id, mview_id=0)
        solve_one = _solver(token, solve_with)
        if op.batched:
            M = jax.vmap(solve_one)
            if scaling:
                d = op.diag                                             # (N, n)
                s = jnp.sqrt(jnp.mean(d, axis=0)[None, :] / jnp.maximum(d, 1e-300))
                return lambda R: s * M(s * R)
            return M
        return solve_one

    # Token-level access, for feax.vmap: M depends on the operators only
    # through their mean, so the batch may accumulate the mean chunk by chunk,
    # factor(mean, indptr, indices) it, and apply(token) the factorization to
    # every chunk. Passing the previous token re-factorizes in place
    # (refactorize: same symbolic analysis, same memory), so a sequence of
    # groups -- and the adjoint solve after the forward -- reuses one cuDSS
    # entry instead of analyzing and allocating a new one each time.
    def factor(values, indptr, indices, token=None):
        try:
            from ._cudss_compat import factorize, refactorize
        except ImportError as e:  # pragma: no cover - optional dependency
            raise ImportError("shared_factor() needs cuDSS (pip install feax-cudss).") from e
        if token is None:
            return factorize(_cast(values), indptr, indices,
                             device_id=device_id, mtype_id=mtype_id, mview_id=0)
        return refactorize(token, _cast(values))

    def apply(token):
        from ._cudss_compat import solve_with
        return jax.vmap(_solver(token, solve_with))

    preconditioner.__name__ = "shared_factor"
    preconditioner.factor = factor
    preconditioner.apply = apply
    preconditioner.scaling = bool(scaling)
    preconditioner.precision = precision
    return preconditioner


# ---------------------------------------------------------------------------
# AMG
# ---------------------------------------------------------------------------

@dataclass(frozen=True, eq=False)
class AMGOptions:
    """Configuration of the smoothed-aggregation AMG preconditioner (:func:`amg`).

    Parameters
    ----------
    near_nullspace : array, str, or None, default None
        The AMG near-null-space ``B`` — the low-energy modes the coarse grid must
        represent. Accepts three kinds of input:

        - **array** ``(n_dof, k)``: a user-defined near-null-space, used verbatim.
        - **str preset** of a known physics:
            - ``"rigid_body"``: rigid body modes built from the mesh node
              coordinates (6 in 3D, 3 in 2D); the right choice for continuum
              elasticity (single ``vec == dim`` field).
            - ``"constant"``: the constant near-null-space (PyAMG default; correct
              for scalar elliptic problems like Poisson/heat).
            - ``"adaptive_sa"``: *estimate* the near-null-space numerically via
              adaptive smoothed aggregation (PyAMG ``adaptive_sa_solver``).
              ``num_nullspace`` sets how many candidates.
        - **None** (default): rigid body modes for a single ``vec == dim`` field
          (elasticity), else the constant near-null-space.
    num_nullspace : int, optional
        Number of candidate vectors for ``near_nullspace="adaptive_sa"``.
    cycle : str, default "V"
        Multigrid cycle type ("V", "W", "F").
    smoother_omega : float, default 4/3
        Damped-Jacobi relaxation factor. With ``smoother_withrho`` (default) it
        is divided by the spectral radius of ``D⁻¹A`` on each level, so 4/3 is
        PyAMG's own Jacobi default. Without it the factor is used as given, and
        must then be small enough for the mesh (undamped Jacobi diverges on
        elasticity; 0.67 is not enough on stretched elements).
    smoother_sweeps : int, default 2
        Jacobi sweeps per pre/post smoothing.
    smoother_withrho : bool, default True
        Scale the relaxation factor by the spectral radius of ``D⁻¹A`` on each
        level (``omega / rho``). Against a fixed ``omega=0.67`` this took 33 -> 18
        iterations on cubic elements and 2004 -> 142 on 16:1 stretched ones.
    coarse_solver : str, default "pinv"
        AMJax coarse-grid solver ("pinv", "lu", "qr", "jacobi").
    strength : float, optional
        SA strength-of-connection threshold (PyAMG default when None).
    block_size : int, optional
        Size of the nodal blocks the aggregation works on. ``None`` (default):
        the number of components of a single vector field (3 for 3D
        elasticity), else 1. Matters together with ``strength``.
    prolongation : str, default "jacobi"
        How the tentative prolongation is smoothed: ``"jacobi"`` (PyAMG default)
        or ``"energy"`` (energy minimisation, 4 CG steps). On stretched elements
        ``"energy"`` with ``strength`` around 0.1 keeps the coarse levels small.
    rebuild_every : int or None, default None
        Newton-only: how often to rebuild the hierarchy from the *current*
        tangent during a nonlinear solve (the near-null-space is always reused).

        - ``None`` (default): **adaptive lag** — reuse the hierarchy across Newton
          steps and rebuild it only when it has gone stale, detected by the linear
          solve failing to reach ``lag_tol`` (then rebuild + re-solve that step).
          Host Newton loop (eager, not jit/vmap).
        - ``0``: fixed hierarchy (the one built by :func:`amg`) for every Newton
          step. Cheapest and fully traced/jit/vmap/grad-able.
        - ``k >= 1``: host Newton loop, rebuild every ``k`` iterations.

        On the host loop the adjoint rebuilds its hierarchy from the converged
        tangent. Linear solves always use the fixed hierarchy.
    lag_tol : float, default 1e-3
        Adaptive-lag trigger: rebuild when the per-step linear solve's relative
        residual exceeds this.
    """
    near_nullspace: Optional[object] = None
    num_nullspace: Optional[int] = None
    cycle: str = "V"
    smoother_omega: float = 4.0 / 3.0
    smoother_sweeps: int = 2
    smoother_withrho: bool = True
    coarse_solver: str = "pinv"
    strength: Optional[float] = None
    block_size: Optional[int] = None
    prolongation: str = "jacobi"
    rebuild_every: Optional[int] = None
    lag_tol: float = 1e-3

    def __post_init__(self):
        if isinstance(self.near_nullspace, str):
            valid_ns = ("rigid_body", "constant", "adaptive_sa")
            if self.near_nullspace.lower() not in valid_ns:
                raise ValueError(
                    f"Invalid near_nullspace preset: {self.near_nullspace!r}. "
                    f"Choose from {valid_ns}, or pass an (n_dof, k) array."
                )
        if self.prolongation not in ("jacobi", "energy"):
            raise ValueError(
                f"Invalid prolongation: {self.prolongation!r}. Choose 'jacobi' or 'energy'.")


class _SplitCache(dict):
    """BlockSplits by pattern, shared by an AMG preconditioner and its rebuilds.
    Compared by identity: it sits in the pytree's static data, so a rebuilt
    preconditioner keeps the jit cache key of the first."""
    __eq__ = object.__eq__
    __hash__ = object.__hash__


@jax.tree_util.register_pytree_node_class
class AMGPreconditioner:
    """A built AMG hierarchy as a preconditioner (``preconditioner(op) -> M``).

    Created by :func:`amg`. A pytree whose leaves are the hierarchy's arrays, so
    a jitted caller can pass it as an argument of the solve
    (``solver(tp, u0, preconditioner=P)``) instead of baking every level in as a
    constant. ``rebuild(A)`` builds a new hierarchy from a concrete operator on
    the host (used by the Newton host loop; not traceable).

    With a projection that has global columns (macroscopic strains), ``split``
    is the :class:`~feax.solvers.schur.BlockSplit` of the reduced operator and
    the hierarchy is built on its nodal block only. The reduced solvers then
    eliminate the global unknowns exactly (Schur complement); called as a
    plain preconditioner of the whole reduced operator it acts block-diagonally,
    one cycle on the nodal block and ``Kgg⁻¹`` (of the sample) on the rest.

    The hierarchy may be built from a different matrix than the operator it
    preconditions (:func:`amg_from_matrix`, or :meth:`rebuild` with any
    matrix): e.g. the element-wise tangent of a problem whose own tangent is
    too wide for a good coarsening. ``split`` always belongs to the operator's
    pattern; a matrix of another pattern gets its own split, made once per
    pattern and kept with the preconditioner.
    """

    def __init__(self, hierarchy, options: AMGOptions, problem, bc, projection=None,
                 split=None, global_inv=None, _splits=None):
        self.hierarchy = hierarchy
        self.options = options
        self.problem = problem
        self.bc = bc
        self.projection = projection
        self.split = split
        self.global_inv = global_inv
        # BlockSplits by pattern of the matrices the hierarchy is built from;
        # shared by every rebuilt preconditioner (a split is a host pass over
        # the pattern).
        self._splits = _SplitCache() if _splits is None else _splits
        if split is not None and split.pattern_key is not None:
            self._splits.setdefault(split.pattern_key, split)

    # pytree: the hierarchy's arrays are the leaves, everything else is static
    # (the split's index maps are leaves too: arguments, not compiled-in constants)
    def tree_flatten(self):
        return ((self.hierarchy, self.global_inv, self.split),
                (self.options, self.problem, self.bc, self.projection, self._splits))

    @classmethod
    def tree_unflatten(cls, aux, children):
        options, problem, bc, projection, splits = aux
        hierarchy, global_inv, split = children
        obj = cls.__new__(cls)
        obj.hierarchy, obj.global_inv, obj.split = hierarchy, global_inv, split
        obj.options, obj.problem, obj.bc, obj.projection = options, problem, bc, projection
        obj._splits = splits
        return obj

    def split_for(self, A):
        """The :class:`~feax.solvers.schur.BlockSplit` of the pattern of the
        (whole reduced) CSR matrix ``A``, with this preconditioner's global
        unknowns; made on first use and kept."""
        from .schur import BlockSplit, pattern_key
        # fast path: assemblers hand out the same index arrays every time
        # (kept referenced here, so their ids stay theirs)
        ident = ("id", id(A.indptr), id(A.indices))
        hit = self._splits.get(ident)
        if hit is not None and hit[0] is A.indptr and hit[1] is A.indices:
            return hit[2]
        key = pattern_key(A.indptr, A.indices)
        if key not in self._splits:
            self._splits[key] = BlockSplit.from_operator(A, self.split.g)
        self._splits[ident] = (A.indptr, A.indices, self._splits[key])
        return self._splits[key]

    def nodal(self):
        """One cycle of the hierarchy: the preconditioner of the operator it
        was built on (the nodal block when ``split`` is set)."""
        return self.hierarchy.aspreconditioner(cycle=self.options.cycle)

    def __call__(self, op=None):
        M = self.nodal()
        if self.split is None:
            return M
        sp, G = self.split, self.global_inv
        return lambda r: jnp.zeros_like(r).at[sp.p].set(M(r[sp.p])).at[sp.g].set(G @ r[sp.g])

    @property
    def rebuild_every(self):
        return self.options.rebuild_every

    @property
    def lag_tol(self):
        return self.options.lag_tol

    def rebuild(self, A) -> "AMGPreconditioner":
        """A new preconditioner whose hierarchy is built from the concrete
        (BC-applied) CSR matrix ``A`` — host-side, not traceable. With a
        ``split``, ``A`` may be a whole reduced matrix (the operator, or another
        matrix of any pattern: see :meth:`split_for`) or a nodal block."""
        from .amg import build_amg_hierarchy
        if isinstance(A, LinearOperator):
            A = A.csr
        if self.split is not None and A.shape[0] == self.split.n:
            A = self.split_for(A).nodal(A)
        return AMGPreconditioner(
            build_amg_hierarchy(self.problem, self.bc, A, self.options),
            self.options, self.problem, self.bc, self.projection, self.split, self.global_inv,
            self._splits)

    def __repr__(self):
        return f"AMGPreconditioner(levels={len(self.hierarchy.levels)}, options={self.options})"


def amg(problem, bc, traced_params, options: Optional[AMGOptions] = None, *,
        traced_structure=None, symmetric_elimination: bool = True,
        projection=None) -> AMGPreconditioner:
    """Build a smoothed-aggregation AMG preconditioner from a sample operator.

    Assembles one BC-applied Jacobian at ``traced_params`` (on the host, via
    PyAMG — requires the optional ``feax[amg]`` extra) and converts the
    hierarchy to a JAX-native ``amjax.MultilevelSolver``. The returned
    :class:`AMGPreconditioner` applies one multigrid cycle as ``M``; the outer
    Krylov applies the current operator matrix-free, so the fixed hierarchy
    stays usable as the operator changes between solves (parameter sweeps,
    Newton steps — see ``AMGOptions.rebuild_every`` for rebuilding it).

    Parameters
    ----------
    problem, bc :
        The feax Problem and its DirichletBC.
    traced_params : TracedParams
        Sample parameters the hierarchy is built at.
    options : AMGOptions, optional
        Hierarchy / smoother / near-null-space configuration.
    traced_structure : TracedStructure, optional
        Assemble the sample on the TracedStructure path (recommended when the
        solver uses one).
    symmetric_elimination : bool, default True
        Must match the solver's Dirichlet elimination.
    projection : sparse matrix, optional
        The reduced solver's projection (``create_solver(projection=...)``):
        the sample is then the reduced operator ``PᵀJP`` and the near-null-space
        is mapped into the reduced space.

    Examples
    --------
    >>> P = fe.amg(problem, bc, tp, fe.AMGOptions(near_nullspace="rigid_body"))
    >>> solver = fe.create_solver(problem, bc, fe.KrylovSolverOptions(solver="cg"),
    ...                           preconditioner=P, linear=True,
    ...                           traced_params=tp, traced_structure=ts)
    >>> u = jax.jit(lambda tp, ts, P: solver(tp, u0, traced_structure=ts,
    ...                                      preconditioner=P))(tp, ts, P)
    """
    from ..utils import zero_like_initial_guess
    from .amg import build_amg_hierarchy

    if options is None:
        options = AMGOptions()
    if not isinstance(options, AMGOptions):
        raise TypeError(f"options must be AMGOptions, got {type(options).__name__}.")
    if traced_params is None:
        raise ValueError("amg() needs sample traced_params to assemble the operator "
                         "the hierarchy is built from.")

    initial = zero_like_initial_guess(problem, bc)
    if projection is None:
        from ..assembler import create_J_bc_csr_parametric
        J_csr = create_J_bc_csr_parametric(problem, symmetric=symmetric_elimination)
        sample = J_csr(initial, traced_params, bc, traced_structure)
        build_options = options
    else:
        from ..asd import reduced_assembler
        from ..assembler import create_matfree_res_J_parametric
        from .reduced import _reduced_amg_options
        from .schur import BlockSplit, global_columns
        P = projection
        matfree = create_matfree_res_J_parametric(problem, symmetric=True)
        _, J_mv = matfree(initial, traced_params, bc, traced_structure)
        sample = reduced_assembler(P, problem)(
            lambda v: P.T @ J_mv(P @ v), initial, traced_params, bc, traced_structure)
        return amg_from_matrix(problem, bc, sample, options, projection=P)

    hierarchy = build_amg_hierarchy(problem, bc, sample, build_options)
    return AMGPreconditioner(hierarchy, build_options, problem, bc, projection)


def amg_from_matrix(problem, bc, matrix, options: Optional[AMGOptions] = None, *,
                    projection=None, operator=None) -> AMGPreconditioner:
    """An AMG preconditioner whose hierarchy is built from a given CSR ``matrix``.

    Nothing is assembled: ``matrix`` is any BC-applied CSR matrix (reduced,
    ``PᵀAP``, when ``projection`` is given), and need not be the operator the
    preconditioner is applied to. Typical use: the operator is wide (a
    smoothed-strain tangent couples the nodes around every edge) while a
    narrower matrix of the same problem — its element-wise tangent — coarsens
    well. ``problem`` and ``bc`` give only the rigid-body near-null-space (mesh
    coordinates, Dirichlet rows), so any problem with the mesh will do.

    With a projection whose global columns are macroscopic strains, the
    hierarchy is built on the nodal block of ``matrix`` and the returned
    preconditioner carries the :class:`~feax.solvers.schur.BlockSplit` of the
    ``operator`` pattern (default: that of ``matrix``) for the exact
    elimination of the global unknowns (:func:`feax.solvers.schur.amg_schur_solver`).
    Rebuild later with :meth:`AMGPreconditioner.rebuild` from a matrix of
    either pattern.
    """
    from .amg import build_amg_hierarchy
    if options is None:
        options = AMGOptions()
    if not isinstance(options, AMGOptions):
        raise TypeError(f"options must be AMGOptions, got {type(options).__name__}.")
    if isinstance(matrix, LinearOperator):
        matrix = matrix.csr
    if projection is None:
        hierarchy = build_amg_hierarchy(problem, bc, matrix, options)
        return AMGPreconditioner(hierarchy, options, problem, bc, None)

    from .reduced import _reduced_amg_options
    from .schur import BlockSplit, global_columns, pattern_key
    P = projection
    n_red = int(P.shape[1])
    if matrix.shape[0] != n_red:
        raise ValueError(f"matrix has {matrix.shape[0]} rows; the projection has {n_red} columns")
    build_options = _reduced_amg_options(options, problem, bc, P, n_red)
    g = global_columns(P)
    if not g.size:
        hierarchy = build_amg_hierarchy(problem, bc, matrix, build_options)
        return AMGPreconditioner(hierarchy, build_options, problem, bc, projection)
    # dense macroscopic-strain rows/columns: build on the nodal block
    build_split = BlockSplit.from_operator(matrix, g)
    split = build_split
    if operator is not None:
        if isinstance(operator, LinearOperator):
            operator = operator.csr
        if pattern_key(operator.indptr, operator.indices) != build_split.pattern_key:
            split = BlockSplit.from_operator(operator, g)
    _, _, _, Kgg = build_split.split(matrix)
    ns = build_options.near_nullspace
    if ns is not None and not isinstance(ns, str):
        build_options = dataclasses.replace(build_options,
                                            near_nullspace=build_split.restrict_rows(ns))
    hierarchy = build_amg_hierarchy(problem, bc, build_split.nodal(matrix), build_options)
    return AMGPreconditioner(hierarchy, build_options, problem, bc, projection, split,
                             jnp.linalg.inv(Kgg),
                             _SplitCache({build_split.pattern_key: build_split}))


__all__ = [
    "AMGOptions",
    "AMGPreconditioner",
    "LinearOperator",
    "amg",
    "amg_from_matrix",
    "jacobi",
    "shared_factor",
    "as_pytree",
]
