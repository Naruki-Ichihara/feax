"""Automatic Sparse Differentiation (ASD) utilities, built on `asdex`.

feax's standard volume assembly does NOT go through this module: the
element-dense ``jacfwd`` + slot-map scatter is already optimal when the
sparsity is the mesh connectivity (a global coloring would need ``max row nnz``
colors — more kernel evaluations than the element dimension). This module
covers the places where a sparse operator is needed but its pattern is *not*
the plain connectivity:

* **extra residual terms** — arbitrary user coupling with unknown sparsity:
  :func:`detect_jacobian_pattern` / :func:`sparse_jacobian_fn` (used by the
  assembled ``extra_residual_fn`` solver path, enabling direct solvers).
* **reduced periodic operators** ``PᵀJP`` — pattern by boolean triple product
  (:func:`reduced_operator_pattern`), values by colored probes of the
  matrix-free action (:func:`operator_assembler`); enables direct/AMG solves
  for periodic problems.
* **design-space Hessians** ``d²J/dρ²`` — :func:`sparse_hessian_fn` with
  symmetric (star) coloring + HVPs, for second-order design optimization.
* **verification** — :func:`verify_jacobian_pattern` checks feax's hand-built
  CSR pattern against detection on the actual residual.

All factories return functions with a FIXED sparsity structure (jit-safe) that
produce :class:`feax.csr.CSRMatrix` — the operator type the feax solver stack
consumes.
"""

from typing import Callable, Optional, Tuple

import numpy as onp
import scipy.sparse as sp

import jax
import jax.numpy as np

try:
    import asdex
except ImportError as exc:  # pragma: no cover - environment dependent
    raise ImportError(
        "feax.asd needs 'asdex' (sparse automatic differentiation), which is "
        "an optional dependency: pip install \"feax[asd]\". The reduced / "
        "periodic solvers with a preconditioner, assembled extra residuals, "
        "feax.flat and feax.experimental.smoothed_strain all go through it."
    ) from exc

from .csr import CSRMatrix

__all__ = [
    "detect_jacobian_pattern",
    "detect_hessian_pattern",
    "connectivity_pattern",
    "reduced_operator_pattern",
    "sparse_jacobian_fn",
    "parametric_sparse_jacobian_fn",
    "sparse_hessian_fn",
    "operator_assembler",
    "galerkin_slot_map",
    "galerkin_apply",
    "galerkin_device_arrays",
    "galerkin_assembler",
    "reduced_assembler",
    "merge_csr_patterns",
    "verify_jacobian_pattern",
    "verify_tangent",
]


# ---------------------------------------------------------------------------
# Pattern coercion / algebra
# ---------------------------------------------------------------------------

def _to_scipy_pattern(pattern) -> sp.csr_matrix:
    """Coerce a pattern (scipy sparse / BCOO / dense / asdex SparsityPattern /
    CSRMatrix) to a canonical boolean scipy CSR with sorted indices."""
    from jax.experimental.sparse import BCOO
    if isinstance(pattern, asdex.SparsityPattern):
        A = sp.coo_matrix(
            (onp.ones(len(pattern.rows), bool),
             (onp.asarray(pattern.rows), onp.asarray(pattern.cols))),
            shape=pattern.shape)
    elif isinstance(pattern, CSRMatrix):
        A = sp.csr_matrix(
            (onp.ones(pattern.nse, bool), onp.asarray(pattern.indices),
             onp.asarray(pattern.indptr)), shape=pattern.shape)
    elif sp.issparse(pattern):
        A = pattern.astype(bool)
    elif isinstance(pattern, BCOO):
        idx = onp.asarray(pattern.indices)
        A = sp.coo_matrix((onp.ones(idx.shape[0], bool), (idx[:, 0], idx[:, 1])),
                          shape=pattern.shape)
    else:
        A = sp.csr_matrix(onp.asarray(pattern) != 0)
    A = A.tocsr()
    A.sum_duplicates()
    A.sort_indices()
    return A


def _sparsity_from_scipy(A: sp.csr_matrix) -> "asdex.SparsityPattern":
    coo = A.tocoo()
    return asdex.SparsityPattern(coo.row.astype(onp.int32),
                                 coo.col.astype(onp.int32),
                                 tuple(int(s) for s in coo.shape))


def _slot_keys(pat: sp.csr_matrix) -> onp.ndarray:
    """Sorted ``row*ncols + col`` key of every CSR slot (indices sorted)."""
    rows = onp.repeat(onp.arange(pat.shape[0], dtype=onp.int64),
                      onp.diff(pat.indptr))
    return rows * pat.shape[1] + pat.indices.astype(onp.int64)


def _csr_slots(pat: sp.csr_matrix, rows, cols) -> onp.ndarray:
    """CSR data-slot index of each ``(row, col)`` pair (all must be in ``pat``)."""
    keys = _slot_keys(pat)
    q = onp.asarray(rows, onp.int64) * pat.shape[1] + onp.asarray(cols, onp.int64)
    slots = onp.searchsorted(keys, q)
    assert q.size == 0 or (keys[slots] == q).all(), \
        "(row, col) entries not contained in the CSR pattern"
    return slots.astype(onp.int32)


def detect_jacobian_pattern(f: Callable, x_sample) -> sp.csr_matrix:
    """Global Jacobian sparsity of ``f`` (valid for all inputs) as boolean CSR.

    Uses asdex's jaxpr abstract interpretation — no derivative evaluation.
    """
    from feax.assembler import assembly_scatter_mode
    with assembly_scatter_mode("atomic"):          # asdex follows segment_sum, not fan-in gathers
        return _to_scipy_pattern(asdex.jacobian_sparsity(f, x_sample))


def detect_hessian_pattern(f: Callable, x_sample) -> sp.csr_matrix:
    """Global Hessian sparsity of scalar ``f`` as boolean CSR."""
    from feax.assembler import assembly_scatter_mode
    with assembly_scatter_mode("atomic"):
        return _to_scipy_pattern(asdex.hessian_sparsity(f, x_sample))


def connectivity_pattern(problem) -> sp.csr_matrix:
    """feax's assembled CSR pattern (mesh connectivity) as boolean CSR.

    Requires ``MatrixView.FULL`` (UPPER/LOWER store a triangular view whose
    pattern is not the full operator's).
    """
    from .problem import MatrixView
    if problem.matrix_view is not MatrixView.FULL:
        raise ValueError("connectivity_pattern requires MatrixView.FULL")
    n = problem.num_total_dofs_all_vars
    indptr = onp.asarray(problem.csr_indptr)
    indices = onp.asarray(problem.csr_indices)
    A = sp.csr_matrix((onp.ones(indices.size, bool), indices, indptr), shape=(n, n))
    A.sort_indices()
    return A


def reduced_operator_pattern(P, K_pattern) -> sp.csr_matrix:
    """Sparsity of the Galerkin product ``PᵀKP`` by boolean triple product.

    ``P`` is the (n_full, n_reduced) prolongation (BCOO/scipy/dense);
    ``K_pattern`` any pattern accepted by this module (e.g.
    :func:`connectivity_pattern`). Exact for boolean algebra — a superset of the
    numerical pattern, which is what coloring/decompression need.
    """
    Pp = _to_scipy_pattern(P).astype(onp.float64)
    Kp = _to_scipy_pattern(K_pattern).astype(onp.float64)
    R = (Pp.T @ Kp @ Pp).tocsr()
    return _to_scipy_pattern(R)


def merge_csr_patterns(pattern_a, pattern_b) -> dict:
    """Union of two CSR patterns plus the maps to assemble/transpose on it.

    Returns a dict with the merged ``indptr``/``indices`` (int32 JAX arrays),
    ``nnz``, ``shape``, data-slot maps ``slots_a``/``slots_b`` (aligned with each
    input pattern's CSR order), and transpose maps ``T_perm``/``T_indptr``/
    ``T_indices`` for :func:`feax.csr.transpose_with_maps`.
    """
    A = _to_scipy_pattern(pattern_a)
    B = _to_scipy_pattern(pattern_b)
    assert A.shape == B.shape, "patterns must share a shape"
    M = (A + B).tocsr()
    M.sum_duplicates()
    M.sort_indices()

    rows_a = onp.repeat(onp.arange(A.shape[0], dtype=onp.int64), onp.diff(A.indptr))
    rows_b = onp.repeat(onp.arange(B.shape[0], dtype=onp.int64), onp.diff(B.indptr))
    slots_a = _csr_slots(M, rows_a, A.indices)
    slots_b = _csr_slots(M, rows_b, B.indices)

    # transpose maps: CSR of Mᵀ whose data carries the source slot index
    nnz = int(M.nnz)
    S = sp.csr_matrix((onp.arange(nnz, dtype=onp.int64), M.indices, M.indptr),
                      shape=M.shape)
    ST = S.T.tocsr()
    ST.sort_indices()

    return dict(
        indptr=np.asarray(M.indptr.astype(onp.int32)),
        indices=np.asarray(M.indices.astype(onp.int32)),
        nnz=nnz,
        shape=tuple(int(s) for s in M.shape),
        slots_a=np.asarray(slots_a),
        slots_b=np.asarray(slots_b),
        T_perm=np.asarray(ST.data.astype(onp.int32)),
        T_indptr=np.asarray(ST.indptr.astype(onp.int32)),
        T_indices=np.asarray(ST.indices.astype(onp.int32)),
    )


# ---------------------------------------------------------------------------
# Sparse function factories (fixed structure -> CSRMatrix, jit-safe)
# ---------------------------------------------------------------------------

def _csr_producer(coloring, compressed_fn) -> Tuple[Callable, sp.csr_matrix]:
    """Wrap an asdex compressed-AD function into ``x -> CSRMatrix``."""
    pat = _to_scipy_pattern(coloring.sparsity)
    slots = np.asarray(_csr_slots(pat, coloring.sparsity.rows, coloring.sparsity.cols))
    indptr = np.asarray(pat.indptr.astype(onp.int32))
    indices = np.asarray(pat.indices.astype(onp.int32))
    nnz, shape = int(pat.nnz), tuple(int(s) for s in pat.shape)

    def fn(x):
        if nnz == 0:
            return CSRMatrix(np.zeros(0), indptr, indices, shape)
        B = compressed_fn(x)
        data_pat = asdex.decompress_data(B, coloring)
        data = np.zeros(nnz, data_pat.dtype).at[slots].set(data_pat)
        return CSRMatrix(data, indptr, indices, shape)

    return fn, pat


def sparse_jacobian_fn(f: Callable, x_sample=None, pattern=None, *,
                       mode=None) -> Tuple[Callable, sp.csr_matrix]:
    """Sparse Jacobian of ``f`` with a fixed structure.

    Detects the sparsity from ``f``/``x_sample`` (or uses the given ``pattern``
    superset), colors it, and returns ``(jac_fn, pattern_csr)`` where
    ``jac_fn(x) -> CSRMatrix`` runs one JVP/VJP per color (jit-safe, fixed
    structure). Cost per call: ``num_colors`` AD passes of ``f``.
    """
    if pattern is None:
        if x_sample is None:
            raise ValueError("sparse_jacobian_fn needs x_sample (for detection) "
                             "or an explicit pattern")
        from feax.assembler import assembly_scatter_mode
        with assembly_scatter_mode("atomic"):      # asdex follows segment_sum, not fan-in gathers
            sparsity = asdex.jacobian_sparsity(f, x_sample)
    else:
        sparsity = _sparsity_from_scipy(_to_scipy_pattern(pattern))
    coloring = asdex.jacobian_coloring_from_sparsity(sparsity, mode=mode)
    compressed_fn = asdex.compressed_jacobian_from_coloring(f, coloring)
    return _csr_producer(coloring, compressed_fn)


def parametric_sparse_jacobian_fn(f: Callable, x_sample, p_sample, *,
                                  mode=None) -> Tuple[Callable, sp.csr_matrix]:
    """Sparse Jacobian in ``x`` of ``f(x, p)``, with ``p`` a runtime argument.

    Like :func:`sparse_jacobian_fn`, but the returned ``jac_fn(x, p)`` takes the
    parameters ``p`` (any pytree) at call time, so a jitted caller does not bake
    them in. The sparsity is detected once from ``f(·, p_sample)``; asdex
    analyses the program structurally, so the pattern does not depend on the
    values of ``p``.
    """
    from feax.assembler import assembly_scatter_mode
    with assembly_scatter_mode("atomic"):
        sparsity = asdex.jacobian_sparsity(lambda x: f(x, p_sample), x_sample)
    coloring = asdex.jacobian_coloring_from_sparsity(sparsity, mode=mode)
    pat = _to_scipy_pattern(coloring.sparsity)
    slots = np.asarray(_csr_slots(pat, coloring.sparsity.rows, coloring.sparsity.cols))
    indptr = np.asarray(pat.indptr.astype(onp.int32))
    indices = np.asarray(pat.indices.astype(onp.int32))
    nnz, shape = int(pat.nnz), tuple(int(s) for s in pat.shape)

    def fn(x, p):
        if nnz == 0:
            return CSRMatrix(np.zeros(0), indptr, indices, shape)
        B = asdex.compressed_jacobian_from_coloring(lambda y: f(y, p), coloring)(x)
        data_pat = asdex.decompress_data(B, coloring)
        data = np.zeros(nnz, data_pat.dtype).at[slots].set(data_pat)
        return CSRMatrix(data, indptr, indices, shape)

    return fn, pat


def sparse_hessian_fn(f: Callable, x_sample=None, pattern=None, *,
                      mode=None, symmetric=True) -> Tuple[Callable, sp.csr_matrix]:
    """Sparse Hessian of scalar ``f`` with a fixed structure.

    Star (symmetric) coloring + one HVP per color. Returns
    ``(hess_fn, pattern_csr)`` with ``hess_fn(x) -> CSRMatrix``. Intended e.g.
    for design-space Hessians ``d²J/dρ²`` in second-order topology
    optimization, where the pattern is the filter-stencil overlap.
    """
    if pattern is None:
        if x_sample is None:
            raise ValueError("sparse_hessian_fn needs x_sample (for detection) "
                             "or an explicit pattern")
        from feax.assembler import assembly_scatter_mode
        with assembly_scatter_mode("atomic"):
            sparsity = asdex.hessian_sparsity(f, x_sample)
    else:
        sparsity = _sparsity_from_scipy(_to_scipy_pattern(pattern))
    coloring = asdex.hessian_coloring_from_sparsity(sparsity, mode=mode,
                                                    symmetric=symmetric)
    compressed_fn = asdex.compressed_hessian_from_coloring(f, coloring)
    return _csr_producer(coloring, compressed_fn)


def operator_assembler(pattern, *, mode="fwd") -> Callable:
    """Assembler for LINEAR operators known only through their matvec.

    Colors ``pattern`` once; the returned ``assemble(matvec) -> CSRMatrix``
    materializes any linear operator with that sparsity using ``num_colors``
    matvec probes (colored JVPs at 0). Used for the reduced periodic operator
    ``PᵀJP``, whose action exists matrix-free but whose assembled form is
    needed for direct/AMG solves.
    """
    pat = _to_scipy_pattern(pattern)
    sparsity = _sparsity_from_scipy(pat)
    coloring = asdex.jacobian_coloring_from_sparsity(sparsity, mode=mode)
    x0 = np.zeros(pat.shape[1])

    def assemble(matvec: Callable) -> CSRMatrix:
        compressed_fn = asdex.compressed_jacobian_from_coloring(matvec, coloring)
        fn, _ = _csr_producer(coloring, compressed_fn)
        return fn(x0)

    return assemble


# Reduced slots fed by at most this many (J slot, P pair) contributions are
# summed by unrolled gathers; the few wider ones (macroscopic-strain rows and
# columns) by a segmented scan over their own entries.
GALERKIN_GATHER_FANIN = 16


def galerkin_slot_map(P, indptr, indices, pattern=None) -> dict:
    """Fixed map from the data of a CSR matrix ``J`` (pattern ``indptr`` /
    ``indices``) to the data of ``PᵀJP``, built once on the host.

    Every reduced entry is a fixed linear combination of the entries of ``J``::

        (PᵀJP)[a, b] = Σ_{(i, j) ∈ J} P[i, a] · J[i, j] · P[j, b]

    so the product at any ``J`` is a gather of ``J.data``, a scale, and a
    segmented sum: :func:`galerkin_apply`, pure JAX (``jax.jit``-able, runs on
    the device). The number of terms is ``Σ_(i,j) nnz(P[i]) · nnz(P[j])``,
    about ``nnz(J)`` times a small factor for a periodic ``P`` with
    macroscopic strains (a paired node's row of ``P`` holds its master and the
    strains acting on the offset). ``pattern`` (default: the exact pattern of
    the product) may be any superset.

    Returns a dict of host arrays and sizes, consumed by :func:`galerkin_apply`.
    """
    idx = onp.asarray(P.indices)
    P_sp = sp.coo_matrix((onp.asarray(P.data, onp.float64), (idx[:, 0], idx[:, 1])),
                         shape=tuple(int(n) for n in P.shape)).tocsr()
    P_sp.sum_duplicates()
    P_sp.sort_indices()
    n_full, n_red = P_sp.shape
    indptr = onp.asarray(indptr, onp.int64)
    cols = onp.asarray(indices, onp.int64)
    rows = onp.repeat(onp.arange(n_full, dtype=onp.int64), onp.diff(indptr))

    # Expand every J slot s = (i, j) into its nnz(P[i]) x nnz(P[j]) terms.
    p_ptr = P_sp.indptr.astype(onp.int64)
    p_len = onp.diff(p_ptr)
    li, lj = p_len[rows], p_len[cols]
    count = li * lj
    total = int(count.sum())
    src = onp.repeat(onp.arange(rows.size, dtype=onp.int64), count)
    k = onp.arange(total, dtype=onp.int64) - onp.repeat(onp.cumsum(count) - count, count)
    lj_t = lj[src]
    ea = p_ptr[rows[src]] + k // lj_t
    eb = p_ptr[cols[src]] + k % lj_t
    del k, lj_t
    coef = P_sp.data[ea] * P_sp.data[eb]
    keys = P_sp.indices[ea].astype(onp.int64) * n_red + P_sp.indices[eb]
    del ea, eb

    # One sort of the terms by their reduced (row, col) key gives the reduced
    # pattern, every term's slot, and the slot-sorted order the sums need.
    order = onp.argsort(keys, kind="stable")
    keys = keys[order]
    src, coef = src[order], coef[order]
    del order
    first = onp.concatenate([[True], keys[1:] != keys[:-1]]) if total else onp.zeros(0, bool)
    starts = onp.flatnonzero(first)
    lens = onp.diff(onp.append(starts, total))
    uniq = keys[starts]
    del keys, first
    if pattern is None:
        counts = onp.bincount((uniq // n_red).astype(onp.int64), minlength=n_red)
        red_indptr = onp.concatenate([[0], onp.cumsum(counts)])
        red_indices = uniq % n_red
        slot = onp.arange(len(uniq), dtype=onp.int64)
    else:
        pat = _to_scipy_pattern(pattern)
        assert pat.shape == (n_red, n_red), "pattern must be (n_reduced, n_reduced)"
        red_indptr, red_indices = pat.indptr, pat.indices
        slot = _csr_slots(pat, uniq // n_red, uniq % n_red).astype(onp.int64)
    nnz = int(red_indptr[-1])

    narrow = lens <= GALERKIN_GATHER_FANIN
    wide_entries = onp.repeat(~narrow, lens)
    wide_dst = onp.repeat(slot[~narrow], lens[~narrow])
    return dict(
        src=src.astype(onp.int32), coef=coef,
        # narrow reduced slots: unrolled gathers over their contiguous entries
        n_slot=slot[narrow].astype(onp.int32), n_start=starts[narrow].astype(onp.int32),
        n_len=lens[narrow].astype(onp.int32),
        fanin=int(lens[narrow].max()) if narrow.any() else 0,
        # wide reduced slots: a segmented scan over their (contiguous, sorted) entries
        w_entries=onp.flatnonzero(wide_entries).astype(onp.int32),
        w_dst=wide_dst.astype(onp.int32),
        indptr=onp.asarray(red_indptr, onp.int32), indices=onp.asarray(red_indices, onp.int32),
        nnz=nnz, shape=(int(n_red), int(n_red)), terms=total,
    )


_GALERKIN_ARRAYS = ("src", "coef", "n_slot", "n_start", "n_len", "w_entries", "w_dst",
                    "indptr", "indices")


def galerkin_device_arrays(maps) -> dict:
    """The arrays of a :func:`galerkin_slot_map` on the device, to pass to
    :func:`galerkin_apply` as a (jit) *argument*: closed over by a jitted
    function they would be compiled in as constants, nnz-sized."""
    return {k: np.asarray(maps[k]) for k in _GALERKIN_ARRAYS}


def galerkin_apply(data, maps, arrays=None) -> CSRMatrix:
    """``PᵀJP`` from ``J.data`` and a :func:`galerkin_slot_map` (pure JAX).

    ``arrays`` (default: taken from ``maps``) are the map's arrays, e.g.
    :func:`galerkin_device_arrays` passed into a jitted caller as an argument.
    """
    from .assembler import sorted_segment_sum
    A = galerkin_device_arrays(maps) if arrays is None else arrays
    nnz = maps["nnz"]
    terms = np.asarray(data)[A["src"]] * A["coef"].astype(data.dtype)
    m = terms.shape[0]
    padded = np.concatenate([terms, np.zeros(1, terms.dtype)])
    start, length = A["n_start"], A["n_len"]
    total = np.zeros(start.shape[0], terms.dtype)
    for j in range(maps["fanin"]):
        total = total + padded[np.where(j < length, start + j, m)]
    out = np.zeros(nnz, terms.dtype).at[A["n_slot"]].set(
        total, unique_indices=True, indices_are_sorted=True)
    if A["w_dst"].shape[0]:
        out = out + sorted_segment_sum(terms[A["w_entries"]], A["w_dst"], num_segments=nnz)
    return CSRMatrix(out, A["indptr"], A["indices"], maps["shape"])


def galerkin_assembler(P, problem, pattern=None, *, symmetric: bool = True) -> Callable:
    """Assembler of the reduced operator ``PᵀJP`` from the assembled ``J``.

    Returns ``assemble(sol, traced_params, bc, ts=None) -> CSRMatrix`` on
    ``pattern`` (default: :func:`reduced_operator_pattern` of ``P`` and the mesh
    connectivity): feax assembles the BC-applied tangent ``J`` in CSR form and
    the product is a fixed gather/segment-sum of its data
    (:func:`galerkin_slot_map`) on the device. Call it eagerly: the assembly
    and the product are compiled with their nnz-sized maps as arguments (under
    an outer ``jax.jit`` it still works, the maps then compiled in as constants).

    The alternative, :func:`operator_assembler`, probes the matrix-free action
    with one matvec per color, and a coloring needs at least as many colors as
    the widest row of the pattern. That is the mesh connectivity for a plain
    periodic ``P`` (some tens to a hundred), but a ``P`` with a dense column —
    a macroscopic strain shared by every paired node — couples that dof to
    thousands of others, and probing becomes thousands of matvecs. The product
    costs one assembly whatever the pattern.
    """
    from .assembler import create_J_bc_csr_parametric

    pat = _to_scipy_pattern(reduced_operator_pattern(P, connectivity_pattern(problem))
                            if pattern is None else pattern)
    maps = galerkin_slot_map(P, onp.asarray(problem.csr_indptr),
                             onp.asarray(problem.csr_indices), pat)
    J_fn = create_J_bc_csr_parametric(problem, symmetric=symmetric)
    arrays = galerkin_device_arrays(maps)
    product = jax.jit(lambda data, arrays: galerkin_apply(data, maps, arrays).data)

    J_data = jax.jit(lambda sol, traced_params, bc, ts: J_fn(sol, traced_params, bc, ts).data)

    def assemble(sol, traced_params, bc, ts=None) -> CSRMatrix:
        if any(isinstance(x, jax.core.Tracer) for x in jax.tree_util.tree_leaves(
                (sol, traced_params, bc, ts))):
            return galerkin_apply(J_fn(sol, traced_params, bc, ts).data, maps, arrays)
        return CSRMatrix(product(J_data(sol, traced_params, bc, ts), arrays),
                         arrays["indptr"], arrays["indices"], maps["shape"])

    return assemble


# Above this many nonzeros in a row of the reduced pattern (a lower bound on the
# number of colors), PᵀJP is formed from the assembled J instead of probed.
PROBE_MAX_ROW_NNZ = 512


def reduced_assembler(P, problem, *, symmetric: bool = True) -> Callable:
    """``assemble(matvec, sol, traced_params, bc, ts) -> CSRMatrix`` of the reduced
    operator ``PᵀJP`` at ``sol``, by whichever of colored probing of ``matvec``
    (:func:`operator_assembler`) and the product of the assembled ``J``
    (:func:`galerkin_assembler`) suits the pattern: see the latter. Both are
    pure JAX; ``traceable`` says whether callers should trace it into their own
    jit (probing) or call it eagerly (the product: its maps are arguments of its
    own compiled kernels, not constants of the caller's)."""
    pattern = reduced_operator_pattern(P, connectivity_pattern(problem))
    widest = int(onp.diff(pattern.indptr).max()) if pattern.shape[0] else 0
    if widest <= PROBE_MAX_ROW_NNZ:
        probe = operator_assembler(pattern)
        assemble = lambda matvec, sol, traced_params, bc, ts=None: probe(matvec)
        assemble.traceable = True       # pure JAX: may run under jax.jit
    else:
        product = galerkin_assembler(P, problem, pattern, symmetric=symmetric)
        assemble = lambda matvec, sol, traced_params, bc, ts=None: product(sol, traced_params, bc, ts)
        assemble.traceable = False      # eager: device kernels with their maps as arguments
    return assemble


# ---------------------------------------------------------------------------
# Verification
# ---------------------------------------------------------------------------

def verify_jacobian_pattern(problem, traced_params, ts=None) -> dict:
    """Check feax's hand-built CSR pattern against detection on the residual.

    Detects the true Jacobian sparsity of the assembled (bulk, no-BC) residual
    via asdex and compares with :func:`connectivity_pattern`. Soundness requires
    ``detected ⊆ connectivity``; ``coverage`` reports how much of the
    connectivity pattern is actually used (element blocks may hold structural
    zeros). Returns ``dict(ok, num_detected, num_pattern, num_missing,
    coverage)``.
    """
    import jax.flatten_util
    from .assembler import get_res

    n = problem.num_total_dofs_all_vars

    def residual(u):
        sol_list = problem.unflatten_fn_sol_list(u)
        res_list = get_res(problem, sol_list, traced_params, ts)
        return jax.flatten_util.ravel_pytree(res_list)[0]

    detected = detect_jacobian_pattern(residual, np.zeros(n))
    conn = connectivity_pattern(problem)
    missing = (detected.astype(onp.int8) - conn.astype(onp.int8)) > 0
    return dict(
        ok=int(missing.nnz) == 0,
        num_detected=int(detected.nnz),
        num_pattern=int(conn.nnz),
        num_missing=int(missing.nnz),
        coverage=float(detected.nnz / max(conn.nnz, 1)),
    )


def verify_tangent(K, residual: Callable, u, *, projection=None, bc=None,
                   num_vectors: int = 3, seed: int = 0, rtol: float = 1e-8) -> dict:
    """Check an assembled tangent against the directional derivative of the residual.

    ``K`` (a :class:`~feax.csr.CSRMatrix`, or anything with ``K @ v``) is the
    tangent at ``u`` of ``residual(u)`` (full dof vector, no BCs applied). With
    ``bc`` its Dirichlet rows and columns are identity (symmetric
    elimination); with ``projection`` ``P`` it is the reduced ``PᵀK_bcP``. The
    reference action is the JVP of ``residual`` under the same convention::

        v ↦ Pᵀ (f ⊙ J(f ⊙ Pv) + (1 - f) ⊙ Pv),   f = 0 on the Dirichlet rows

    so a hand-assembled tangent — of a problem feax does not assemble itself
    — is tested without forming the dense matrix. For random vectors ``v``,
    ``w`` it reports the relative action error ``|Kv - J v| / |J v|`` and the
    symmetry defect ``|wᵀKv - vᵀKw| / (|K v| |w|)`` (the latter meaningful for
    an energy's tangent). Companion of :func:`verify_jacobian_pattern`.

    Returns ``dict(ok, action_error, symmetry_error)``; ``ok`` when the action
    error is below ``rtol``.
    """
    n_full = int(onp.asarray(u).shape[0])
    free = np.ones(n_full)
    if bc is not None and onp.asarray(bc.bc_rows).size:
        free = free.at[np.asarray(bc.bc_rows)].set(0.0)
    if projection is None:
        lift, restrict, n = (lambda v: v), (lambda v: v), n_full
    else:
        P = projection
        lift, restrict, n = (lambda v: P @ v), (lambda v: P.T @ v), int(P.shape[1])

    @jax.jit
    def reference(v):
        w = lift(v)
        jw = jax.jvp(residual, (u,), (free * w,))[1]
        return restrict(free * jw + (1.0 - free) * w)

    rng = onp.random.default_rng(seed)
    vs = [np.asarray(rng.standard_normal(n)) for _ in range(max(num_vectors, 2))]
    act, sym = 0.0, 0.0
    for i, v in enumerate(vs[:num_vectors]):
        kv, ref = K @ v, reference(v)
        act = max(act, float(np.linalg.norm(kv - ref) / (np.linalg.norm(ref) + 1e-300)))
        w = vs[(i + 1) % len(vs)]
        kw = K @ w
        sym = max(sym, float(abs(w @ kv - v @ kw)
                             / (np.linalg.norm(kv) * np.linalg.norm(w) + 1e-300)))
    return dict(ok=act <= rtol, action_error=act, symmetry_error=sym)
