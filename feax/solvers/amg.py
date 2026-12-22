"""Algebraic multigrid hierarchy builder (PyAMG hierarchy -> AMJax/JAX).

Builds a smoothed-aggregation AMG hierarchy on the host (PyAMG, from an
assembled CSR operator) and converts it to a JAX-native
``amjax.MultilevelSolver``. The user-facing preconditioner built on it is
:func:`feax.solvers.preconditioners.amg` (:class:`AMGPreconditioner`), which
applies one multigrid cycle as ``M`` for a matrix-free outer Krylov solve.

Why this shape:
- AMG for vector elasticity/structural problems needs the **near-null-space**
  (rigid body modes) to build a good coarse space. PyAMG's
  ``smoothed_aggregation_solver(A, B=...)`` takes it as a first-class argument;
  we generate the rigid body modes from the mesh node coordinates.
- AMJax's JAX-side V-cycle implements only a Jacobi smoother, and *undamped*
  Jacobi diverges on elasticity, so the smoother is damped Jacobi with the
  factor scaled by the spectral radius of ``D⁻¹A`` on each level.
- The level matrices are stored in ELL layout (:class:`ELLMatrix`): the cycle
  only multiplies with them, and a gather + row sum is several times faster on
  a GPU than AMJax's BCOO product.
- The hierarchy is fixed (built from a sample matrix); the outer Krylov applies
  the current operator matrix-free and uses this AMG cycle as the preconditioner.
  An outer Krylov (gmres/cg/bicgstab) makes the fixed-hierarchy preconditioner
  robust to the operator changing between solves (Newton / parameter sweeps).

Requires the optional ``feax[amg]`` dependency (``amjax`` + ``pyamg``).
"""

import jax
import jax.numpy as jnp
import numpy as onp

from ..csr import CSRMatrix


@jax.tree_util.register_pytree_node_class
class ELLMatrix:
    """A sparse matrix in ELL layout (fixed row width), for the cycle's products.

    ``A @ x`` is one gather and a row sum, several times faster on a GPU than the
    scatter-add of a COO product. Rows shorter than the width are padded with
    zero entries pointing at column 0.
    """

    def __init__(self, data, cols, shape):
        self.data, self.cols, self.shape = data, cols, tuple(shape)

    @property
    def dtype(self):
        return self.data.dtype

    def __matmul__(self, x):
        return (self.data * x[self.cols]).sum(axis=1)

    def tree_flatten(self):
        return (self.data, self.cols), self.shape

    @classmethod
    def tree_unflatten(cls, shape, children):
        return cls(children[0], children[1], shape)


def _to_ell(M_sp, dtype, max_fill=3.0):
    """``M_sp`` (scipy sparse) as an :class:`ELLMatrix`, or ``None`` when padding
    every row to the longest would store more than ``max_fill`` times its entries."""
    M = M_sp.tocsr()
    M.sum_duplicates()
    n, nnz = M.shape[0], M.nnz
    lens = onp.diff(M.indptr)
    w = int(lens.max()) if n else 0
    if w == 0 or n * w > max_fill * max(nnz, 1):
        return None
    slot = M.indptr[:-1, None] + onp.arange(w)[None]
    ok = onp.arange(w)[None] < lens[:, None]
    slot = onp.where(ok, slot, 0)
    data = onp.where(ok, M.data[slot], 0.0)
    cols = onp.where(ok, M.indices[slot], 0)
    return ELLMatrix(jnp.asarray(data, dtype=dtype), jnp.asarray(cols, dtype=jnp.int32), M.shape)


def rigid_body_modes(problem, bc=None):
    """Rigid-body near-null-space modes from mesh node coordinates.

    Returns an ``(n_dof, k)`` array (k=6 in 3D: 3 translations + 3 rotations;
    k=3 in 2D: 2 translations + 1 rotation) for a single vector field with
    ``vec == dim`` (node-major DOF layout ``dof = node*vec + component``). Returns
    ``None`` when the problem is not a single ``vec == dim`` field (e.g. scalar
    Poisson, or a multi-field mixed problem), in which case AMG falls back to the
    default constant near-null-space.

    Dirichlet DOFs (``bc.bc_rows``) are zeroed: constrained DOFs are not part of
    the reduced operator's near-null-space.
    """
    vec = problem.vec
    if not (isinstance(vec, (list, tuple)) and len(vec) == 1):
        return None
    nv = int(vec[0])
    dim = int(problem.dim)
    if nv != dim:
        return None

    pts = onp.asarray(problem.mesh[0].points)          # (n_nodes, dim)
    n_nodes = pts.shape[0]
    ndof = n_nodes * nv
    coords = pts - pts.mean(axis=0)                     # center for well-scaled rotations

    if dim == 3:
        x, y, z = coords[:, 0], coords[:, 1], coords[:, 2]
        B = onp.zeros((ndof, 6))
        B[0::3, 0] = 1.0; B[1::3, 1] = 1.0; B[2::3, 2] = 1.0    # translations
        B[1::3, 3] = -z;  B[2::3, 3] = y                        # rot about x
        B[0::3, 4] = z;   B[2::3, 4] = -x                       # rot about y
        B[0::3, 5] = -y;  B[1::3, 5] = x                        # rot about z
    elif dim == 2:
        x, y = coords[:, 0], coords[:, 1]
        B = onp.zeros((ndof, 3))
        B[0::2, 0] = 1.0; B[1::2, 1] = 1.0                      # translations
        B[0::2, 2] = -y;  B[1::2, 2] = x                        # rotation
    else:
        return None

    if bc is not None and getattr(bc, "bc_rows", None) is not None:
        B[onp.asarray(bc.bc_rows), :] = 0.0
    return B


def _to_scipy_csr(A):
    """Convert a feax CSRMatrix (or its transpose) to a host scipy CSR matrix."""
    import scipy.sparse as sp
    from ..csr import CSRTranspose
    if isinstance(A, CSRTranspose):
        return _to_scipy_csr(A.parent).T.tocsr()
    if isinstance(A, CSRMatrix):
        return sp.csr_matrix(
            (onp.asarray(A.data), onp.asarray(A.indices), onp.asarray(A.indptr)),
            shape=A.shape,
        )
    raise TypeError(
        f"AMG preconditioner needs a feax CSRMatrix sample, got {type(A).__name__}."
    )


def _default_num_candidates(problem):
    """Rigid-body mode count for a single ``vec == dim`` field, else 1."""
    vec = problem.vec
    if isinstance(vec, (list, tuple)) and len(vec) == 1 and int(vec[0]) == int(problem.dim):
        d = int(problem.dim)
        return d * (d + 1) // 2          # 6 in 3D, 3 in 2D
    return 1


def _block_size(problem, A_sp, block_size):
    """Nodal block size for the aggregation: ``block_size`` when given, else the
    number of components of a single vector field whose unknowns the matrix holds
    in full (a reduced or nodal-block operator falls back to 1)."""
    n = A_sp.shape[0]
    if block_size is not None:
        bs = int(block_size)
        if bs < 1 or n % bs:
            raise ValueError(f"block_size={block_size} does not divide the operator size {n}.")
        return bs
    vec = problem.vec
    if not (isinstance(vec, (list, tuple)) and len(vec) == 1):
        return 1
    nv = int(vec[0])
    if nv > 1 and n == int(problem.num_total_dofs_all_vars):
        return nv
    return 1


def _resolve_near_nullspace(near_nullspace, problem, bc):
    """Resolve the polymorphic ``near_nullspace`` input.

    Returns ``(B, use_adaptive)`` where ``B`` is an ``(n_dof, k)`` array or
    ``None`` (constant), and ``use_adaptive`` requests PyAMG's numerical
    near-null-space search.
    """
    ns = near_nullspace
    if ns is None:
        # Smart default: rigid body modes for vector elasticity, else constant.
        return rigid_body_modes(problem, bc), False
    if isinstance(ns, str):
        key = ns.lower()
        if key == "rigid_body":
            B = rigid_body_modes(problem, bc)
            if B is None:
                raise ValueError(
                    f"near_nullspace={ns!r} needs a single vec==dim field "
                    f"(got vec={problem.vec}, dim={problem.dim}). Pass an explicit "
                    "(n_dof, k) array, or use 'adaptive_sa' / 'constant'."
                )
            return B, False
        if key == "constant":
            return None, False
        if key == "adaptive_sa":
            return None, True
        raise ValueError(f"Unknown near_nullspace preset: {ns!r}.")
    # array-like, user-defined
    return onp.asarray(ns), False


def build_amg_hierarchy(problem, bc, sample_csr, options):
    """Build the AMG hierarchy (an ``amjax.MultilevelSolver`` pytree).

    The near-null-space ``B`` is resolved from ``options.near_nullspace`` and may
    be (a) a user-defined array, (b) a known-physics preset (rigid body modes for
    elasticity / constant for scalar), or (c) ``"auto"`` — estimated numerically
    by adaptive smoothed aggregation (relaxing ``A x = 0`` from random starts).

    Parameters
    ----------
    problem, bc :
        Provide the mesh coordinates / DOF layout for the rigid-body presets.
    sample_csr : feax.csr.CSRMatrix
        A representative assembled (BC-applied) Jacobian; the SA-AMG hierarchy is
        built from its values + pattern on the host.
    options : AMGOptions
        Hierarchy / smoother / near-null-space configuration.

    Returns
    -------
    amjax.MultilevelSolver
        The hierarchy, registered as a pytree; ``.aspreconditioner(cycle)`` gives
        ``M(b) -> x`` applying one multigrid cycle (an approximate inverse).
    """
    try:
        import pyamg
        from amjax import MultilevelSolver
    except ImportError as e:  # pragma: no cover - optional dependency
        raise ImportError(
            "AMGSolverOptions requires the optional 'feax[amg]' extra "
            "(amjax + pyamg). Install with:  pip install 'feax[amg]'"
        ) from e

    A_sp = _to_scipy_csr(sample_csr)

    B, use_adaptive = _resolve_near_nullspace(options.near_nullspace, problem, bc)
    if B is not None:
        B = onp.asarray(B)

    # Nodal blocks: with one vector field in the node-major layout, aggregate
    # nodes (vec x vec blocks) and not single unknowns, so a strength threshold
    # judges a node-to-node coupling as a whole.
    bs = _block_size(problem, A_sp, getattr(options, "block_size", None))
    if bs > 1:
        A_sp = A_sp.tobsr(blocksize=(bs, bs))

    sa_kwargs = {}
    if options.strength is not None:
        sa_kwargs["strength"] = ("symmetric", {"theta": options.strength})
    if getattr(options, "prolongation", "jacobi") == "energy":
        sa_kwargs["smooth"] = ("energy", {"krylov": "cg", "maxiter": 4})

    if use_adaptive:
        # Numerically estimate the near-null-space (relax A x = 0 from random
        # starts) and build the hierarchy from the discovered candidates.
        k = options.num_nullspace or _default_num_candidates(problem)
        result = pyamg.aggregation.adaptive_sa_solver(
            A_sp, num_candidates=int(k), **sa_kwargs)
        ml = result[0] if isinstance(result, (tuple, list)) else result
    else:
        ml = pyamg.smoothed_aggregation_solver(A_sp, B=B, **sa_kwargs)

    if bs > 1:
        for lvl_sp in ml.levels:                         # AMJax reads CSR levels
            lvl_sp.A = lvl_sp.A.tocsr()
            for name in ("P", "R"):
                if hasattr(lvl_sp, name):
                    setattr(lvl_sp, name, getattr(lvl_sp, name).tocsr())

    withrho = bool(getattr(options, "smoother_withrho", False))
    # With withrho the damping of each level is omega / rho(D⁻¹A). AMJax can do
    # that itself, but it stores the resulting factor in the hierarchy's static
    # pytree metadata: every rebuild then has a new jit cache key, and a solve
    # that takes the hierarchy as an argument recompiles (and keeps another
    # executable) on each rebuild. Fold the factor into each level's D⁻¹, an
    # array leaf, instead, and keep the static smoother spec at omega = 1.
    smoother = ("jacobi", {"iterations": int(options.smoother_sweeps),
                           "omega": 1.0 if withrho else float(options.smoother_omega)})
    hierarchy = MultilevelSolver.from_pyamg(
        ml,
        presmoother=smoother,
        postsmoother=smoother,
        coarse_solver=options.coarse_solver,
        dtype=jnp.float64,
    )
    if withrho:
        from amjax.relaxation import smoothing
        from pyamg.util.linalg import approximate_spectral_radius
        for lvl, lvl_sp in zip(hierarchy.levels[:-1], ml.levels[:-1]):
            A_l = lvl_sp.A.tocsr()
            d = A_l.diagonal()
            dinv = onp.where(d != 0.0, 1.0 / onp.where(d != 0.0, d, 1.0), 0.0)
            rho = approximate_spectral_radius(A_l.multiply(dinv[:, None]).tocsr())
            lvl.Dinv = lvl.Dinv * (float(options.smoother_omega) / float(rho))
            smoothing.rebuild_smoother(lvl)              # the smoother reads the new D⁻¹

    # The cycle only multiplies with the level matrices: store them as ELL where
    # the rows are even enough (AMJax keeps BCOO, a scatter-add product).
    for lvl, lvl_sp in zip(hierarchy.levels, ml.levels):
        for name in ("A", "P", "R"):
            M_sp = getattr(lvl_sp, name, None)
            if M_sp is None and name == "R" and hasattr(lvl_sp, "P"):
                M_sp = lvl_sp.P.T.conj()
            if M_sp is None or getattr(lvl, name, None) is None:
                continue
            ell = _to_ell(M_sp, jnp.float64)
            if ell is not None:
                setattr(lvl, name, ell)
    return hierarchy
