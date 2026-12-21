"""A reduced operator split into its nodal block and a few global unknowns.

A prolongation with global columns (the macroscopic strains of
:func:`feax.flat.pbc.prolongation_matrix_from_node_pairs`) couples each such
unknown to every node: ``PᵀJP`` gets a handful of dense rows and columns. An
AMG hierarchy built on that operator aggregates through them and coarsens
badly (on a 123k-unknown periodic fibre cell: operator complexity 4.2 and 260
GMRES iterations, against 1.6 and 60 for the nodal block alone).

:class:`BlockSplit` orders the unknowns as nodal ``p`` and global ``g`` and
solves ``K x = r`` by block elimination,

    Kpp Z = Kpg,   S = Kgg - Kgp Z,
    Kpp y = r_p,   x_g = S⁻¹ (r_g - Kgp y),   x_p = y - Z x_g,

so the AMG hierarchy (and the Krylov iterations it preconditions) only ever
sees the sparse nodal block. ``Z`` costs one solve per global unknown and is
shared by every right-hand side of the same operator.
"""
import jax
import jax.numpy as np
import numpy as onp

from ..csr import CSRMatrix

#: A column of the prolongation with more entries than this is a global unknown.
#: A nodal column carries one entry per periodic image of its node: at most 8
#: (a corner of a cell periodic in x, y and z). A macroscopic strain column has
#: one entry per slave node.
GLOBAL_COLUMN_MIN_NNZ = 8


def pattern_key(indptr, indices):
    """A fingerprint of a CSR pattern (shape, nnz and a hash of both index
    arrays), to tell the patterns of different matrices apart on the host."""
    import hashlib
    indptr = onp.ascontiguousarray(onp.asarray(indptr), dtype=onp.int64)
    nnz = int(indptr[-1])
    indices = onp.ascontiguousarray(onp.asarray(indices)[:nnz], dtype=onp.int64)
    h = hashlib.blake2b(indptr.tobytes(), digest_size=16)
    h.update(indices.tobytes())
    return (len(indptr) - 1, nnz, h.hexdigest())


def global_columns(P, min_nnz: int = GLOBAL_COLUMN_MIN_NNZ):
    """Indices of the columns of the BCOO prolongation ``P`` that are global
    unknowns (more than ``min_nnz`` entries), as a sorted numpy array."""
    n = int(P.shape[1])
    cols = onp.asarray(P.indices)[:, 1]
    cols = cols[(cols >= 0) & (cols < n)]                 # BCOO padding
    return onp.flatnonzero(onp.bincount(cols, minlength=n) > min_nnz)


_SPLIT_ARRAYS = ("p", "g", "pp_entries", "pp_indptr", "pp_indices", "pg", "gp", "gg")


@jax.tree_util.register_pytree_node_class
class BlockSplit:
    """Static index maps splitting a CSR pattern into the ``p``/``g`` blocks.

    Built on the host from the pattern of the reduced operator; :meth:`split`
    gathers the blocks from the values and is traceable. A pytree whose leaves
    are the (device) index maps, so a jitted function that receives it — or an
    :class:`~feax.solvers.preconditioners.AMGPreconditioner` carrying it — as an
    argument does not compile the nnz-sized maps in as constants.
    """

    def __init__(self, n, g, indptr, indices):
        n = int(n)
        g = onp.asarray(g, dtype=onp.int64)
        is_g = onp.zeros(n, bool)
        is_g[g] = True
        p = onp.flatnonzero(~is_g)
        self.n, self.p, self.g = n, p, g
        self.n_p, self.n_g = len(p), len(g)
        local = onp.full(n, -1)
        local[p] = onp.arange(self.n_p)
        local[g] = onp.arange(self.n_g)

        indptr = onp.asarray(indptr)
        nnz = int(indptr[-1])
        self.pattern_key = pattern_key(indptr, indices)
        cols = onp.asarray(indices)[:nnz]
        rows = onp.repeat(onp.arange(n), onp.diff(indptr))
        rg, cg = is_g[rows], is_g[cols]

        e = onp.flatnonzero(~rg & ~cg)                   # row-major order is kept
        r_pp = local[rows[e]]
        self.pp_entries = e
        self.pp_indptr = onp.concatenate(
            [[0], onp.cumsum(onp.bincount(r_pp, minlength=self.n_p))]).astype(onp.int32)
        self.pp_indices = local[cols[e]].astype(onp.int32)

        def block(mask):
            e = onp.flatnonzero(mask)
            return e, local[rows[e]], local[cols[e]]

        self.pg = block(~rg & cg)
        self.gp = block(rg & ~cg)
        self.gg = block(rg & cg)
        for name in _SPLIT_ARRAYS:                       # on the device, once
            setattr(self, name, jax.tree_util.tree_map(np.asarray, getattr(self, name)))

    def tree_flatten(self):
        return (tuple(getattr(self, k) for k in _SPLIT_ARRAYS),
                (self.n, self.n_p, self.n_g, self.pattern_key))

    @classmethod
    def tree_unflatten(cls, aux, children):
        obj = object.__new__(cls)
        obj.n, obj.n_p, obj.n_g, obj.pattern_key = aux
        for k, v in zip(_SPLIT_ARRAYS, children):
            setattr(obj, k, v)
        return obj

    @classmethod
    def from_operator(cls, K, g):
        return cls(K.shape[0], g, K.indptr, K.indices)

    def _dense(self, data, blk, shape):
        e, r, c = blk
        return np.zeros(shape, data.dtype).at[r, c].add(data[e])

    def split(self, K):
        """``(Kpp, Kpg, Kgp, Kgg)``: ``Kpp`` a CSRMatrix, the others dense."""
        d = K.data
        Kpp = CSRMatrix(d[self.pp_entries], self.pp_indptr, self.pp_indices,
                        (self.n_p, self.n_p))
        return (Kpp,
                self._dense(d, self.pg, (self.n_p, self.n_g)),
                self._dense(d, self.gp, (self.n_g, self.n_p)),
                self._dense(d, self.gg, (self.n_g, self.n_g)))

    def nodal(self, K):
        """The nodal block ``Kpp`` alone."""
        return self.split(K)[0]

    def restrict_rows(self, B):
        """Rows of a near-null-space (or any ``(n, k)`` array) on the nodal unknowns."""
        return onp.asarray(B)[onp.asarray(self.p)]

    def factor(self, K, solve_pp):
        """Block elimination of ``K`` with ``solve_pp(rhs) ≈ Kpp⁻¹ rhs``.

        Returns ``(Z, S_inv, Kgp)``, the state :meth:`solve` needs; computing
        it costs ``n_g`` nodal solves. Traceable.
        """
        _, Kpg, Kgp, Kgg = self.split(K)
        Z = jax.vmap(solve_pp, in_axes=1, out_axes=1)(Kpg)
        S = Kgg - Kgp @ Z
        return Z, np.linalg.inv(S), Kgp

    def solve(self, state, solve_pp, r):
        """``K⁻¹ r`` from the :meth:`factor` state: one nodal solve. Traceable."""
        Z, S_inv, Kgp = state
        y = solve_pp(r[self.p])
        x_g = S_inv @ (r[self.g] - Kgp @ y)
        return np.zeros_like(r).at[self.p].set(y - Z @ x_g).at[self.g].set(x_g)

    def __repr__(self):
        return f"BlockSplit(n={self.n}, nodal={self.n_p}, global={self.n_g})"


def amg_schur_solver(krylov, krylov_kwargs):
    """Compiled ``(factor, solve)`` for a reduced operator whose AMG
    preconditioner carries a :class:`BlockSplit`.

    ``state = factor(K, pre)`` runs the ``n_g`` nodal solves of the
    elimination; ``solve(K, pre, state, rhs)`` is then one nodal solve per
    right-hand side. The nodal solves are ``krylov`` (a
    ``jax.scipy.sparse.linalg`` solver) on ``Kpp`` preconditioned by one cycle
    of ``pre``. ``pre`` is an argument: a rebuilt hierarchy with the same level
    sizes reuses the compiled functions.
    """
    def nodal_solve(Kpp, pre):
        M = pre.nodal()
        return lambda b: krylov(lambda v: Kpp @ v, b, x0=np.zeros_like(b), M=M,
                                **krylov_kwargs)[0]

    @jax.jit
    def factor(K, pre):
        return pre.split.factor(K, nodal_solve(pre.split.nodal(K), pre))

    @jax.jit
    def solve(K, pre, state, rhs):
        return pre.split.solve(state, nodal_solve(pre.split.nodal(K), pre), rhs)

    return factor, solve
