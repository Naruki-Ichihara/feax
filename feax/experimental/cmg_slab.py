"""Slab-decomposed cmg: the narrow-band MGPCG split over several devices — experimental.

:class:`SlabCMG` runs the matrix-free geometric-multigrid PCG of
:class:`feax.experimental.NarrowBandCMG` with the band cut into ``n_slabs``
slabs along x, one slab per device, inside one process (``jax.shard_map``).
Memory per device is O(band / n_slabs); the devices exchange only the nodes on
the cut planes.

How it is cut
-------------
* The cuts are cell-index planes ``x = c_s`` chosen so that every slab holds
  about the same number of band cells, and every ``c_s`` is a multiple of
  ``2**(L-1)`` (``L`` = multigrid levels). A fine cell and its coarse parent
  are then always in the same slab, on every level, so material coarsening and
  prolongation need no communication.
* A node on a cut plane that both neighbouring slabs touch is held by both.
  Vectors are kept *consistent*: both copies hold the full value. A slab
  assembles the partial sum over its own cells, and one neighbour exchange
  (``ppermute``) adds the other slab's part. Inner products count a shared
  node once (it is owned by the lower slab).
* The 8-colour block Gauss-Seidel smoother does that exchange once per colour,
  restriction once per level; the iteration is the single-device one up to the
  order of floating-point sums.
* The coarsest level is solved by a block-Jacobi PCG that is itself
  distributed (no gather, no cuDSS): the counterpart of the single-device
  ``KrylovSolverOptions`` coarse solve.

Scope of this first version: forward solve plus the self-adjoint compliance
and its design sensitivity, float64 throughout (``precision="mixed"`` of the
wrapped solver is ignored), any :class:`Material`. Not yet: the implicit-diff
vjp wrapper for other objectives. A moving band reuses the compiled solve
while its padded per-slab sizes stay in the same ``bucket``.

Usage::

    cmg  = NarrowBandCMG(grid, fixed_pred)
    slab = SlabCMG(cmg, n_slabs=8)                 # devices: jax.devices()[:8]
    part = slab.build(active_cells)
    b    = cmg.load_vector(part["levels"], node_ids)
    solve = slab.create_solver(part)
    out = solve(slab.split_cells(part, rho_band), slab.split_nodes(part, b))
    u  = slab.merge_nodes(part, out["u"])          # band DOF layout of NarrowBandCMG
    dc = slab.merge_cells(part, out["dc"])         # d(compliance)/d(design), band cells
    out["c"], out["iterations"], out["residual"]

    c = slab.compliance(part, b)                   # rho_band -> compliance, a JAX function
    jax.grad(c)(rho_band)                          # the adjoint sensitivity, through jax.grad

On one machine without several GPUs, emulate the devices on the CPU::

    JAX_PLATFORMS=cpu XLA_FLAGS=--xla_force_host_platform_device_count=8 python ...
"""

import numpy as onp
import jax
import jax.numpy as jnp
from jax.sharding import Mesh, PartitionSpec

from .cmg import NarrowBandCMG, _cap, _as_tuple, _compact, _cheb_lmax, _color_plan, _smooth_cheb, _smooth_colors

_AXIS = "slab"


def slab_cuts(cells_x, nx, n_slabs, align, weights=None):
    """Cut planes ``c_0 = 0 < c_1 < ... < c_P = nx`` (cell indices along x).

    The interior cuts are multiples of ``align`` and split the band cells
    (``cells_x``: the x index of every band cell) as evenly as that allows --
    or in the proportions ``weights`` (one per slab), e.g. a smaller share for
    a device that also holds other data; every slab is at least ``align``
    cells thick."""
    w = onp.ones(n_slabs) if weights is None else onp.asarray(weights, float)
    if w.shape != (n_slabs,) or onp.any(w <= 0):
        raise ValueError(f"weights must be {n_slabs} positive numbers, got {weights}")
    share = onp.cumsum(w) / w.sum()
    nblk = -(-nx // align)
    if nblk < n_slabs:
        raise ValueError(f"cannot cut nx={nx} into {n_slabs} slabs aligned to {align} cells "
                         f"(only {nblk} aligned layers); use fewer slabs or fewer MG levels")
    per_blk = onp.bincount(onp.asarray(cells_x) // align, minlength=nblk)
    cum = onp.concatenate([[0], onp.cumsum(per_blk)])            # cells below block boundary i
    total = cum[-1]
    cuts = [0]
    for s in range(1, n_slabs):
        k = int(onp.argmin(onp.abs(cum - share[s - 1] * total)))
        k = max(k, cuts[-1] + 1)                                 # at least one layer per slab
        k = min(k, nblk - (n_slabs - s))                         # ... and room for the rest
        cuts.append(k)
    return onp.array([c * align for c in cuts] + [nx], onp.int64)



def _host(a):
    """A device array as it is, anything else as a host (numpy) array. ``device_put`` of a
    host array onto a sharding copies each shard to its own device; ``jnp.asarray`` first
    would put the whole array on the default device, which for the slab structure of a
    large band is most of that device's memory, and then reshard it."""
    return a if isinstance(a, jax.Array) else onp.asarray(a)

class SlabCMG:
    """``NarrowBandCMG`` over ``n_slabs`` devices (see the module docstring).

    ``cmg``     : the single-device solver; its material, Dirichlet predicate,
                  level count, smoothing sweeps and CG tolerance are reused.
    ``n_slabs`` : number of slabs = number of devices used.
    ``devices`` : the devices (default: the first ``n_slabs`` of
                  ``jax.devices()``).
    ``coarse_tol``, ``coarse_maxit`` : the distributed coarsest-level PCG.
    """

    def __init__(self, cmg: NarrowBandCMG, n_slabs, devices=None, *,
                 coarse_tol=1e-10, coarse_maxit=2000, weights=None):
        self.cmg = cmg
        self.weights = weights                # share of the band cells per slab (default: even)
        self.P = int(n_slabs)
        devices = list(devices) if devices is not None else jax.devices()[:self.P]
        if len(devices) != self.P:
            raise ValueError(f"{self.P} slabs need {self.P} devices, got {len(devices)} "
                             f"(on CPU: XLA_FLAGS=--xla_force_host_platform_device_count={self.P})")
        self.devices = devices
        self.mesh = Mesh(onp.array(devices), (_AXIS,))
        self.coarse_tol, self.coarse_maxit = float(coarse_tol), int(coarse_maxit)
        self._jit = None

    # --- partition (host) ----------------------------------------------------
    def build(self, active_cells, cuts=None):
        """Partition the band of ``active_cells`` into slabs.

        Returns ``part``: ``levels`` (the single-device band structure, for
        loads and for comparing), ``cuts``, the per-slab arrays ``S`` (one dict
        per level, every array stacked over the slabs and padded to a common
        capacity) and the slab <-> band index maps."""
        cmg, P, v, L = self.cmg, self.P, self.cmg.vec, self.cmg.L
        levels = cmg.build(active_cells)
        l0 = levels[0]
        ex0 = l0["cells"] // (l0["ny"] * l0["nz"])
        if cuts is None:
            cuts = slab_cuts(ex0, l0["nx"], P, 2 ** (L - 1), self.weights)
        cuts = onp.asarray(cuts, onp.int64)

        cell_sel, node_sel = [], []          # [level][slab] -> band-compact indices
        for l, lev in enumerate(levels):
            ex = lev["cells"] // (lev["ny"] * lev["nz"])
            c = cuts // 2 ** l
            c[-1] = lev["nx"]                                    # ceil-halved top
            cs = [onp.nonzero((ex >= c[s]) & (ex < c[s + 1]))[0] for s in range(P)]
            cell_sel.append(cs)
            node_sel.append([_compact(lev["ncid"][i], lev["nnode"])[0] for i in cs])

        bucket = cmg.bucket
        S = []
        for l, lev in enumerate(levels):
            cs, ns = cell_sel[l], node_sel[l]
            CE = _cap(max(i.size for i in cs), bucket)
            CN = _cap(max(n.size for n in ns), bucket)
            shared = [onp.intersect1d(ns[s], ns[s + 1], assume_unique=True) for s in range(P - 1)]
            CI = _cap(max([x.size for x in shared] + [1]), 64)
            d = dict(edof=onp.zeros((P, CE, 8 * v), onp.int32),
                     cmask=onp.zeros((P, CE)),
                     free=onp.zeros((P, CN * v)),
                     color=onp.zeros((P, CN), onp.int32),
                     own=onp.zeros((P, CN)),
                     Lidx=onp.zeros((P, CI), onp.int32), Lmsk=onp.zeros((P, CI)),
                     Ridx=onp.zeros((P, CI), onp.int32), Rmsk=onp.zeros((P, CI)))
            free_g = lev["free"].reshape(lev["nnode"], v)
            for s in range(P):
                na, nn = cs[s].size, ns[s].size
                rank = onp.empty(lev["nnode"], onp.int32)
                rank[ns[s]] = onp.arange(nn, dtype=onp.int32)
                loc = rank[lev["ncid"][cs[s]]]                             # (na, 8) local nodes
                d["edof"][s, :na] = (v * loc[:, :, None] + onp.arange(v, dtype=onp.int32)).reshape(na, 8 * v)
                d["cmask"][s, :na] = 1.0
                d["free"][s, :nn * v] = free_g[ns[s]].reshape(-1)
                d["color"][s, :nn] = lev["color"][ns[s]]
                own = onp.ones(nn)
                if s > 0:                                        # the lower slab owns a shared node
                    own[onp.searchsorted(ns[s], shared[s - 1])] = 0.0
                    k = shared[s - 1].size
                    d["Lidx"][s, :k] = onp.searchsorted(ns[s], shared[s - 1]); d["Lmsk"][s, :k] = 1.0
                d["own"][s, :nn] = own
                if s < P - 1:
                    k = shared[s].size
                    d["Ridx"][s, :k] = onp.searchsorted(ns[s], shared[s]); d["Rmsk"][s, :k] = 1.0
            S.append(d)

        for l in range(L - 1):               # transfers and material coarsening, slab-local
            fine, coarse = levels[l], levels[l + 1]
            CN = S[l]["color"].shape[1]; CEf = S[l]["cmask"].shape[1]; CEc = S[l + 1]["cmask"].shape[1]
            Pidx = onp.zeros((P, CN, 8), onp.int32); Pw = onp.zeros((P, CN, 8))
            pos = onp.zeros((P, CEf), onp.int32); invcnt = onp.zeros((P, CEc))
            fnyz = fine["ny"] * fine["nz"]
            fex = fine["cells"] // fnyz; frem = fine["cells"] % fnyz
            parent = ((fex // 2) * (coarse["ny"] * coarse["nz"])
                      + (frem // fine["nz"] // 2) * coarse["nz"] + (frem % fine["nz"]) // 2)
            parent_c = onp.searchsorted(coarse["cells"], parent)           # band-compact coarse cell
            for s in range(P):
                nf, ncs = node_sel[l][s], node_sel[l + 1][s]
                w = fine["P_w"][nf]; gi = fine["P_idx"][nf]
                li = onp.clip(onp.searchsorted(ncs, gi), 0, max(ncs.size - 1, 0))
                ok = (w > 0)
                if ncs.size:
                    if not onp.all(ncs[li][ok] == gi[ok]):
                        raise AssertionError("a coarse parent node left its slab: cuts are not aligned")
                Pidx[s, :nf.size] = onp.where(ok, li, 0); Pw[s, :nf.size] = w
                cf, cc = cell_sel[l][s], cell_sel[l + 1][s]
                lp = onp.searchsorted(cc, parent_c[cf])
                if cf.size and not onp.all(cc[lp] == parent_c[cf]):
                    raise AssertionError("a coarse parent cell left its slab: cuts are not aligned")
                pos[s, :cf.size] = lp
                cnt = onp.bincount(lp, minlength=CEc).astype(float)
                invcnt[s] = onp.where(cnt > 0, 1.0 / onp.maximum(cnt, 1.0), 0.0)
            S[l].update(Pidx=Pidx, Pw=Pw, pos=pos, invcnt=invcnt)

        # device-side layout maps: slab slot -> band cell (sink = na) and back
        na0, CE0 = l0["cells"].size, S[0]["cmask"].shape[1]
        gather = onp.full((P, CE0), na0, onp.int64)
        scatter = onp.zeros(na0, onp.int64)
        for s, i in enumerate(cell_sel[0]):
            gather[s, :i.size] = i
            scatter[i] = s * CE0 + onp.arange(i.size)
        return dict(levels=levels, cuts=cuts, S=S, cells=cell_sel[0], nodes=node_sel[0],
                    sizes=[(len(c), len(n)) for c, n in zip(cell_sel[0], node_sel[0])],
                    gather=jnp.asarray(gather), scatter=jnp.asarray(scatter))

    # --- slab <-> band layout (host) -----------------------------------------
    def split_cells(self, part, x):
        """Band cell array ``(na, ...)`` -> ``(P, CE, ...)`` (zero-padded)."""
        x = onp.asarray(x)
        CE = part["S"][0]["cmask"].shape[1]
        out = onp.zeros((self.P, CE) + x.shape[1:], x.dtype)
        for s, i in enumerate(part["cells"]):
            out[s, :i.size] = x[i]
        return out

    def merge_cells(self, part, xs):
        xs = onp.asarray(xs)
        out = onp.zeros((part["levels"][0]["cells"].size,) + xs.shape[2:], xs.dtype)
        for s, i in enumerate(part["cells"]):
            out[i] = xs[s, :i.size]
        return out

    def put(self, x):
        """Place a ``(P, ...)`` array on the devices, one row each (a no-op for an
        array that is already there). A host array goes row by row straight to its
        device, never whole through the first one."""
        return jax.device_put(_host(x), jax.sharding.NamedSharding(self.mesh, PartitionSpec(_AXIS)))

    def split_cells_dev(self, part, x):
        """``split_cells`` for a device array (band ``(na,)`` -> ``(P, CE)``), without
        a round trip through the host."""
        x = jnp.asarray(x)
        return jnp.concatenate([x, jnp.zeros((1,), x.dtype)])[part["gather"]]

    def merge_cells_dev(self, part, xs):
        """``merge_cells`` on the device: ``(P, CE)`` (one row per device) -> band
        ``(na,)`` on the first device."""
        xs = jax.device_put(xs, self.devices[0])
        return xs.reshape(-1)[part["scatter"]]

    def split_nodes(self, part, b):
        """Band DOF vector ``(nnode*vec,)`` -> ``(P, CN*vec)``, consistent
        (a shared node carries its full value in both slabs)."""
        v = self.cmg.vec
        b = onp.asarray(b).reshape(-1, v)
        CN = part["S"][0]["color"].shape[1]
        out = onp.zeros((self.P, CN, v), b.dtype)
        for s, n in enumerate(part["nodes"]):
            out[s, :n.size] = b[n]
        return out.reshape(self.P, CN * v)

    def merge_nodes(self, part, us):
        v = self.cmg.vec
        us = onp.asarray(us).reshape(self.P, -1, v)
        out = onp.zeros((part["levels"][0]["nnode"], v), us.dtype)
        for s, n in enumerate(part["nodes"]):
            out[n] = us[s, :n.size]
        return out.reshape(-1)

    # --- the per-slab program (runs inside shard_map) ------------------------
    def _exchange(self, x, lev):
        """Add the neighbours' part on the shared nodes. ``x``: ``(CN, ...)``."""
        P = self.P
        shp = (-1,) + (1,) * (x.ndim - 1)
        to_right = x[lev["Ridx"]] * lev["Rmsk"].reshape(shp)
        to_left = x[lev["Lidx"]] * lev["Lmsk"].reshape(shp)
        from_left = jax.lax.ppermute(to_right, _AXIS, [(i, i + 1) for i in range(P - 1)])
        from_right = jax.lax.ppermute(to_left, _AXIS, [(i + 1, i) for i in range(P - 1)])
        x = x.at[lev["Lidx"]].add(from_left * lev["Lmsk"].reshape(shp))
        return x.at[lev["Ridx"]].add(from_right * lev["Rmsk"].reshape(shp))

    def _dot(self, a, b, lev):
        v = self.cmg.vec
        w = jnp.repeat(lev["own"], v)
        return jax.lax.psum(jnp.sum(w * a * b), _AXIS)

    def _mv(self, u, lev):
        v = self.cmg.vec
        ue = u[lev["edof"]]
        ye = self.cmg.material.matvec(lev["state"], ue)
        y = jnp.zeros(u.shape[0], u.dtype).at[lev["edof"].reshape(-1)].add(ye.reshape(-1))
        return self._exchange(y.reshape(-1, v), lev).reshape(-1) * lev["free"]

    def _dinv(self, lev):
        v = self.cmg.vec
        CN = lev["color"].shape[0]
        nc = lev["edof"][:, 0::v] // v
        nb = self.cmg.material.node_blocks(lev["state"])
        blk = self._exchange(jnp.zeros((CN, v, v), nb.dtype).at[nc].add(nb), lev)
        F = lev["free"].reshape(CN, v)
        blk = blk * F[:, :, None] * F[:, None, :] + jnp.eye(v, dtype=nb.dtype)[None] * (1.0 - F)[:, :, None]
        return jnp.linalg.inv(blk)

    def _smooth(self, u, b, lev, Dinv, sweeps, zero_init=False):
        if self.cmg.smoother == "chebyshev":
            return _smooth_cheb(self.cmg.vec, u, b, lev, Dinv, sweeps, self.cmg.cheb_ratio,
                                lambda x: self._mv(x, lev), zero_init)
        return _smooth_colors(self.cmg.material, self.cmg.vec, u, b, lev, Dinv, sweeps,
                              exchange=lambda y: self._exchange(y, lev))

    def _coarse_solve(self, b, lev, Dinv):
        """Block-Jacobi PCG of the coarsest level, distributed like the rest."""
        v = self.cmg.vec
        fc = lev["free"]; CN = lev["color"].shape[0]
        A = lambda x: self._mv(x, lev) + (1.0 - fc) * x
        M = lambda r: jnp.einsum("nab,nb->na", Dinv, r.reshape(CN, v)).reshape(-1)
        b = b * fc
        tol2 = self.coarse_tol ** 2 * self._dot(b, b, lev)
        z = M(b); rz = self._dot(b, z, lev)

        def cond(st):
            x, r, p, rz, rr, k = st
            return (rr > tol2) & (k < self.coarse_maxit)

        def body(st):
            x, r, p, rz, rr, k = st
            Ap = A(p); alpha = rz / (self._dot(p, Ap, lev) + 1e-300)
            x = x + alpha * p; r = r - alpha * Ap
            z = M(r); rz_new = self._dot(r, z, lev)
            p = z + (rz_new / (rz + 1e-300)) * p
            return (x, r, p, rz_new, self._dot(r, r, lev), k + 1)

        st = (jnp.zeros_like(b), b, z, rz, self._dot(b, b, lev), 0)
        return jax.lax.while_loop(cond, body, st)[0] * fc

    def _vcycle(self, b, S, Dinvs, l):
        v = self.cmg.vec
        lev = S[l]
        if l == self.cmg.L - 1:
            return self._coarse_solve(b, lev, Dinvs[l])
        u = self._smooth(jnp.zeros_like(b), b, lev, Dinvs[l], self.cmg.pre, zero_init=True)
        r = (b - self._mv(u, lev)) * lev["free"]
        clev = S[l + 1]; CNc = clev["color"].shape[0]
        # restriction = transpose of the (slab-local) prolongation: every fine
        # node contributes once (owner), then the coarse shared nodes are summed
        rn = r.reshape(-1, v) * lev["own"][:, None]
        rc = jnp.zeros((CNc, v), b.dtype).at[lev["Pidx"]].add(lev["Pw"][:, :, None] * rn[:, None, :])
        rc = self._exchange(rc, clev).reshape(-1) * clev["free"]
        ec = self._vcycle(rc, S, Dinvs, l + 1).reshape(CNc, v)
        uf = (lev["Pw"][:, :, None] * ec[lev["Pidx"]]).sum(axis=1)
        u = u + uf.reshape(-1) * lev["free"]
        return self._smooth(u, b, lev, Dinvs[l], self.cmg.post)

    def _states(self, S, params):
        """Per-level material state from the slab's design cells."""
        mat = self.cmg.material

        def masked(state, m):
            return state * m.reshape((-1,) + (1,) * (state.ndim - 1))

        states = [masked(mat.state0(params), S[0]["cmask"])]
        for l in range(self.cmg.L - 1):
            n_coarse = S[l + 1]["cmask"].shape[0]
            states.append(mat.coarsen(states[-1], S[l]["pos"], S[l]["invcnt"], n_coarse))
        return states

    def _solve_slab(self, S, params, b):
        cmg, L = self.cmg, self.cmg.L
        S = [{k: a[0] for k, a in d.items()} for d in S]          # drop the slab axis (size 1)
        params = jax.tree_util.tree_map(lambda a: a[0], params)
        b = b[0]
        states = self._states(S, params)
        S = [{**S[l], "state": states[l]} for l in range(L)]
        Dinvs = [self._dinv(S[l]) for l in range(L)]
        if cmg.smoother == "chebyshev":
            S = [{**S[l], "lam": _cheb_lmax(lambda x, l=l: self._mv(x, S[l]), Dinvs[l], S[l], cmg.vec,
                                            lambda p, q, l=l: self._dot(p, q, S[l]))}
                 for l in range(L - 1)] + [S[-1]]
        else:
            S = [{**S[l], **_color_plan(S[l], cmg.vec)} for l in range(L)]
        l0 = S[0]; f0 = l0["free"]
        A = lambda x: self._mv(x, l0)
        M = lambda r: self._vcycle(r, S, Dinvs, 0)
        amax = lambda r: jax.lax.pmax(jnp.max(jnp.abs(r)), _AXIS)

        b = b * f0
        u = jnp.zeros_like(b)
        r = b
        r0 = amax(r) + 1e-30; tol = cmg.cg_tol * r0
        z = M(r); rz = self._dot(r, z, l0)

        def cond(st):
            u, r, p, rz, k = st
            return (amax(r) > tol) & (k < cmg.cg_maxit)

        def body(st):
            u, r, p, rz, k = st
            Ap = A(p); alpha = rz / (self._dot(p, Ap, l0) + 1e-30)
            u = u + alpha * p; r = r - alpha * Ap
            z = M(r); rz_new = self._dot(r, z, l0)
            p = z + (rz_new / (rz + 1e-30)) * p
            return (u, r, p, rz_new, k + 1)

        u, r, p, rz, k = jax.lax.while_loop(cond, body, (u, r, z, rz, 0))

        # self-adjoint compliance c = u^T K u and dc = -u^T (dK/dparams) u, cell by cell
        ue = u[l0["edof"]]
        mat = cmg.material

        def energy(p_):
            st = mat.state0(p_)
            st = st * l0["cmask"].reshape((-1,) + (1,) * (st.ndim - 1))
            return jnp.sum(ue * mat.matvec(st, ue))

        c_loc, pull = jax.vjp(energy, params)
        (g,) = pull(jnp.ones_like(c_loc))
        dc = jax.tree_util.tree_map(lambda x: -x[None], g)
        one = jnp.ones((1,))
        return dict(u=u[None], dc=dc, c=jax.lax.psum(c_loc, _AXIS) * one,
                    iterations=k * one.astype(jnp.int32), residual=(amax(r) / r0) * one)

    # --- public --------------------------------------------------------------
    def create_solver(self, part):
        """``solve(params_s, b_s) -> dict`` with ``u`` ``(P, CN*vec)`` (one row
        per device; ``merge_nodes`` gives the band layout), ``c`` (compliance
        ``b^T u``), ``dc`` (its design sensitivity per slab cell, shaped like
        ``params_s``; ``merge_cells``), ``iterations`` and ``residual``.

        ``params_s``: the design per slab (``split_cells``; an array or a
        tuple of arrays), ``b_s``: the load per slab (``split_nodes``). The
        structure is placed on the devices once here."""
        spec = PartitionSpec(_AXIS)
        sharding = jax.sharding.NamedSharding(self.mesh, spec)
        put = lambda tree: jax.tree_util.tree_map(lambda a: jax.device_put(_host(a), sharding), tree)
        S_dev = put(part["S"])
        if self._jit is None:
            def run(S, params, b):
                specs = jax.tree_util.tree_map(lambda _: spec, (S, params, b))
                return jax.shard_map(self._solve_slab, mesh=self.mesh, in_specs=specs,
                                     out_specs=spec)(S, params, b)
            self._jit = jax.jit(run)

        def solve(params_s, b_s):
            out = self._jit(S_dev, put(_as_tuple(params_s) if isinstance(params_s, (tuple, list))
                                       else params_s), put(b_s))
            return dict(out, c=float(out["c"][0]), iterations=int(out["iterations"][0]),
                        residual=float(out["residual"][0]))

        return solve

    def compliance(self, part, b):
        """The compliance ``b^T u(rho)`` as a JAX function of the band design ``rho``
        (``(na,)``, the cells of ``part``), solved over the devices. Its gradient is the
        adjoint sensitivity the solve already returns (compliance is self-adjoint), wired
        in with ``jax.custom_vjp``, so ``jax.grad`` and ``jax.value_and_grad`` work and
        compose with the rest of a JAX program; no second solve.

        ``b``: the load in the band DOF layout (``cmg.load_vector`` /
        ``cmg.face_load_vector``)."""
        self.create_solver(part)                                     # compiles once
        sharding = jax.sharding.NamedSharding(self.mesh, PartitionSpec(_AXIS))
        S_dev = jax.tree_util.tree_map(lambda a: jax.device_put(_host(a), sharding), part["S"])
        b_dev = jax.device_put(_host(self.split_nodes(part, b)), sharding)

        def run(rho):
            rho_s = jax.device_put(self.split_cells_dev(part, rho), sharding)
            return self._jit(S_dev, rho_s, b_dev)

        @jax.custom_vjp
        def c(rho):
            return run(rho)["c"][0]

        def fwd(rho):
            out = run(rho)
            return out["c"][0], self.merge_cells_dev(part, out["dc"])

        def bwd(dc, g):
            return (g * dc,)

        c.defvjp(fwd, bwd)
        return c
