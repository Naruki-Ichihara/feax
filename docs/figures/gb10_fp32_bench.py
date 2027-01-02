"""Measurements behind docs/figures/gb10_fp32.py (run on the GPU, one point per process).

    python gb10_fp32_bench.py gemm                  # dense matmul TFLOP/s, FP32 vs FP64
    python gb10_fp32_bench.py fe 1000000 float32    # one cantilever solve: DOF, factor precision

Each run prints one JSON line; collect them into data/gb10_fp32.json ("gemm" list, "fe" list).
The FE case is a HEX8 cantilever (8 x 2 x 2, clamped at x = 0, bending traction at x = 8),
factorized and solved through feax's cuDSS layer with refine_tol = 1e-10. A fresh process per
point keeps earlier factors out of memory.
"""
import os, sys, time, json
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ["FEAX_X64"] = "1"; os.environ["FEAX_CUDSS_FACTOR_CACHE"] = "1"
import jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)


def gemm():
    jax.config.update("jax_default_matmul_precision", "highest")   # no TF32
    out = []
    for n in (1024, 2048, 4096, 8192):
        for dt in (jnp.float32, jnp.float64):
            k = jax.random.PRNGKey(0)
            a = jax.random.normal(k, (n, n), dt); b = jax.random.normal(k, (n, n), dt)
            f = jax.jit(lambda a, b: a @ b)
            f(a, b).block_until_ready()
            reps = max(2, int(2e11 / (2 * n**3))) if dt == jnp.float32 else max(1, int(1e10 / (2 * n**3)))
            t0 = time.perf_counter()
            for _ in range(reps):
                c = f(a, b)
            c.block_until_ready()
            dt_s = (time.perf_counter() - t0) / reps
            tf = 2 * n**3 / dt_s / 1e12
            out.append(dict(n=n, dtype=jnp.dtype(dt).name, tflops=tf))
            print(n, jnp.dtype(dt).name, f"{tf:.3f} TFLOP/s", flush=True)
    print(json.dumps(out))


def fe_point():
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../../examples/benchmark"))
    from bench_linear_elasticity import resolution_for_dof
    import numpy as onp, feax as fe
    from feax.solvers import _cudss_compat as cc
    from feax_cudss.cudss import solver as cs
    target, prec = int(sys.argv[2]), sys.argv[3]
    E0, NU, L, DIMS = 70e3, 0.3, 8.0, (8.0, 2.0, 2.0)
    class P(fe.Problem):
        def get_tensor_map(self):
            def s(ug, E):
                mu, lam = E/(2*(1+NU)), E*NU/((1+NU)*(1-2*NU)); eps = 0.5*(ug+ug.T)
                return lam*jnp.trace(eps)*jnp.eye(3) + 2*mu*eps
            return s
        def get_surface_maps(self): return [lambda u, x, t: jnp.array([0., 0., t])]
    nx, ny, nz, dof = resolution_for_dof(target, DIMS); h = (DIMS[0]/nx, DIMS[1]/ny, DIMS[2]/nz)
    mesh = fe.StructuredGrid((nx, ny, nz), spacing=h).to_mesh()
    prob = P(mesh, vec=3, dim=3, ele_type="HEX8", location_fns=[lambda p: jnp.isclose(p[0], L, 1e-5+0.5*h[0])])
    bc = fe.DirichletBCConfig([fe.DirichletBCSpec(location=lambda p: jnp.isclose(p[0], 0., 1e-5), component="all", value=0.)]).create_bc(prob)
    tp = fe.TracedParams(volume_vars=(jnp.full(len(mesh.points), E0),), surface_vars=[(fe.TracedParams.create_uniform_surface_var(prob, 1e-3),)])
    u0 = fe.zero_like_initial_guess(prob, bc)
    A = fe.create_J_bc_csr_function(prob, bc)(u0, tp); b = -fe.create_res_bc_function(prob, bc)(u0, tp)
    v, ip, ix = jnp.asarray(A.data), jnp.asarray(A.indptr, jnp.int32), jnp.asarray(A.indices, jnp.int32)
    del A
    kw = dict(mtype_id=3, mview_id=0, precision=prec, refine_tol=1e-10, refine_maxiter=30)
    solve = jax.jit(lambda vv, bb: cc.solve_with(cc.factorize(vv, ip, ix, **kw), bb))
    solve(v, b).block_until_ready()                                    # compile + warm
    t0 = time.perf_counter(); x = solve(v, b).block_until_ready(); t_total = time.perf_counter() - t0
    tok = cc.factorize(v, ip, ix, **kw)
    inner = tok.inner if isinstance(tok, cc.MixedToken) else tok
    lu_nnz = int(onp.asarray(cs.query(inner)["lu_nnz"]).ravel()[0])
    Kop = fe.csr.CSRMatrix(v, ip, ix, (b.shape[0],) * 2)
    bn = float(jnp.linalg.norm(b)); rel = float(jnp.linalg.norm(b - Kop @ x) / bn)
    hist = []
    if prec == "float32":                                               # residual after each correction
        M = lambda r: cs.solve(inner, r.astype(jnp.float32)).astype(jnp.float64)
        xx = M(b)
        for k in range(12):
            r = b - Kop @ xx; hist.append(float(jnp.linalg.norm(r) / bn))
            if hist[-1] < 1e-14: break
            xx = xx + M(r)
    rec = dict(dof=dof, precision=prec, total_s=t_total, lu_nnz=lu_nnz,
               factor_GB=lu_nnz * (4 if prec == "float32" else 8) / 1e9, rel_res=rel, hist=hist,
               umax=float(jnp.abs(x).max()))
    print(json.dumps(rec), flush=True)


if __name__ == "__main__":
    {"gemm": gemm, "fe": fe_point}[sys.argv[1]]()
