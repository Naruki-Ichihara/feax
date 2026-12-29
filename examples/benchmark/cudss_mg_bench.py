"""cuDSS MG-mode scaling with feax-cudss: one SPD system, factorized on 1..k GPUs.

Two matrices (upper-triangle CSR, SPD -> Cholesky):

    laplace     7-point Laplacian on an n^3 grid, one unknown per node
    elasticity  HEX8 linear elasticity (nu = 0.3) on an n^3-cell box, three
                unknowns per node, the x = 0 face clamped: 3 (n+1)^3 DOFs and
                the denser fill of a vector problem

For each n it times
ANALYSIS, FACTORIZATION (median of refactorize) and SOLVE with:

    single   the ordinary single-GPU handle (devices=None)
    mg1      MG mode on one GPU (cost of the MG path itself)
    mg2/mg3/mg4  MG mode on 2 / 3 / 4 GPUs (as many as are visible)

and prints the per-GPU memory in use after factorization (nvidia-smi), since
spreading the factors is the point of MG mode. Run with
XLA_PYTHON_CLIENT_PREALLOCATE=false so XLA leaves the other GPUs to cuDSS.

    python examples/benchmark/cudss_mg_bench.py --n 60 80 100 --repeat 3
    python examples/benchmark/cudss_mg_bench.py --problem elasticity --n 32 48 64
"""

import argparse
import json
import subprocess
import time

import jax
import jax.numpy as jnp
import numpy as np
import scipy.sparse as sp

jax.config.update("jax_enable_x64", True)

from feax_cudss import cudss  # noqa: E402


def laplacian_upper(n):
    one = sp.diags([-np.ones(n - 1), 2 * np.ones(n), -np.ones(n - 1)], [-1, 0, 1])
    eye = sp.identity(n)
    A = (sp.kron(sp.kron(one, eye), eye) + sp.kron(sp.kron(eye, one), eye)
         + sp.kron(sp.kron(eye, eye), one)).tocsr()
    U = sp.triu(A, format="csr")
    U.sort_indices()
    return A, U


def _hex8_ke(nu=0.3):
    """24x24 stiffness of a unit HEX8 cell, unit Young's modulus, 2x2x2 Gauss."""
    lam, mu = nu / ((1 + nu) * (1 - 2 * nu)), 1 / (2 * (1 + nu))
    D = np.zeros((6, 6))
    D[:3, :3] = lam
    D[np.arange(3), np.arange(3)] += 2 * mu
    D[np.arange(3, 6), np.arange(3, 6)] = mu
    corners = np.array([(a, b, c) for a in (0, 1) for b in (0, 1) for c in (0, 1)], float)
    g = 0.5 / np.sqrt(3.0)
    KE = np.zeros((24, 24))
    for q in corners:
        x = 0.5 + (2 * q - 1) * g
        B = np.zeros((6, 24))
        for a, c in enumerate(corners):
            s = 2 * c - 1
            f = np.where(c == 1, x, 1 - x)                  # 1D shape values
            dN = np.array([s[0] * f[1] * f[2], f[0] * s[1] * f[2], f[0] * f[1] * s[2]])
            B[0, 3 * a], B[1, 3 * a + 1], B[2, 3 * a + 2] = dN
            B[3, 3 * a], B[3, 3 * a + 1] = dN[1], dN[0]
            B[4, 3 * a + 1], B[4, 3 * a + 2] = dN[2], dN[1]
            B[5, 3 * a], B[5, 3 * a + 2] = dN[2], dN[0]
        KE += B.T @ D @ B / 8.0
    return KE, corners.astype(np.int64)


def elasticity_upper(n):
    """HEX8 elasticity on n^3 unit cells, x = 0 clamped (identity rows)."""
    KE, corners = _hex8_ke()
    m = n + 1
    i, j, k = np.meshgrid(np.arange(n), np.arange(n), np.arange(n), indexing="ij")
    i, j, k = i.ravel(), j.ravel(), k.ravel()
    node = np.stack([(i + c[0]) * m * m + (j + c[1]) * m + (k + c[2]) for c in corners], 1)
    dof = (3 * node[:, :, None] + np.arange(3)).reshape(-1, 24).astype(np.int32)
    ndof = 3 * m ** 3
    free = np.ones(ndof, bool)
    free[: 3 * m * m] = False                               # nodes with i == 0
    rows = np.repeat(dof, 24, axis=1).ravel()
    cols = np.tile(dof, (1, 24)).ravel()
    keep = free[rows] & free[cols]
    data = np.tile(KE.ravel(), dof.shape[0])[keep]
    A = sp.coo_matrix((data, (rows[keep], cols[keep])), shape=(ndof, ndof)).tocsr()
    A = (A + sp.diags((~free).astype(float))).tocsr()
    U = sp.triu(A, format="csr")
    U.sort_indices()
    return A, U


def gpu_mem_mib():
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, check=False).stdout
    return [int(x) if x.isdigit() else None for x in out.split()]


def timed(fn):
    t0 = time.perf_counter()
    out = fn()
    jax.block_until_ready(out)
    return out, time.perf_counter() - t0


def run_case(values, offsets, columns, b, A, devices, repeat):
    token, t_an = timed(lambda: cudss.analyze(values, offsets, columns,
                                              mtype_id="spd", devices=devices))
    token, t_fac0 = timed(lambda: cudss.factorize(token, values))
    mem = gpu_mem_mib()
    facs = []
    for _ in range(repeat):
        token, t = timed(lambda: cudss.refactorize(token, values))
        facs.append(t)
    sols = []
    for _ in range(repeat):
        x, t = timed(lambda: cudss.solve(token, b))
        sols.append(t)
    r = A @ np.asarray(x) - np.asarray(b)
    rel = float(np.linalg.norm(r) / np.linalg.norm(np.asarray(b)))
    lu_nnz = int(np.asarray(cudss.query(token)["lu_nnz"])[0])
    cudss.release(token)
    return dict(analyze_s=t_an, factorize_first_s=t_fac0,
                factorize_s=float(np.median(facs)), solve_s=float(np.median(sols)),
                rel_residual=rel, lu_nnz=lu_nnz, gpu_mem_mib=mem)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, nargs="+", default=[60, 80, 100])
    ap.add_argument("--problem", choices=("laplace", "elasticity"), default="laplace")
    ap.add_argument("--repeat", type=int, default=3)
    ap.add_argument("--out", default="cudss_mg_bench.json")
    ap.add_argument("--cases", nargs="+", default=None,
                    help="only these cases (single, mg1, mg2, ...); default all the GPUs allow")
    args = ap.parse_args()

    ngpu = len(jax.devices("gpu"))
    cases = [("single", None), ("mg1", (0,))]
    cases += [(f"mg{k}", tuple(range(k))) for k in (2, 3, 4, 8) if k <= ngpu]
    if args.cases:
        cases = [c for c in cases if c[0] in args.cases]
    print(f"GPUs: {ngpu} ({jax.devices('gpu')[0].device_kind}); cases: "
          f"{[c for c, _ in cases]}", flush=True)

    results = []
    failed = set()                     # a case that failed at some n is not tried at larger n
    for n in args.n:
        if all(name in failed for name, _ in cases):
            print(f"every case failed below n={n}; stopping", flush=True)
            break
        t0 = time.perf_counter()
        A, U = (laplacian_upper if args.problem == "laplace" else elasticity_upper)(n)
        print(f"{args.problem} n={n}: {A.shape[0]} dofs, nnz(upper) {U.nnz}, "
              f"assembled in {time.perf_counter() - t0:.1f}s", flush=True)
        values = jnp.asarray(U.data, jnp.float64)
        offsets = jnp.asarray(U.indptr, jnp.int32)
        columns = jnp.asarray(U.indices, jnp.int32)
        b = jnp.asarray(np.random.default_rng(n).standard_normal(A.shape[0]))
        for name, devices in cases:
            if name in failed:
                continue
            try:
                rec = run_case(values, offsets, columns, b, A, devices, args.repeat)
            except Exception as e:  # e.g. out of memory on one GPU
                rec = dict(error=f"{type(e).__name__}: {str(e)[:300]}")
                failed.add(name)
            rec.update(problem=args.problem, n=n, dofs=int(A.shape[0]), case=name)
            results.append(rec)
            print(json.dumps(rec), flush=True)
            with open(args.out, "w") as f:
                json.dump(results, f, indent=1)

    print("\n  n     dofs   case    analyze  factor   solve   rel.res   mem/GPU [MiB]")
    for r in results:
        if "error" in r:
            print(f"{r['n']:4d} {r['dofs']:8d}  {r['case']:6s}  {r['error'][:60]}")
            continue
        print(f"{r['n']:4d} {r['dofs']:8d}  {r['case']:6s} {r['analyze_s']:7.2f} "
              f"{r['factorize_s']:7.2f} {r['solve_s']:7.3f}  {r['rel_residual']:.1e}  "
              f"{r['gpu_mem_mib']}")


if __name__ == "__main__":
    main()
