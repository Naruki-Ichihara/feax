"""Condense benchmark results into the JSON the landing page charts read.

    python docs/tools/mosaic_bench_data.py RESULTS_DIR [-o docs/static/data/bench.json]
        [--problem structural-mesh] [--feax-version 1.0.3]
        [--mg SPINEAX_OUT_DIR] [--topopt TOPOPT_LOG]

Three sources, the last two optional:

- RESULTS_DIR, a ``mosaic-results`` directory: feax against the other GPU codes (speed).
- ``--mg``: the multi-GPU cuDSS runs (``elasticity.json``, ``laplace_big.json`` of
  ``spineax_mg_bench.py``): refactorisation time on 1 to 4 GPUs (scale).
- ``--topopt``: the log of a ``ge_bracket_topopt.py`` run: grid size and time per iteration
  of its finest level (design).

RESULTS_DIR is a ``mosaic-results`` directory (it holds ``<problem>/cost/...``). The script
reads the two size sweeps of the cost suite: ``spatial_cost`` (one forward solve) and
``vjp_cost/by_N`` (one gradient of the compliance with respect to the density), and writes
(times in s: mean and std over the trials, and the first call; peak GPU/host memory in MiB)

    {problem, hardware, feax_version, timestamp, sizes: [{nx, dofs}],
     solvers: [{name, feax, method, solve, grad, solve_std, grad_std, vram, grad_vram, ram,
                solve_first, grad_first}],   # lists, one entry per size, null = no result
     headline: [{value, label, note}]}

Every number on the page comes from this file; the headline figures are computed here from
the same series the charts draw, so they cannot drift from them. A text table of the same
numbers is printed for checking.

The plate is Lx x Ly x Lz = 2 x 1 x 1 with nx x 2 x nx/2 HEX8 cells, three unknowns per node.
"""
import argparse
import json
import os

# How each solver solves its linear system: shown beside its name.
METHOD = {
    "feax": "direct, cuDSS",
    "feax (AMG-CG)": "CG, algebraic multigrid",
    "feax (Jacobi-CG)": "CG, Jacobi",
    "feax (Jacobi-BiCGSTAB)": "BiCGSTAB, Jacobi",
    "torch-fem": "CG, Jacobi",
    "JAX-FEM": "BiCGSTAB, Jacobi",
}
ORDER = ["feax", "feax (AMG-CG)", "feax (Jacobi-CG)", "feax (Jacobi-BiCGSTAB)", "torch-fem", "JAX-FEM"]


def dofs(nx):
    return (nx + 1) * 3 * (nx // 2 + 1) * 3


def load(path):
    """{solver: {nx: metrics}} and the list of nx of one sweep."""
    with open(path) as f:
        r = json.load(f)
    by = {}
    for x in r["results"]:
        by.setdefault(x["solver"], {})[int(x["sweep_value"])] = x["metrics"]
    return r, by, [int(v) for v in r["sweep"]["values"]]


def series(by, name, nxs, key="mean"):
    out = []
    for n in nxs:
        v = by.get(name, {}).get(n, {}).get(key)
        out.append(None if v is None or v != v else float(v))
    return out


def fmt_t(t):
    return f"{t * 1e3:.0f} ms" if t < 0.1 else f"{t:.2f} s" if t < 10 else f"{t:.1f} s"


def fmt_n(n):
    return f"{n / 1e6:.1f}M" if n >= 1e6 else f"{n / 1e3:.0f}k" if n >= 1e4 else f"{n:,}"


def best(solvers, key, i, feax):
    """(time, "name, method") of the fastest solver of one family at size index i, or None."""
    c = [(s[key][i], s["name"] if "(" in s["name"] or not s["method"] else f"{s['name']}, {s['method']}")
         for s in solvers if s["feax"] == feax and s[key][i] is not None]
    return min(c) if c else None


def headline(solvers, sizes):
    """Figures for the stat tiles, each read off the series the charts draw."""
    out = []
    last = len(sizes) - 1
    for key, what in (("solve", "forward solve"), ("grad", "gradient")):
        f = best(solvers, key, last, True)
        if f:
            out.append(dict(value=fmt_t(f[0]), label=f"{what} at {fmt_n(sizes[last]['dofs'])} unknowns",
                            note=f[1]))
    # against the fastest other code at the largest size, only where feax is ahead there
    f, o = best(solvers, "solve", last, True), best(solvers, "solve", last, False)
    if f and o and o[0] > f[0]:
        r = o[0] / f[0]
        out.append(dict(value=f"{r:.1f}x", label=f"faster than {o[1].split(',')[0]} at "
                        f"{fmt_n(sizes[last]['dofs'])} unknowns", note=f"forward solve, {f[1]}"))
    fg, og = best(solvers, "grad", last, True), best(solvers, "grad", last, False)
    if fg and og and og[0] > fg[0]:
        out.append(dict(value=f"{og[0] / fg[0]:.1f}x", label=f"faster gradient than {og[1].split(',')[0]}",
                        note=f"at {fmt_n(sizes[last]['dofs'])} unknowns, {fg[1]}"))
    return out


def mg_data(d):
    """Refactorisation time of the multi-GPU cuDSS runs: {problem: {sizes, series}}.

    ``factorize_s`` is the steady refactorisation (the symbolic analysis reused), the cost an
    optimisation loop pays per iteration. ``mg1`` equals one device and is left out. A size
    a device count could not factor (out of memory) is ``None`` and listed in ``failed``."""
    out = {}
    for fn, prob in (("elasticity.json", "elasticity"), ("laplace_big.json", "laplace")):
        path = os.path.join(d, fn)
        if not os.path.exists(path):
            continue
        with open(path) as f:
            rows = json.load(f)
        sizes = sorted({r["dofs"] for r in rows})
        series = []
        for case, gpus in (("single", 1), ("mg2", 2), ("mg3", 3), ("mg4", 4)):
            by = {r["dofs"]: r for r in rows if r["case"] == case}
            if not by:
                continue
            vals = [by[n].get("factorize_s") if n in by else None for n in sizes]
            mem = [max(by[n]["gpu_mem_mib"]) if n in by and by[n].get("gpu_mem_mib") else None for n in sizes]
            failed = [n for n in sizes if n in by and by[n].get("factorize_s") is None]
            series.append(dict(gpus=gpus, factorize=vals, mem_max_mib=mem, failed=failed))
        out[prob] = dict(sizes=sizes, series=series)
    return out


def topopt_data(log):
    """Grid, part and band size and time per iteration of the finest level of a topopt log."""
    import re
    with open(log) as f:
        txt = f.read()
    g = re.search(r"finest grid \((\d+), (\d+), (\d+)\) = ([\d.]+)M cells, DOF (\d+)M", txt)
    d = re.search(r"\[L0\] design cells ([\d.]+)M of ([\d.]+)M part cells", txt)
    its = re.findall(r"\[L0\] it +(\d+) \S c=(\S+) .*band=([\d.]+)M +([\d.]+)s", txt)
    slabs = re.search(r"--slabs (\d+)", txt)
    if not (g and its):
        return None
    tail = sorted(float(t) for *_, t in its[-5:])            # the band has settled by then
    return dict(grid=[int(g.group(i)) for i in (1, 2, 3)], voxels=float(g.group(4)) * 1e6,
                dofs=float(g.group(5)) * 1e6,
                part_cells=float(d.group(2)) * 1e6 if d else None,
                band_cells=float(its[-1][2]) * 1e6, iterations=len(its),
                s_per_iteration=tail[len(tail) // 2], compliance=float(its[-1][1]),
                gpus=int(slabs.group(1)) if slabs else None)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results")
    ap.add_argument("-o", "--out", default=os.path.join(os.path.dirname(__file__), "..", "static", "data", "bench.json"))
    ap.add_argument("--problem", default="structural-mesh")
    ap.add_argument("--feax-version", default=None, help="shown on the page; not stored in the results")
    ap.add_argument("--mg", default=None, help="directory of the multi-GPU cuDSS result files")
    ap.add_argument("--topopt", default=None, help="log of a ge_bracket_topopt.py run")
    ap.add_argument("--topopt-gpus", default="3 x H100", help="hardware of the topopt run, for the caption")
    args = ap.parse_args()

    cost = os.path.join(args.results, args.problem, "cost")
    r_s, solve, nxs = load(os.path.join(cost, "spatial_cost", "result.json"))
    _, grad, nxs_g = load(os.path.join(cost, "vjp_cost", "by_N", "result.json"))
    assert nxs == nxs_g, "the forward and gradient sweeps must share their sizes"
    sizes = [dict(nx=n, dofs=dofs(n)) for n in nxs]

    names = [n for n in ORDER if n in solve] + sorted(n for n in solve if n not in ORDER)
    solvers = [dict(name=n, feax=n.startswith("feax"), method=METHOD.get(n, ""),
                    solve=series(solve, n, nxs), grad=series(grad, n, nxs),
                    solve_std=series(solve, n, nxs, "std"), grad_std=series(grad, n, nxs, "std"),
                    vram=series(solve, n, nxs, "vram_peak_mib"),
                    grad_vram=series(grad, n, nxs, "vram_peak_mib"),
                    ram=series(solve, n, nxs, "ram_peak_mib"),
                    solve_first=series(solve, n, nxs, "first_call_s"),
                    grad_first=series(grad, n, nxs, "first_call_s")) for n in names]

    ex = r_s.get("extras", {})
    # one run records "hardware"; a merged re-run records it per solver
    hw = ex.get("hardware") or next(iter((ex.get("hardware_by_solver") or {}).values()), {})
    gpus_seen = {(h.get("gpus") or ["?"])[0] for h in (ex.get("hardware_by_solver") or {}).values()}
    if len(gpus_seen) > 1:
        print("WARNING: the solvers were measured on different GPUs:", gpus_seen)
    gpu = (hw.get("gpus") or ["?"])[0].split(",")[0]
    data = dict(problem=args.problem, feax_version=args.feax_version,
                timestamp=r_s.get("provenance", {}).get("run_meta", {}).get("timestamp"),
                hardware=dict(gpu=gpu, cpu=hw.get("cpu"), n_trials=r_s["params"].get("cost", {}).get("n_trials")),
                sizes=sizes, solvers=solvers, headline=headline(solvers, sizes),
                mg=mg_data(args.mg) if args.mg else None,
                topopt=topopt_data(args.topopt) if args.topopt else None)
    if data["topopt"]:
        data["topopt"]["hardware"] = args.topopt_gpus
    out = os.path.abspath(args.out)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as f:
        json.dump(data, f, separators=(",", ":"))

    for key, title in (("solve", "forward solve, s"), ("grad", "gradient, s")):
        print(f"\n{title}  ({gpu})")
        print("unknowns".ljust(24) + "".join(f"{fmt_n(s['dofs']):>9s}" for s in sizes))
        for s in solvers:
            print(s["name"].ljust(24) + "".join("        -" if v is None else f"{v:9.3f}" for v in s[key]))
    for prob, m in (data["mg"] or {}).items():
        print(f"\nmulti-GPU cuDSS refactorisation, {prob}, s")
        print("unknowns".ljust(24) + "".join(f"{fmt_n(n):>9s}" for n in m["sizes"]))
        for sr in m["series"]:
            print(f"{sr['gpus']} GPU".ljust(24) + "".join(
                "      OOM" if v is None and n in sr["failed"] else "        -" if v is None else f"{v:9.3f}"
                for v, n in zip(sr["factorize"], m["sizes"])))
    if data["topopt"]:
        print("\ntopopt:", data["topopt"])
    print("\nheadline:")
    for h in data["headline"]:
        print(f"  {h['value']:>10s}  {h['label']}  [{h['note']}]")
    print(f"\nwrote {out} ({os.path.getsize(out)} bytes)")


if __name__ == "__main__":
    main()
