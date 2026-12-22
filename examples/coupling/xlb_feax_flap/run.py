"""One-way fluid-structure coupling through two Tesseracts: XLB's flow loads a feax structure.

A flexible flap stands on the floor of a channel. The fluid Tesseract (``fluid/``, XLB, lattice
Boltzmann) runs the flow to a steady state and returns the force on every voxel of the flap. This
script turns those forces into newtons and hands them, voxel for voxel, to the solid Tesseract
(``solid/``, feax, HEX8 finite elements), which returns the deflection. The gradient of the
flap's compliance with respect to the Young's modulus of every voxel comes from the solid
Tesseract's vector-Jacobian product, the adjoint of the feax solve.

One-way: the flap's deflection is not fed back to the flow. That is sound while the deflection
stays well under one lattice voxel, which the script checks.

Each Tesseract is served in its own process (``tesseract-runtime serve``), as it would be from
its container, and called over HTTP: the fluid runs XLB in single precision and the solid runs
feax in double precision, in separate JAX processes on the same GPU. ``--in-process`` loads both
into this process instead.

    python examples/coupling/xlb_feax_flap/run.py --out flap_out

Needs xlb (and warp-lang), feax and tesseract-core[runtime]. Writes ``result.npz``,
``flap.vtu`` (displacement and dC/dE per cell) and ``flap.png``.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import requests
from tesseract_core import Tesseract

HERE = Path(__file__).resolve().parent


def serve(name: str, port: int, log: Path):
    """Start ``name/tesseract_api.py`` as a Tesseract server; return the process once it answers."""
    env = dict(os.environ, XLA_PYTHON_CLIENT_PREALLOCATE="false")
    proc = subprocess.Popen(["tesseract-runtime", "serve", "--port", str(port)], cwd=HERE / name, env=env,
                            stdout=open(log, "w"), stderr=subprocess.STDOUT)
    for _ in range(600):
        if proc.poll() is not None:
            raise SystemExit(f"{name} Tesseract exited; see {log}")
        try:
            if requests.get(f"http://127.0.0.1:{port}/health", timeout=1).ok:
                return proc
        except requests.RequestException:
            pass
        time.sleep(0.5)
    proc.kill()
    raise SystemExit(f"{name} Tesseract did not start; see {log}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, default=Path("flap_out"))
    ap.add_argument("--in-process", action="store_true", help="load both Tesseracts into this process")
    ap.add_argument("--plot-only", action="store_true", help="redraw the figure from OUT/result.npz")
    # the flow, in lattice units
    ap.add_argument("--grid", type=int, nargs=3, default=(160, 64, 64))
    ap.add_argument("--flap-lo", type=int, nargs=3, default=(40, 1, 20))
    ap.add_argument("--flap-hi", type=int, nargs=3, default=(44, 33, 44))
    ap.add_argument("--u-lattice", type=float, default=0.05, help="peak inlet velocity, lattice units")
    ap.add_argument("--omega", type=float, default=1.6)
    ap.add_argument("--steps", type=int, default=12000)
    ap.add_argument("--average-last", type=int, default=3000)
    # physical scales: what one voxel, the peak inlet velocity and the fluid are
    ap.add_argument("--dx", type=float, default=1e-3, help="voxel size, m")
    ap.add_argument("--u-peak", type=float, default=0.1, help="peak inlet velocity, m/s")
    ap.add_argument("--rho", type=float, default=1200.0, help="fluid density, kg/m^3")
    # the flap
    ap.add_argument("--E", type=float, default=1.0e6, help="Young's modulus of the flap, Pa (silicone rubber)")
    ap.add_argument("--nu", type=float, default=0.45)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.plot_only:
        r = np.load(args.out / "result.npz")
        write_outputs(args, r["speed_midplane"], r["points"], r["cells"], r["displacement"], r["force"], r["dCdE"])
        return

    procs = []
    try:
        if args.in_process:
            fluid = Tesseract.from_tesseract_api(HERE / "fluid" / "tesseract_api.py")
            solid = Tesseract.from_tesseract_api(HERE / "solid" / "tesseract_api.py")
        else:
            procs = [serve("fluid", 8711, args.out / "fluid_server.log"),
                     serve("solid", 8712, args.out / "solid_server.log")]
            fluid = Tesseract.from_url("http://127.0.0.1:8711", timeout=3600)
            solid = Tesseract.from_url("http://127.0.0.1:8712", timeout=600)

        # 1. the flow
        t0 = time.time()
        flow = fluid.apply({"grid_shape": args.grid, "flap_lo": args.flap_lo, "flap_hi": args.flap_hi,
                            "u_max": args.u_lattice, "omega": args.omega, "steps": args.steps,
                            "average_last": args.average_last, "return_velocity": True})
        t_fluid = time.time() - t0
        drag = np.asarray(flow["drag_history"])
        tail = drag[-len(drag) // 4:]
        print(f"fluid: Re {flow['reynolds']:.1f}, {args.steps} steps in {flow['wall_time']:.0f} s; "
              f"drag (lattice) {tail.mean():.4f} +- {tail.std():.4f} over the last quarter", flush=True)

        # 2. the coupling map: lattice force per voxel -> newtons on the same voxel
        dt = args.u_lattice * args.dx / args.u_peak                       # s per time step
        F = np.asarray(flow["force"], np.float64) * args.rho * args.dx ** 4 / dt ** 2
        voxels = np.asarray(flow["flap_voxels"])
        nu_phys = flow["viscosity"] * args.dx ** 2 / dt
        print(f"scales: dt {dt:.2e} s, fluid viscosity {nu_phys:.2e} m^2/s; force on the flap "
              f"{F.sum(0)} N", flush=True)

        # 3. the structure
        E = np.full(len(voxels), args.E)
        inputs = {"voxels": voxels, "voxel_size": args.dx, "youngs_modulus": E, "poisson_ratio": args.nu,
                  "force": F}
        t0 = time.time()
        res = solid.apply(inputs)
        u = np.asarray(res["displacement"])
        tip = np.asarray(res["top_deflection"])
        print(f"solid: {len(res['cells'])} HEX8 cells, top deflection {tip * 1e3} mm, max |u| "
              f"{np.linalg.norm(u, axis=1).max() * 1e3:.3f} mm, compliance {float(res['compliance']):.4e} J",
              flush=True)
        if np.linalg.norm(u, axis=1).max() > 0.5 * args.dx:
            print("warning: the flap moves more than half a voxel; one-way coupling is a poor approximation",
                  flush=True)

        # 4. the gradient through the solid Tesseract
        g = solid.vector_jacobian_product(inputs, ["youngs_modulus", "force"], ["compliance"],
                                          {"compliance": np.array(1.0)})
        dCdE = np.asarray(g["youngs_modulus"])
        dCdF = np.asarray(g["force"])
        t_solid = time.time() - t0
        print(f"dC/dE: sum {dCdE.sum():.4e} (= -C/E for a uniform modulus: "
              f"{-float(res['compliance']) / args.E:.4e}); fluid {t_fluid:.0f} s, solid {t_solid:.1f} s",
              flush=True)

        np.savez(args.out / "result.npz", voxels=voxels, force=F, points=res["points"], cells=res["cells"],
                 displacement=u, dCdE=dCdE, dCdF=dCdF, speed_midplane=flow["speed_midplane"], drag=drag,
                 velocity=np.asarray(flow["velocity"], np.float32),
                 dt=dt, dx=args.dx, u_peak=args.u_peak, u_lattice=args.u_lattice, reynolds=flow["reynolds"],
                 fluid_seconds=flow["wall_time"], E=args.E, nu=args.nu, rho=args.rho, steps=args.steps,
                 grid=np.array(args.grid), flap_lo=np.array(args.flap_lo), flap_hi=np.array(args.flap_hi))
        write_outputs(args, np.asarray(flow["speed_midplane"]), np.asarray(res["points"]),
                      np.asarray(res["cells"]), u, F, dCdE)
    finally:
        for p in procs:
            p.terminate()
        for p in procs:
            p.wait(timeout=30)


def _surface_quads(cells):
    """Boundary faces of a HEX8 mesh (faces used by one cell only), as node quadruples."""
    faces = np.array([[0, 3, 2, 1], [4, 5, 6, 7], [0, 1, 5, 4], [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7]])
    quads = cells[:, faces].reshape(-1, 4)
    key = np.sort(quads, axis=1)
    _, first, count = np.unique(key, axis=0, return_index=True, return_counts=True)
    return quads[first[count == 1]]


def write_outputs(args, speed_mid, points, cells, u, F, dCdE):
    import pyvista as pv
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import cm, colors
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    grid = pv.UnstructuredGrid(np.hstack([np.full((len(cells), 1), 8), cells]).ravel(),
                               np.full(len(cells), pv.CellType.HEXAHEDRON), points)
    grid.point_data["displacement"] = u
    grid.cell_data["force"] = F
    grid.cell_data["dC_dE"] = dCdE
    grid.save(args.out / "flap.vtu")

    nx, ny, nz = args.grid
    mm = args.dx * 1e3
    lo, hi = np.array(args.flap_lo), np.array(args.flap_hi)
    speed = np.asarray(speed_mid)[1:-1, 1:-1] * args.u_peak / args.u_lattice      # m/s, walls cropped
    k = 20.0                                                                        # deflection magnified
    umag = np.linalg.norm(u, axis=1) * 1e3

    fig = plt.figure(figsize=(16, 10.5))
    fig.suptitle(f"3D one-way fluid-structure coupling: XLB lattice Boltzmann (D3Q19, {nx} x {ny} x {nz} = "
                 f"{nx * ny * nz / 1e6:.2f} M lattice nodes) -> feax finite elements (3D HEX8, {len(cells)} cells, "
                 f"{len(points)} nodes)", fontsize=12)
    # the 3D overview: channel box, the mid-plane flow slice, the deformed flap
    ax3 = fig.add_axes([0.0, 0.40, 0.86, 0.55], projection="3d")
    Lx, Ly, Lz = nx * mm, ny * mm, nz * mm
    for xs, ys, zs in [((0, Lx), (0, 0), (0, 0)), ((0, Lx), (Ly, Ly), (0, 0)), ((0, Lx), (0, 0), (Lz, Lz)),
                       ((0, Lx), (Ly, Ly), (Lz, Lz)), ((0, 0), (0, Ly), (0, 0)), ((0, 0), (0, Ly), (Lz, Lz)),
                       ((Lx, Lx), (0, Ly), (0, 0)), ((Lx, Lx), (0, Ly), (Lz, Lz)), ((0, 0), (0, 0), (0, Lz)),
                       ((0, 0), (Ly, Ly), (0, Lz)), ((Lx, Lx), (0, 0), (0, Lz)), ((Lx, Lx), (Ly, Ly), (0, Lz))]:
        ax3.plot(xs, zs, ys, color="#999999", lw=0.7)          # plotted as (x, z, y): y up on screen
    X, Y = np.meshgrid(np.arange(1, nx - 1) * mm, np.arange(1, ny - 1) * mm, indexing="ij")
    norm_s = colors.Normalize(0, speed.max())
    ax3.plot_surface(X, np.full_like(X, 0.5 * Lz), Y, facecolors=cm.magma(norm_s(speed)), rstride=2, cstride=2,
                     shade=False, linewidth=0, alpha=0.55)
    quads = _surface_quads(cells)
    P = (points + k * u) * 1e3
    face_u = umag[quads].mean(axis=1)
    norm_u = colors.Normalize(0, umag.max())
    poly = Poly3DCollection(P[quads][:, :, [0, 2, 1]], facecolors=cm.viridis(norm_u(face_u)),
                            edgecolors=(0, 0, 0, 0.15), linewidths=0.2)
    ax3.add_collection3d(poly)
    ax3.set(xlim=(0, Lx), ylim=(0, Lz), zlim=(0, Ly), xlabel="x (flow), mm", ylabel="z, mm", zlabel="y, mm")
    ax3.set_title(f"Channel {Lx:.0f} x {Ly:.0f} x {Lz:.0f} mm, flow speed on its mid-plane z = {0.5 * Lz:.0f} mm; "
                  f"flap {' x '.join(str(int(v)) for v in (hi - lo) * mm)} mm (x, y, z), deflection x{k:.0f}", y=0.98)
    ax3.set_box_aspect((Lx, Lz, Ly))
    ax3.view_init(elev=22, azim=-62)
    ax3.set_box_aspect((Lx, Lz, Ly), zoom=1.15)
    fig.colorbar(cm.ScalarMappable(norm=norm_s, cmap="magma"), cax=fig.add_axes([0.84, 0.50, 0.010, 0.34]),
                 label="|u| fluid, m/s")
    fig.colorbar(cm.ScalarMappable(norm=norm_u, cmap="viridis"), cax=fig.add_axes([0.92, 0.50, 0.010, 0.34]),
                 label="|u| flap, mm")

    ax = [fig.add_axes([0.05, 0.07, 0.43, 0.30]), fig.add_axes([0.56, 0.07, 0.13, 0.30]),
          fig.add_axes([0.75, 0.07, 0.16, 0.30])]
    im = ax[0].imshow(speed.T, origin="lower", cmap="magma", extent=(mm, (nx - 1) * mm, mm, (ny - 1) * mm))
    ax[0].add_patch(plt.Rectangle((lo[0] * mm, lo[1] * mm), (hi[0] - lo[0]) * mm, (hi[1] - lo[1]) * mm,
                                  fc="#cfd3da", ec="white", lw=0.8))
    ax[0].set(xlabel="x, mm", ylabel="y, mm", title=f"Flow speed, slice z = {0.5 * Lz:.0f} mm of the 3D flow (XLB)")
    fig.colorbar(im, cax=fig.add_axes([0.49, 0.07, 0.008, 0.30]), label="|u|, m/s")
    zc = np.round(0.5 * (lo[2] + hi[2])) * args.dx
    sel = np.isclose(points[:, 2], zc)
    ax[1].scatter((points[sel, 0] + k * u[sel, 0]) * 1e3, (points[sel, 1] + k * u[sel, 1]) * 1e3,
                  c=umag[sel], cmap="viridis", norm=norm_u, s=12)
    ax[1].scatter(points[sel, 0] * 1e3, points[sel, 1] * 1e3, s=3, c="#bbbbbb")
    ax[1].set(xlabel="x, mm", ylabel="y, mm", title=f"Flap section z = {zc * 1e3:.0f} mm\nx{k:.0f} (feax)",
              aspect="equal")
    # -E dC/dE per cell, summed through the thickness: where stiffening the flap pays most
    cz = points[cells].mean(axis=1)
    jj = np.round(cz[:, 1] / args.dx - 0.5).astype(int) - lo[1]
    kk = np.round(cz[:, 2] / args.dx - 0.5).astype(int) - lo[2]
    smap = np.zeros((hi[1] - lo[1], hi[2] - lo[2]))
    np.add.at(smap, (jj, kk), -dCdE * args.E)
    g = ax[2].imshow(smap, origin="lower", cmap="inferno",
                     extent=(lo[2] * mm, hi[2] * mm, lo[1] * mm, hi[1] * mm))
    ax[2].set(xlabel="z, mm", ylabel="y, mm", title="-E dC/dE through the thickness\n(feax adjoint)")
    fig.colorbar(g, cax=fig.add_axes([0.92, 0.07, 0.008, 0.30]), label="J")
    fig.savefig(args.out / "flap.png", dpi=140)
    print(f"wrote {args.out / 'result.npz'}, {args.out / 'flap.vtu'}, {args.out / 'flap.png'}", flush=True)


if __name__ == "__main__":
    main()
