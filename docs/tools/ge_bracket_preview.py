"""Render saved iterations of ge_bracket_topopt.py as PNGs (isosurface of the density at 0.5).

    python docs/tools/ge_bracket_preview.py RUN_DIR OUT_DIR [--level 0] [--iters 0,5,10] [--iso 0.5]
"""
import argparse
import glob
import json
import os
import re

import numpy as onp
import pyvista as pv

pv.OFF_SCREEN = True

ap = argparse.ArgumentParser()
ap.add_argument("run")
ap.add_argument("out")
ap.add_argument("--level", type=int, default=None, help="default: the finest level present")
ap.add_argument("--iters", default=None, help="comma list; default: all saved")
ap.add_argument("--iso", type=float, default=0.5)
ap.add_argument("--size", default="1600x1000")
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)

meta = json.load(open(os.path.join(args.run, "meta.json")))
levels = {L["level"]: L for L in meta["levels"]}
lvl = args.level if args.level is not None else min(levels)
L = levels[lvl]
nx, ny, nz = L["dims"]
h = L["h"]
part = onp.load(os.path.join(args.run, f"L{lvl}_part.npy"))
files = sorted(glob.glob(os.path.join(args.run, f"L{lvl}_it*.npy")))
its = {int(re.search(r"_it(\d+)\.npy$", f).group(1)): f for f in files}
wanted = [int(x) for x in args.iters.split(",")] if args.iters else sorted(its)
W, H = (int(x) for x in args.size.split("x"))

for it in wanted:
    rho = onp.zeros(nx * ny * nz, onp.float32)
    rho[part] = onp.load(its[it]).astype(onp.float32)
    img = pv.ImageData(dimensions=(nx + 3, ny + 3, nz + 3), spacing=(h, h, h),
                       origin=tuple(onp.asarray(meta["origin"]) - h))          # one void cell of padding
    padded = onp.zeros((nx + 2, ny + 2, nz + 2), onp.float32)
    padded[1:-1, 1:-1, 1:-1] = rho.reshape(nx, ny, nz)
    img.cell_data["rho"] = padded.ravel(order="F")
    surf = img.cell_data_to_point_data().contour([args.iso], scalars="rho")
    pl = pv.Plotter(off_screen=True, window_size=(W, H))
    pl.set_background("#f2efe9")
    pl.add_mesh(surf, color="#b5b2ac", smooth_shading=True, specular=0.2)
    pl.camera_position = "iso"
    pl.camera.azimuth = 200
    pl.camera.elevation = 10
    pl.add_text(f"L{lvl} h={h} mm  it {it}  vol {float(rho[part].mean()):.3f}", position="upper_left",
                font_size=12, color="#17181b")
    fn = os.path.join(args.out, f"L{lvl}_it{it:03d}.png")
    pl.screenshot(fn)
    pl.close()
    print(fn, "tris", surf.n_cells, flush=True)
