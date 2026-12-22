"""The shortest working version of run.py: the XLB flow loads the FEAX flap, through two Tesseracts.

    python examples/coupling/xlb_feax_flap/couple.py            # both Tesseracts in this process
    python examples/coupling/xlb_feax_flap/couple.py --serve    # each served over HTTP, as from its container
"""
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import requests
from tesseract_core import Tesseract

HERE = Path(__file__).resolve().parent
dx, u_peak, u_lattice, rho = 1e-3, 0.1, 0.05, 1200.0     # voxel (m), inlet peak (m/s), lattice speed, kg/m^3
E, nu = 1.0e6, 0.45                                      # the flap: silicone-like rubber


def serve(name, port):
    p = subprocess.Popen(["tesseract-runtime", "serve", "--port", str(port)], cwd=HERE / name)
    while True:
        try:
            requests.get(f"http://127.0.0.1:{port}/health", timeout=1); return p
        except requests.ConnectionError:
            time.sleep(1)


procs = []
if "--serve" in sys.argv:
    procs = [serve("fluid", 8711), serve("solid", 8712)]
    fluid = Tesseract.from_url("http://127.0.0.1:8711", timeout=3600)
    solid = Tesseract.from_url("http://127.0.0.1:8712", timeout=600)
else:
    fluid = Tesseract.from_tesseract_api(HERE / "fluid" / "tesseract_api.py")
    solid = Tesseract.from_tesseract_api(HERE / "solid" / "tesseract_api.py")

try:
    # 1. the flow: time-averaged force on every flap voxel, lattice units
    flow = fluid.apply({"grid_shape": (160, 64, 64), "flap_lo": (40, 1, 20), "flap_hi": (44, 33, 44),
                        "u_max": u_lattice, "steps": 12000, "average_last": 3000})

    # 2. lattice units -> newtons, voxel for voxel
    dt = u_lattice * dx / u_peak
    F = np.asarray(flow["force"], np.float64) * rho * dx**4 / dt**2

    # 3. the structure
    voxels = np.asarray(flow["flap_voxels"])
    inputs = {"voxels": voxels, "voxel_size": dx, "youngs_modulus": np.full(len(voxels), E),
              "poisson_ratio": nu, "force": F}
    res = solid.apply(inputs)

    # 4. the compliance gradient, back through the solid Tesseract (FEAX's adjoint)
    g = solid.vector_jacobian_product(inputs, ["youngs_modulus"], ["compliance"],
                                      {"compliance": np.array(1.0)})
    dCdE = np.asarray(g["youngs_modulus"])

    print(f"Re {flow['reynolds']:.1f}; force on the flap {F.sum(0)} N")
    print(f"top deflection {np.asarray(res['top_deflection']) * 1e3} mm, "
          f"compliance {float(res['compliance']):.4e} J")
    print(f"sum dC/dE {dCdE.sum():.4e} (= -C/E: {-float(res['compliance']) / E:.4e})")
finally:
    for p in procs:
        p.terminate()
