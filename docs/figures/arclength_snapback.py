"""Figure for docs/advanced/arc_length.md: runs examples/advance/arclength_snapback.py
(16 HEX8 cells, seconds on a CPU) and plots its path in the docs style.

    JAX_PLATFORMS=cpu PYTHONPATH=. python3 docs/figures/arclength_snapback.py
"""
import runpy
import sys
from pathlib import Path

import numpy as onp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
from docs_plot import use_style, NPG  # noqa: E402

r = runpy.run_path(str(ROOT / "examples/advance/arclength_snapback.py"), run_name="__main__")
lam, e_soft, ls = r["lam"], r["e_soft"], onp.array(r["load_steps"])
exact_lam, soft_stress, E0 = r["exact_lam"], r["soft_stress"], r["E0"]

use_style()
e = onp.linspace(0.0, 8.0 * E0, 2000)
fig, ax = plt.subplots(figsize=(4.6, 3.2))
ax.plot(exact_lam(e), soft_stress(e), color="k", lw=1.2, label="exact path")
ax.plot(lam, soft_stress(e_soft), "o", ms=3.5, color=NPG["red"], mec="none", label="arc-length")
ax.plot(ls[:, 0], soft_stress(ls[:, 1]), "x", ms=6, mew=1.4, color=NPG["navy"],
        label="displacement control")
ax.set_xlabel(r"end displacement $\lambda$")
ax.set_ylabel(r"force $s(e)$")
ax.set_xlim(0, 0.053); ax.set_ylim(0, 0.042)
ax.legend(loc="upper left", handlelength=1.4, borderaxespad=0.2)
fig.tight_layout()
fig.savefig(ROOT / "docs/static/img/tutorials/arclength_snapback.png")
