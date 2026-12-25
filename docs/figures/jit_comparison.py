"""Figure for docs/basic/jit_transform.md.

The times are the measurement of the tutorial's own benchmark code, as published in the
earlier version of this figure (no JIT 7.06 s; compiled solve 0.53 s; first call 13.63 s of
compilation on top). Re-measure with the tutorial code and update TIMES to refresh it.

    python3 docs/figures/jit_comparison.py
"""
import sys
from pathlib import Path

import numpy as onp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from docs_plot import use_style, NPG  # noqa: E402

TIMES = dict(no_jit=7.06, compiled=0.53, compile_overhead=13.63)

use_style()
labels = ["no JIT", "JIT,\n1st call", "JIT,\n2nd call"]
run = onp.array([TIMES["no_jit"], TIMES["compiled"], TIMES["compiled"]])
comp = onp.array([0.0, TIMES["compile_overhead"], 0.0])
x = onp.arange(3)

fig, ax = plt.subplots(figsize=(4.4, 3.2))
ax.bar(x, run, width=0.6, color=NPG["navy"], label="execution")
ax.bar(x, comp, width=0.6, bottom=run, color=NPG["red"], label="compilation")
for i, t in enumerate(run + comp):
    ax.text(i, t + 0.25, f"{t:.2f} s", ha="center", va="bottom")
ax.set_xticks(x, labels)
ax.tick_params(axis="x", length=0)
ax.set_ylabel("time (s)")
ax.set_ylim(0, 16); ax.set_yticks([0, 5, 10, 15])
ax.legend(loc="upper right", handlelength=1.0)
fig.tight_layout()
fig.savefig(HERE.parent / "static/img/tutorials/jit_comparison.png")
