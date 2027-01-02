"""Scroll morph for the GB10 article's opening figure: one chip turns into the desktop box and
the laptop built around it (gb10_lineart.py). Both scenes are cut into straight segments, paired in
reading order, padded to the same count, and written as JSON for src/components/GB10Art.

    python docs/figures/gb10_art.py [preview.png]
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import gb10_lineart as A  # noqa: E402  (builds scene A on import)

GRAY, BLUE, ORANGE = A.GRAY, "#257de0", "#f47230"
rng = np.random.default_rng(7)
chip = []


def L(pts, color=GRAY, width=1.0, op=1.0):
    chip.append((np.asarray(pts, float), color, width, op))


def rrect(x0, y0, x1, y1, r, n=5):
    """Rounded rectangle as a closed polyline."""
    pts = []
    for cx, cy, a0 in ((x1 - r, y0 + r, -90), (x1 - r, y1 - r, 0), (x0 + r, y1 - r, 90), (x0 + r, y0 + r, 180)):
        for a in np.radians(np.linspace(a0, a0 + 90, n)):
            pts.append((cx + r * np.cos(a), cy + r * np.sin(a)))
    return pts + pts[:1]


# ---- scene B: one chip, drawn in the same line work --------------------------------------------
CX, CY, S = 430, 218, 250            # centre and size of the package
x0, y0, x1, y1 = CX - S / 2, CY - S / 2, CX + S / 2, CY + S / 2
L(rrect(x0, y0, x1, y1, 10), width=1.6)                             # package
L(rrect(x0 + 9, y0 + 9, x1 - 9, y1 - 9, 6), width=0.9, op=0.7)      # lid edge
for yy in np.arange(y0 + 13, y1 - 11, 5):                           # substrate: fine hatching
    L([(x0 + 13, yy), (x1 - 13, yy)], width=0.6, op=0.3)
# passives along the edges: short heavy strokes, in rows with gaps
for side in range(4):
    n = 15
    for k in range(n):
        if k in (4, 10): continue
        t = 0.14 + 0.72 * k / (n - 1)
        if side == 0: a, b = (x0 + S * t - 3, y0 + 22), (x0 + S * t + 3, y0 + 22)
        if side == 1: a, b = (x0 + S * t - 3, y1 - 22), (x0 + S * t + 3, y1 - 22)
        if side == 2: a, b = (x0 + 22, y0 + S * t - 3), (x0 + 22, y0 + S * t + 3)
        if side == 3: a, b = (x1 - 22, y0 + S * t - 3), (x1 - 22, y0 + S * t + 3)
        L([a, b], width=2.2)
# the die: an outline, then hatching coloured across it from FP64 blue to FP32 orange
dx0, dy0, dx1, dy1 = CX - 72, CY - 82, CX + 72, CY + 82
L([(dx0, dy0), (dx1, dy0), (dx1, dy1), (dx0, dy1), (dx0, dy0)], width=1.5)
def dcol(x): return A.hexmix(BLUE, ORANGE, np.clip((x - dx0) / (dx1 - dx0), 0, 1))
for yy in np.arange(dy0 + 4, dy1 - 1, 4):                           # die hatching, in short pieces
    xs = np.linspace(dx0 + 3, dx1 - 3, 7)
    for a, b in zip(xs[:-1], xs[1:]):
        L([(a, yy), (b, yy)], color=dcol((a + b) / 2), width=0.7, op=0.55)
# blocks on the die: a grid of compute units and a band across the middle
for i in range(4):
    for j in range(3):
        bx, by = dx0 + 10 + i * 32, dy0 + 10 + j * 22
        L([(bx, by), (bx + 26, by), (bx + 26, by + 16), (bx, by + 16), (bx, by)], color=dcol(bx + 13), width=1.0)
for i in range(4):
    for j in range(2):
        bx, by = dx0 + 10 + i * 32, dy1 - 52 + j * 22
        L([(bx, by), (bx + 26, by), (bx + 26, by + 16), (bx, by + 16), (bx, by)], color=dcol(bx + 13), width=1.0)
L([(dx0 + 10, CY - 6), (dx1 - 10, CY - 6)], color=GRAY, width=1.2)
L([(dx0 + 10, CY + 2), (dx1 - 10, CY + 2)], color=GRAY, width=1.2)
# shadow under the package, as in scene A
for x in np.arange(x0 - 50, x1 - 10, 7):
    t = (x - (x0 - 50)) / (S + 40)
    L([(x, y1 + 16), (x + 10, y1 + 5)], width=0.8, op=0.15 + 0.5 * t)


# ---- segments, paired ---------------------------------------------------------------------------
def segments(strokes):
    out = []
    for p, c, w, o in strokes:
        for a, b in zip(p[:-1], p[1:]):
            out.append([float(a[0]), float(a[1]), float(b[0]), float(b[1]), c, w, o])
    return out


def order(segs):
    # reading order: by row, then by column, so hatching flows into hatching
    return sorted(segs, key=lambda s: (round((s[1] + s[3]) / 2 / 12), (s[0] + s[2]) / 2))


a, b = order(segments(chip)), order(segments(A.lines))   # start: the chip; end: the machines
def pad(segs, n, other):
    # extra segments start (or end) as a point on a partner, invisible
    while len(segs) < n:
        s = other[len(segs)]; mx, my = (s[0] + s[2]) / 2, (s[1] + s[3]) / 2
        segs.append([mx, my, mx, my, s[4], s[5], 0.0])
    return segs
n = max(len(a), len(b))
# interleave padding evenly instead of at the end: resample the shorter list's indices
def spread(segs, n):
    if len(segs) == n: return segs
    idx = np.floor(np.linspace(0, len(segs), n, endpoint=False)).astype(int)
    out, seen = [], set()
    for i in idx:
        s = segs[i]
        if i in seen:
            mx, my = (s[0] + s[2]) / 2, (s[1] + s[3]) / 2
            out.append([mx, my, mx, my, s[4], s[5], 0.0])
        else:
            out.append(s); seen.add(i)
    return out
a, b = spread(a, n), spread(b, n)
r = lambda v: round(v, 1)
data = {"viewBox": [-50, A.Y0, A.W, A.H - A.Y0],
        "a": [[r(s[0]), r(s[1]), r(s[2]), r(s[3]), s[4], s[5], round(s[6], 2)] for s in a],
        "b": [[r(s[0]), r(s[1]), r(s[2]), r(s[3]), s[4], s[5], round(s[6], 2)] for s in b]}
out = HERE.parent / "src/components/GB10Art/segments.json"
out.parent.mkdir(exist_ok=True)
out.write_text(json.dumps(data, separators=(",", ":")))
print(n, "segments ->", out)

if len(sys.argv) > 1:   # preview: start, middle, end
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    vb = data["viewBox"]
    fig, axs = plt.subplots(3, 1, figsize=(vb[2] / 100, 3 * vb[3] / 100), dpi=110)
    for ax, t in zip(axs, (0, 0.5, 1)):
        ax.set_xlim(vb[0], vb[0] + vb[2]); ax.set_ylim(vb[1] + vb[3], vb[1]); ax.axis("off")
        e = t * t * (3 - 2 * t)
        for s, q in zip(data["a"], data["b"]):
            xy = [s[k] * (1 - e) + q[k] * e for k in range(4)]
            c = s[4] if e < 0.5 else q[4]; o = s[6] * (1 - e) + q[6] * e
            ax.plot([xy[0], xy[2]], [xy[1], xy[3]], color=c, lw=(s[5] * (1 - e) + q[5] * e) * 1.1, alpha=o, solid_capstyle="round")
    fig.patch.set_facecolor("#faf9f5"); fig.savefig(sys.argv[1])
