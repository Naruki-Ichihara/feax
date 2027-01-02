"""Line illustration for the GB10 article: a small desktop box and a laptop,
drawn only with sets of thin lines. The box (a desktop AI machine) and the laptop (an AI PC):
hatching for the bodies, short diagonals for shadows, a few lines in FP64 blue and FP32 orange. Writes SVG (and a PNG preview)."""
import sys
import numpy as np

rng = np.random.default_rng(2)
W, H, Y0 = 960, 360, 80
GRAY = "#6b6b6b"
lines = []  # (pts Nx2, color, width, opacity)


def hexmix(a, b, t):
    a = np.array([int(a[i:i + 2], 16) for i in (1, 3, 5)]); b = np.array([int(b[i:i + 2], 16) for i in (1, 3, 5)])
    return "#%02x%02x%02x" % tuple((a * (1 - t) + b * t).round().astype(int))


def L(pts, color=GRAY, width=1.0, op=1.0):
    lines.append((np.asarray(pts, float), color, width, op))


def clip_h(y, x0, x1):
    return [(x0, y), (x1, y)]


GROUND = 330

# ---- the box ---------------------------------------------------------------------------------
bx0, bx1, bh = 70, 300, 76
top = GROUND - bh
L([(bx0, top), (bx1, top), (bx1, GROUND), (bx0, GROUND), (bx0, top)], width=1.4)
for y in np.arange(top + 6, GROUND - 2, 6):                      # body: fine horizontal hatching
    L(clip_h(y, bx0 + 3, bx1 - 3), width=0.7, op=0.55)
for y in np.arange(top + 14, GROUND - 12, 8):                    # grille: short heavier strokes
    L(clip_h(y, bx0 + 20, bx1 - 56), width=1.3)
L([(bx1 - 30, top + bh / 2), (bx1 - 18, top + bh / 2)], color="#f47230", width=3.0)  # the light
for k, x in enumerate(np.arange(bx0 - 70, bx1 - 20, 7)):         # shadow: short diagonals, thinning
    t = (x - (bx0 - 70)) / (bx1 - bx0 + 50)
    L([(x, GROUND + 14), (x + 10, GROUND + 3)], width=0.8, op=0.15 + 0.5 * t)

# ---- the laptop: an open lid seen from the front, the deck below it ---------------------------
lx0, lx1 = 500, 860                         # deck width
deck_t, deck_b = GROUND - 16, GROUND
sx0, sx1, s_top, s_bot = 530, 830, GROUND - 228, GROUND - 20   # lid
L([(sx0, s_bot), (sx0, s_top), (sx1, s_top), (sx1, s_bot)], width=1.4)
ix0, ix1, it, ib = sx0 + 12, sx1 - 12, s_top + 12, s_bot - 10  # the display inside the bezel
L([(ix0, it), (ix1, it), (ix1, ib), (ix0, ib), (ix0, it)], width=0.9, op=0.8)
for yy in np.arange(it + 5, ib - 1, 5):                           # the display: fine hatching
    L([(ix0 + 3, yy), (ix1 - 3, yy)], width=0.6, op=0.35)
for yy in np.arange(s_top + 4, it - 1, 4):                        # bezel, top
    L([(sx0 + 3, yy), (sx1 - 3, yy)], width=0.6, op=0.5)
# on the display: lines of text and code, a few in the two precisions' colours
y = it + 17.5
k = 0
while y < ib - 8:
    ind = [0, 16, 16, 32, 16, 0][k % 6]
    ln = rng.uniform(0.35, 0.9) * (ix1 - ix0 - 40 - ind)
    c = "#257de0" if k % 7 == 3 else ("#f47230" if k % 7 == 5 else GRAY)
    L([(ix0 + 18 + ind, y), (ix0 + 18 + ind + ln, y)], color=c, width=1.6, op=1.0)
    y += 15; k += 1
# the deck: a thin slab, wider than the lid, hatched, with a notch for the hinge
L([(lx0, deck_t), (lx1, deck_t), (lx1 - 6, deck_b), (lx0 + 6, deck_b), (lx0, deck_t)], width=1.4)
for yy in np.arange(deck_t + 4, deck_b - 1, 4): L([(lx0 + 5, yy), (lx1 - 5, yy)], width=0.6, op=0.5)
L([(sx0, s_bot), (sx0 + 10, deck_t), (sx1 - 10, deck_t), (sx1, s_bot)], width=1.0, op=0.8)   # hinge
L([(655, deck_t + 1), (705, deck_t + 1)], width=1.2)                                       # lip notch
for x in np.arange(lx0 - 60, lx1 - 20, 7):                       # shadow
    t = (x - (lx0 - 60)) / (lx1 - lx0 + 40)
    L([(x, GROUND + 14), (x + 10, GROUND + 3)], width=0.8, op=0.15 + 0.5 * t)

# ground line, fading out at both ends
for x in np.arange(20, W - 20, 10):
    f = min(1, (x - 20) / 120, (W - 20 - x) / 120)
    L([(x, GROUND), (x + 10, GROUND)], width=0.8, op=0.35 * f)

# ---- write -------------------------------------------------------------------------------------
def svg(path):
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="-50 {Y0} {W} {H - Y0}" width="{W}" height="{H - Y0}" role="img" '
           'aria-label="A small desktop computer and an open laptop side by side, drawn in thin lines" '
           'fill="none" stroke-linecap="round" stroke-linejoin="round">']
    for p, c, wd, op in lines:
        d = " ".join(f"{x:.1f},{y:.1f}" for x, y in p)
        out.append(f'<polyline points="{d}" stroke="{c}" stroke-width="{wd}"' + (f' stroke-opacity="{op:.2f}"' if op < 1 else "") + "/>")
    out.append("</svg>")
    open(path, "w").write("\n".join(out))


def png(path):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig = plt.figure(figsize=(W / 100, (H - Y0) / 100), dpi=150); ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(-50, W - 50); ax.set_ylim(H, Y0); ax.axis("off"); fig.patch.set_facecolor("#faf9f5")
    for p, c, wd, op in lines:
        ax.plot(p[:, 0], p[:, 1], color=c, lw=wd * 0.75 * 1.5, alpha=op, solid_capstyle="round")
    fig.savefig(path)


if __name__ == "__main__":
    svg(sys.argv[1] if len(sys.argv) > 1 else "lineart.svg")
    png(sys.argv[2] if len(sys.argv) > 2 else "lineart.png")
    print(len(lines), "strokes")
