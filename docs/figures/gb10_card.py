"""Card image for the GB10 article (python docs/figures/gb10_card.py 5 docs/static/img/articles/gb10_card.webp).
Article card in the style of the existing ones: large soft colour fields, heavy blur, film grain.
Palette: cream sky, champagne gold (the Spark's case), FP32 orange, FP64 blue, deep navy."""
import sys, numpy as np
from PIL import Image, ImageFilter
seed = int(sys.argv[1]) if len(sys.argv) > 1 else 3
rng = np.random.default_rng(seed)
N = 900
def hx(h): return np.array([int(h[i:i+2], 16) for i in (1, 3, 5)], float)
cream, gold, orange, blue, navy, sky = map(hx, ["#f6f1e6", "#d9b77a", "#f47230", "#257de0", "#16264f", "#cfe0f5"])
y, x = np.mgrid[0:N, 0:N] / N
img = np.zeros((N, N, 3))
# vertical base: cream/sky above, navy below, with a wavy horizon
def noise(scale, amp):
    g = rng.normal(0, 1, (scale + 3, scale + 3))
    im = Image.fromarray(((g - g.min()) / (g.max() - g.min()) * 255).astype(np.uint8)).resize((N, N), Image.BICUBIC)
    return (np.asarray(im, float) / 255 - 0.5) * 2 * amp
WX, WY = noise(4, 0.09) + noise(9, 0.03), noise(4, 0.09) + noise(9, 0.03)
hor = 0.55 + WY * 1.5 + 0.08 * np.sin(2 * np.pi * (x * 1.3 + rng.random())) + 0.05 * np.sin(2 * np.pi * (x * 3.1 + rng.random()))
t = np.clip((y - hor) / 0.35 + 0.5, 0, 1)[..., None]
top = cream * (1 - x[..., None] * 0.6) + sky * (x[..., None] * 0.6)
img = top * (1 - t) + navy * t
def blob(cx, cy, rx, ry, col, a=1.0):
    global img
    d = ((x + WX - cx) / rx) ** 2 + ((y + WY - cy) / ry) ** 2
    w = (a * np.exp(-d ** 3))[..., None]
    img = img * (1 - w) + col * w
blob(0.30, 0.62, 0.38, 0.16, blue, 0.9)                       # a wide blue field (FP64: broad, slow)
blob(0.78, 0.30, 0.22, 0.30, gold, 0.85)                      # the gold box
blob(0.62, 0.58, 0.10, 0.10, orange, 1.0)                     # the orange core (FP32)
blob(0.70, 0.48, 0.16, 0.05, orange * 0.5 + gold * 0.5, 0.6)
blob(0.15, 0.20, 0.25, 0.12, sky, 0.7)
im = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(26))
a = np.asarray(im, float)
a += rng.normal(0, 4.5, (N, N, 1))                              # grain
Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)).save(sys.argv[2] if len(sys.argv) > 2 else "card.webp", quality=88)
