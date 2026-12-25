"""Shared style for FEAX documentation figures.

    from docs_plot import use_style, panel_label, NPG, npg_cmap
    use_style()
    fig, (a, b) = plt.subplots(1, 2)
    panel_label(a, "a"); panel_label(b, "b")
    fig.savefig("figure.png")          # transparent, tight

Rules: Arial text and LaTeX-style math; no titles (the caption goes under the
figure in the page); panels labelled a, b at the top-left; transparent
background; no frames beyond the needed axes; inward ticks; NPG colours.
"""
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

NPG = {
    "red": "#E64B35", "cyan": "#4DBBD5", "green": "#00A087", "navy": "#3C5488",
    "salmon": "#F39B7F", "lavender": "#8491B4", "mint": "#91D1C2",
    "darkred": "#DC0000", "brown": "#7E6148", "tan": "#B09C85",
}


def npg_cmap(color="navy", name=None):
    """Sequential map from near-white to one NPG colour (magnitude)."""
    return LinearSegmentedColormap.from_list(name or f"npg_{color}", ["#F7F7F7", NPG[color]])


def npg_diverging(name="npg_div"):
    """Diverging map, NPG navy - light grey - NPG red (polarity)."""
    return LinearSegmentedColormap.from_list(name, [NPG["navy"], "#EDEDED", NPG["red"]])


_FONT_DIRS = ("/usr/share/fonts", "/usr/local/share/fonts", str(Path.home() / ".fonts"),
              "/Library/Fonts", "/System/Library/Fonts/Supplemental", "C:/Windows/Fonts")


def _register_arial():
    """Make Arial, or Liberation Sans (metric-compatible) where Arial is not
    installed, known to matplotlib even if its font cache missed it."""
    from matplotlib import font_manager as fm
    names = {f.name for f in fm.fontManager.ttflist}
    if "Arial" in names or "Liberation Sans" in names:
        return
    for d in _FONT_DIRS:
        for f in Path(d).rglob("*.ttf") if Path(d).is_dir() else ():
            if f.name.lower().startswith(("arial", "liberationsans")):
                fm.fontManager.addfont(str(f))


def use_style():
    """Register Arial and the NPG colormaps and apply feax_docs.mplstyle."""
    _register_arial()
    for cmap in (npg_cmap("navy", "npg_blue"), npg_cmap("red", "npg_red"), npg_diverging()):
        if cmap.name not in mpl.colormaps:
            mpl.colormaps.register(cmap)
    plt.style.use(Path(__file__).with_name("feax_docs.mplstyle"))


def panel_label(ax, letter, dx=-0.12, dy=1.02):
    """Bold lowercase panel label at the top-left of an axes."""
    ax.text(dx, dy, letter, transform=ax.transAxes, fontsize=13, fontweight="bold",
            va="bottom", ha="left")


def clean_colorbar(cb):
    """A colorbar without its outline, with inward ticks."""
    cb.outline.set_visible(False)
    cb.ax.tick_params(direction="in", length=3)
    return cb
