"""Shared journal style for the notebook's drawn figures.

Usage (from any script in this folder):

    from nbstyle import plt, np, new_figure, panel, save, C
    fig, axes = new_figure(1, 3, height=3.2)
    panel(axes[0], "a", "Title", "one-line grey description")
    ...
    save(fig, "linear-regression-residuals")   # -> assets/img/notebook/linear-regression-residuals.png

Style: Liberation Sans, black text, thin black axes, bold panel letters with a short title and a grey
description, colour only for data. 10 in wide, 300 dpi, white background.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.font_manager as fm  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]  # site repo root
OUT = ROOT / "assets" / "img" / "notebook"
DATA = Path(__file__).resolve().parent / "data"  # cached datasets (gitignored if large)

for d in [Path.home() / ".local/share/fonts/liberation"]:
    for f in d.glob("Liberation*.ttf"):
        fm.fontManager.addfont(str(f))

GREY = "#555555"
LIGHT = "#bbbbbb"
# Data colours: colour-blind-safe (Okabe-Ito), used only for data marks.
C = {
    "blue": "#0072B2",
    "orange": "#E69F00",
    "green": "#009E73",
    "red": "#D55E00",
    "purple": "#CC79A7",
    "sky": "#56B4E9",
    "yellow": "#F0E442",
    "black": "#000000",
}
CYCLE = [C["blue"], C["orange"], C["green"], C["red"], C["purple"], C["sky"]]

plt.rcParams.update(
    {
        "font.family": ["Liberation Sans", "DejaVu Sans"],
        "font.size": 9,
        "axes.titlesize": 9,
        "axes.labelsize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
        "legend.frameon": False,
        "text.color": "black",
        "axes.labelcolor": "black",
        "axes.edgecolor": "black",
        "axes.linewidth": 0.7,
        "xtick.color": "black",
        "ytick.color": "black",
        "xtick.major.width": 0.7,
        "ytick.major.width": 0.7,
        "xtick.major.size": 3,
        "ytick.major.size": 3,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.prop_cycle": matplotlib.cycler(color=CYCLE),
        "lines.linewidth": 1.4,
        "lines.markersize": 4,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "mathtext.fontset": "custom",
        "mathtext.rm": "Liberation Sans",
        "mathtext.it": "Liberation Sans:italic",
        "mathtext.bf": "Liberation Sans:bold",
    }
)


def new_figure(nrows=1, ncols=1, height=3.2, width=10.0, **kw):
    """Figure 10 in wide. Leaves room at the top of every panel for the letter/title/description."""
    kw.setdefault("squeeze", False)
    fig, axes = plt.subplots(nrows, ncols, figsize=(width, height), **kw)
    fig.subplots_adjust(top=0.80 if nrows == 1 else 0.88, wspace=0.35, hspace=0.75)
    return fig, (axes.ravel() if axes.size > 1 else axes[0, 0])


def panel(ax, letter, title, desc=None, x=0.0, pad=6):
    """Bold panel letter + bold short title, grey one-line description underneath, all above the axes.

    Positions are in points from the top-left corner of the axes, so they look the same for any panel size.
    `x` is in axes fractions (use a small negative value to align with the y-axis label).
    """
    from matplotlib.transforms import offset_copy

    desc_h = 11 if desc else 0
    base = offset_copy(ax.transAxes, fig=ax.figure, x=0, y=pad + desc_h, units="points")
    ax.text(x, 1, letter, transform=base, fontsize=12, fontweight="bold", va="bottom", ha="left")
    ax.text(x, 1, title, transform=offset_copy(base, fig=ax.figure, x=13, y=0, units="points"), fontsize=10,
            fontweight="bold", va="bottom", ha="left")
    if desc:
        ax.text(x, 1, desc, transform=offset_copy(ax.transAxes, fig=ax.figure, x=0, y=pad, units="points"),
                fontsize=8.5, color=GREY, va="bottom", ha="left")


def save(fig, name, dpi=300):
    """Save to assets/img/notebook/<name>.png at 300 dpi and return the path."""
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{name}.png"
    fig.savefig(path, dpi=dpi, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    try:  # shrink PNGs: most of these plots need far fewer than 16M colours
        from PIL import Image

        im = Image.open(path).convert("RGB")
        im.quantize(colors=256, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE).save(path, optimize=True)
    except Exception:
        pass
    return path
