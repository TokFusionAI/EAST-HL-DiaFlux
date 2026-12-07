"""Paper figure styling aligned with iopart layout and Nuclear Fusion conventions."""

import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt

TEXTWIDTH = 6.162  # iopart text width in inches

INK = "black"
MUTED = "dimgray"
GRID = "gainsboro"
SURFACE = "white"

SERIES = {
    "blue": "royalblue",
    "red": "crimson",
}

MODE_STYLE = {
    "H": {"color": SERIES["red"], "marker": "o", "label": "H-mode"},
    "L": {"color": SERIES["blue"], "marker": "^", "label": "L-mode"},
}


def article_width(frac):
    """Return figure width in inches corresponding to `frac * \\textwidth`."""
    return TEXTWIDTH * frac


def resolve_sans_font():
    """Pick the first installed sans-serif font matching Arial metrics."""
    available = {f.name for f in fm.fontManager.ttflist}
    for candidate in ("Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"):
        if candidate in available:
            return candidate
    return "DejaVu Sans"


def use_paper():
    """Apply publication figure rcParams matching the paper typography."""
    sans = resolve_sans_font()
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": [sans, "Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
        "font.style": "normal",
        "font.weight": "normal",
        "mathtext.fontset": "custom",
        "mathtext.default": "it",
        "mathtext.rm": sans,
        "mathtext.it": f"{sans}:italic",
        "mathtext.bf": f"{sans}:bold",
        "mathtext.sf": sans,
        "mathtext.cal": sans,
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 11,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "legend.fontsize": 9,
        "figure.titlesize": 11,
        "axes.edgecolor": INK,
        "axes.linewidth": 0.9,
        "axes.spines.top": True,
        "axes.spines.right": True,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.color": INK,
        "ytick.color": INK,
        "xtick.major.size": 3.2,
        "ytick.major.size": 3.2,
        "xtick.minor.size": 1.8,
        "ytick.minor.size": 1.8,
        "xtick.major.width": 0.9,
        "ytick.major.width": 0.9,
        "xtick.minor.width": 0.6,
        "ytick.minor.width": 0.6,
        "axes.labelcolor": INK,
        "text.color": INK,
        "axes.grid": False,
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "legend.frameon": True,
        "legend.framealpha": 1.0,
        "legend.edgecolor": INK,
        "legend.fancybox": False,
        "legend.borderpad": 0.45,
        "legend.handlelength": 1.4,
        "legend.labelspacing": 0.4,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "axes.unicode_minus": True,
        "lines.markersize": 3.2,
        "lines.linewidth": 1.0,
    })


def grid(ax, axis="both"):
    """Draw a subtle background grid behind plotted elements."""
    ax.grid(True, axis=axis, color=GRID, linewidth=0.4, alpha=0.6, linestyle="-")
    ax.set_axisbelow(True)


def panel_label_paper(ax, letter, dx=-0.02, dy=1.02):
    """Add bold panel label (a)/(b)/(c) at the upper-left corner of an axis."""
    ax.text(
        dx,
        dy,
        f"({letter})",
        transform=ax.transAxes,
        fontsize=12,
        fontweight="bold",
        va="bottom",
        ha="right",
        color=INK,
    )


def annotation_box(
    ax,
    text,
    loc="lower right",
    fontsize=6.5,
    linespacing=1.4,
    bbox_pad=2.4,
    **kwargs,
):
    """Place a white-backed statistics annotation box inside an axis."""
    pos = {
        "lower right": (0.97, 0.05, "right", "bottom"),
        "upper right": (0.97, 0.95, "right", "top"),
        "upper left": (0.05, 0.95, "left", "top"),
        "lower left": (0.05, 0.05, "left", "bottom"),
    }.get(loc, loc)
    x, y, ha, va = pos
    ax.text(
        x,
        y,
        text,
        transform=ax.transAxes,
        ha=ha,
        va=va,
        fontsize=fontsize,
        linespacing=linespacing,
        color=INK,
        bbox=dict(
            facecolor="white",
            edgecolor=GRID,
            linewidth=0.5,
            alpha=0.92,
            pad=bbox_pad,
        ),
        **kwargs,
    )


def save_paper_figure(
    fig, out_dir, name, dpi=600, formats=("pdf",), **kwargs
):
    """Save a publication figure at exact design width without bbox cropping."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = out_dir / name
    saved = []
    for ext in formats:
        kw = dict(kwargs)
        if ext == "tiff":
            kw["pil_kwargs"] = {"compression": "tiff_lzw"}
        path = f"{os.fspath(stem)}.{ext}"
        fig.savefig(path, dpi=dpi, format=ext, **kw)
        saved.append(path)
    plt.close(fig)
    return saved
