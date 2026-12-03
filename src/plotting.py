"""One consistent matplotlib look for every chart in the project."""

import matplotlib.pyplot as plt

# Categorical colors, always used in this order (colorblind-checked as an ordered set)
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = (
    "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
SERIES = [BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED]

INK, INK_2 = "#191919", "#666666"        # primary and secondary text
GRID, AXIS, NEUTRAL = "#e7e7e7", "#c2c2c2", "#9a9a9a"


def use_style():
    plt.rcParams.update({
        "figure.dpi": 110,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "font.family": "sans-serif",
        "font.sans-serif": ["system-ui", "-apple-system", "Helvetica Neue", "Arial", "DejaVu Sans"],
        "font.size": 10,
        "text.color": INK,
        "axes.labelcolor": INK_2,
        "axes.titlesize": 12,
        "axes.titlelocation": "left",
        "axes.titlecolor": INK,
        "axes.edgecolor": AXIS,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "xtick.color": INK_2,
        "ytick.color": INK_2,
        "lines.linewidth": 2,
        "lines.markersize": 7,
        "legend.frameon": False,
        "axes.prop_cycle": plt.cycler(color=SERIES),
    })


def bar_labels(ax, bars, fmt="{:.1%}", pad=3):
    """Write each bar's value just past its end, in text ink (not the bar color)."""
    horizontal = bars.orientation == "horizontal" if hasattr(bars, "orientation") else False
    for b in bars:
        if horizontal:
            v = b.get_width()
            ax.annotate(fmt.format(v), (v, b.get_y() + b.get_height() / 2), xytext=(pad if v >= 0 else -pad, 0),
                        textcoords="offset points", va="center", ha="left" if v >= 0 else "right",
                        color=INK, fontsize=9)
        else:
            v = b.get_height()
            ax.annotate(fmt.format(v), (b.get_x() + b.get_width() / 2, v), xytext=(0, pad),
                        textcoords="offset points", ha="center", va="bottom", color=INK, fontsize=9)
