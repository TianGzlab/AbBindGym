"""Shared typography, category colours and figure coordinates."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
DATA = HERE / "source_data"
INK = "#222222"
MUTED = "#505458"
TEAL = "#357F75"
RUST = "#BD795F"
GRID = "#DCDDDD"
PALE = "#F4F5F5"
# Values copied from 00_unified_style_config.R, PALETTE_MODEL_TYPE.
COLORS = {"Baseline":"#A6A6A6", "Antibody-Specific":"#5FAE95", "Structure-Aware":"#D58A72",
          "Masked LM":"#8E87C6", "T5-Based":"#D97CB0", "Autoregressive":"#9DBA63", "Other":"#7A7A7A"}
SHORT = {"Antibody-Specific":"Antibody-specific", "Autoregressive":"Autoregressive",
         "Masked LM":"Masked LM", "Structure-Aware":"Structure-aware"}
CMAP = LinearSegmentedColormap.from_list("binding_rho",["#6689B0","#B0C7DD","#F2F4F2","#E8BDAC","#BD6E53"])
plt.rcParams.update({"font.family":"Arial" if any(f.name=="Arial" for f in font_manager.fontManager.ttflist) else "DejaVu Sans",
                     "font.size":8, "axes.labelsize":7.5, "axes.linewidth":.6,
                     "xtick.labelsize":7, "ytick.labelsize":7, "text.color":INK, "axes.labelcolor":INK,
                     "xtick.color":MUTED, "ytick.color":MUTED, "axes.edgecolor":"#777777",
                     "pdf.fonttype":42, "savefig.facecolor":"white"})

def table(name):
    return pd.read_csv(DATA / (name + ".tsv"), sep="\t")

def tidy(ax, axis="x"):
    for side in ("top","right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(length=2, pad=2, width=.55)
    ax.set_axisbelow(True)
    if axis:
        ax.grid(axis=axis, color=GRID, linewidth=.45)

def sign(value, decimals=3):
    return f"{value:+.{decimals}f}".replace("-", "−")

def num(value, decimals=3):
    return f"{value:.{decimals}f}".replace("-", "−")

class Panel:
    def __init__(self, fig):
        self.fig = fig

    def text(self, x, y, label, size=7.4, color=INK, **options):
        options.setdefault("va", "center")
        return self.fig.text(x, y, label, fontsize=size, color=color, **options)

    def line(self, x0, y0, x1, y1, color=GRID, lw=.6):
        self.fig.add_artist(Line2D([x0,x1], [y0,y1], lw=lw, color=color, transform=self.fig.transFigure))

    def rect(self, x, y, w, h, color):
        self.fig.add_artist(Rectangle((x,y), w, h, linewidth=0, facecolor=color,
                                     transform=self.fig.transFigure, zorder=-1))

    def ax(self, x, y, w, h):
        return self.fig.add_axes([x,y,w,h])
