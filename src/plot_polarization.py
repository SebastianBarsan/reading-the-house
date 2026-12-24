"""Draw the polarization charts from the tables src.polarization writes to reports/.

Run with:  python -m src.plot_polarization
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import PercentFormatter

from src.baseline import REPORTS_DIR
from src.config import FIGURES_DIR

INK, MUTED, GRID, SHADE = "#191919", "#666666", "#e4e4e4", "#f3f3f3"
BLUE, ORANGE = "#257de0", "#f47230"
DIVERGING = LinearSegmentedColormap.from_list("d", ["#ec4647", "#efefef", "#257de0"])
ELECTIONS = ["1997-06-02", "2000-11-27", "2004-06-28", "2006-01-23", "2008-10-14", "2011-05-02",
             "2015-10-19", "2019-10-21", "2021-09-20", "2025-04-28"]
CONSERVATIVE_GOVERNMENT = ("2006-02-06", "2015-11-04")
FEW_MPS = 10

PANELS = [
    ("main", "Three parties: Conservative, Liberal and NDP", BLUE),
    ("opposition", "Opposition only: the NDP against the other large opposition party", BLUE),
    ("party_pooled", "Liberal or Conservative, with the government's role balanced out", ORANGE),
]

plt.rcParams.update({"font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 10,
                     "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.edgecolor": GRID})


def plot_index() -> None:
    index = pd.read_csv(REPORTS_DIR / "polarization_index.csv", parse_dates=["start", "end"])
    index["middle"] = index["start"] + (index["end"] - index["start"]) / 2
    fig, axes = plt.subplots(len(PANELS), 1, figsize=(9, 10), sharex=True)
    for ax, (variant, title, color) in zip(axes, PANELS):
        d = index[index["variant"] == variant].sort_values("start")
        chance = d["chance"].iloc[0]
        ax.axvspan(*pd.to_datetime(CONSERVATIVE_GOVERNMENT), color=SHADE, lw=0, zorder=0)
        for day in pd.to_datetime(ELECTIONS):
            ax.axvline(day, color=GRID, lw=1, zorder=1)
        ax.axhline(chance, color=MUTED, lw=1.5, ls=(0, (4, 3)), zorder=2)
        ax.annotate(f"chance {chance:.0%}", (1, chance), xycoords=("axes fraction", "data"),
                    xytext=(-4, 4), textcoords="offset points", ha="right", color=MUTED)
        ax.fill_between(d["middle"], d["low"], d["high"], color=color, alpha=0.12, lw=0, zorder=3)
        ax.plot(d["middle"], d["index"], color=color, lw=2, zorder=4)
        few = d["fewest_mps"] < FEW_MPS
        ax.scatter(d["middle"][~few], d["index"][~few], s=55, color=color, edgecolor="white",
                   lw=1.5, zorder=5)
        ax.scatter(d["middle"][few], d["index"][few], s=45, color="white", edgecolor=color,
                   lw=2, zorder=5)
        for row, align in ((d.iloc[0], "right"), (d.iloc[-1], "left")):
            ax.annotate(f"{row['index']:.0%}", (row["middle"], row["index"]),
                        xytext=(-9 if align == "right" else 9, 0), textcoords="offset points",
                        ha=align, va="center", fontweight="bold")
        ax.set_title(title, loc="left", fontsize=11, fontweight="bold", color=INK)
        ax.set_ylim(chance - 0.06, max(0.9, d["high"].max() + 0.03))
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.set_xlim(pd.Timestamp("1993-06-01"), pd.Timestamp("2027-06-01"))
        ax.tick_params(length=0)
        ax.spines[["top", "right", "left"]].set_visible(False)
    axes[0].annotate("Conservative government", (pd.Timestamp("2010-12-20"), 0.97),
                     xycoords=("data", "axes fraction"), ha="center", va="top", color=MUTED)
    axes[-1].xaxis.set_major_locator(mdates.YearLocator(5))
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    fig.suptitle("How often a model names the right party, by parliamentary session",
                 x=0.012, ha="left", fontsize=14, fontweight="bold")
    fig.text(0.012, 0.012, "Average share of each party's speeches recognized, on MPs the model "
             "has not seen. Bands: 95%, resampling MPs. Vertical lines: elections.\nHollow points: "
             f"a party had fewer than {FEW_MPS} MPs. 40-1 (two weeks) left out. "
             "Data: openparliament.ca.", color=MUTED, fontsize=9)
    fig.tight_layout(rect=(0, 0.045, 1, 0.985), h_pad=1.8)
    fig.savefig(FIGURES_DIR / "polarization_index.png", dpi=160)


def plot_transfer() -> None:
    pair = pd.read_csv(REPORTS_DIR / "polarization_transfer.csv")
    grid = pair.pivot(index="trained_on", columns="tested_on", values="accuracy")
    fig, ax = plt.subplots(figsize=(9, 8.4))
    image = ax.pcolormesh(grid.to_numpy(), cmap=DIVERGING, vmin=0.15, vmax=0.85,
                          edgecolor="white", lw=1.5)
    ticks = [i + 0.5 for i in range(len(grid))]
    ax.set_xticks(ticks, grid.columns, rotation=90)
    ax.set_yticks(ticks, grid.index)
    ax.invert_yaxis()
    ax.set_aspect("equal")
    ax.tick_params(length=0)
    ax.spines[:].set_visible(False)
    ax.set_xlabel("Tested on session")
    ax.set_ylabel("Trained on session")
    changes = [list(grid.index).index(s) for s in ("39-1", "42-1")]
    for c in changes:
        ax.axhline(c, color=INK, lw=1.5)
        ax.axvline(c, color=INK, lw=1.5)
    edges = [0, *changes, len(grid)]
    for i, name in enumerate(("Liberal gov.", "Conservative gov.", "Liberal gov.")):
        ax.text((edges[i] + edges[i + 1]) / 2, -0.25, name, ha="center", color=MUTED)
        for j in range(3):  # one average per block
            rows, cols = slice(edges[i], edges[i + 1]), slice(edges[j], edges[j + 1])
            ax.text((edges[j] + edges[j + 1]) / 2, (edges[i] + edges[i + 1]) / 2,
                    f"{grid.iloc[rows, cols].to_numpy().mean():.0%}", ha="center", va="center",
                    fontsize=15, fontweight="bold")
    bar = fig.colorbar(image, ax=ax, shrink=0.6, format=PercentFormatter(1, decimals=0))
    bar.outline.set_visible(False)
    bar.ax.tick_params(length=0)
    bar.set_label("Accuracy (50% is chance)")
    fig.suptitle("Trained under one government, the model gets the parties backwards\n"
                 "under the other", x=0.012, ha="left", fontsize=14, fontweight="bold")
    fig.text(0.012, 0.012, "Liberal or Conservative, on MPs the model has not seen. Large numbers: "
             "average of each block. Data: openparliament.ca.", color=MUTED, fontsize=9)
    fig.tight_layout(rect=(0, 0.03, 1, 0.99))
    fig.savefig(FIGURES_DIR / "government_control.png", dpi=160)


if __name__ == "__main__":
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    plot_index()
    plot_transfer()
    print(f"Wrote 2 charts to {FIGURES_DIR}")
