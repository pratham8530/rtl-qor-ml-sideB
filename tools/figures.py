"""Rebuild both README figures with python -m tools.figures."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from qor.metrics import load_density, design_metrics
from qor.replay import EXAMPLES

OUT = Path(__file__).resolve().parents[1] / "docs" / "figures"
INK, SUB, GRID = "#112C43", "#435A70", "#DFE7EC"
NAVY, TEAL, AMBER = "#3066AE", "#007C72", "#AC5924"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11,
                     "text.color": INK, "axes.labelcolor": SUB, "xtick.color": SUB,
                     "ytick.color": SUB, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": GRID, "axes.axisbelow": True})


def frame(ax):
    ax.grid(color=GRID, lw=.75)
    ax.tick_params(length=0, pad=6)


def density():
    rows = load_density()
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.8))
    fig.subplots_adjust(left=.075, right=.979, top=.77, bottom=.15, wspace=.2)
    for ax, (key, label, color) in zip(axes, [
        ("direct", "Before placement", NAVY),
        ("baseline", "Copy the baseline", AMBER),
        ("adjusted", "Learn the change", TEAL),
    ]):
        r2, mae = design_metrics(rows, key)
        ax.set(xlim=(0, 100), ylim=(0, 100), aspect="equal", xticks=range(0,101,20), yticks=range(0,101,20))
        frame(ax)
        ax.scatter([r["actual"] for r in rows], [r[key] for r in rows],
                   color=color, s=14, alpha=.5, edgecolors="none")
        ax.plot([0, 100], [0, 100], color=INK, lw=1.1, ls="--")
        ax.text(0, 1.17, label, transform=ax.transAxes, fontsize=14, weight="bold", color=color)
        ax.text(0, 1.055, f"R² {r2:.3f}    MAE {mae:.2f} pp", transform=ax.transAxes)
    axes[0].set_ylabel("Predicted density (%)", labelpad=7)
    fig.text(.52, .022, "Measured placement density (%)", ha="center", color=SUB)
    fig.savefig(OUT / "density.png", dpi=165, facecolor="white", bbox_inches="tight", pad_inches=.21)
    plt.close(fig)


def synthesis():
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    fig.subplots_adjust(left=.086, right=.98, bottom=.2, top=.8, wspace=.24)
    for ax, case in zip(axes, ["known", "unseen"]):
        data = json.loads((EXAMPLES / f"{case}.json").read_text())
        g = data["genus"]
        guard = g["margin_ns"] * 1000
        frame(ax)
        ax.axvspan(guard, 450, color="#E5F5F0", zorder=0)
        ax.axvline(guard, ls="--", color=TEAL, lw=1.3)
        ax.text(guard+10, .91, "Meets 100 ps margin", transform=ax.get_xaxis_transform(), color=TEAL, fontsize=10)
        ax.set(xlim=(-25, 450), xticks=[0, 100, 200, 300, 400],
               ylim=(899, 956) if case == "known" else (818, 907))
        ax.set_title(data["design"] + ("   /   known RTL" if case == "known" else "   /   unseen RTL"),
                     loc="left", pad=14, fontsize=14, weight="bold")
        for name, point in g["measured"].items():
            x, y = point["wns_ns"] * 1000, point["area_um2"]
            pick = name == g["recommended"]
            color = TEAL if pick else NAVY
            ax.scatter(x, y, color=color, marker="*" if pick else "o", s=240 if pick else 85, zorder=3)
            offset = (0 if case == "known" else -8, -25) if pick else (6, 6)
            if case == "known" and name == "g_balanced":
                offset = (-5, 7)
            alignment = "center" if case == "known" and (pick or name == "g_balanced") else ("right" if pick else "left")
            ax.annotate(f"{g['period_ns'][name]:.2f} ns" + (" · selected" if pick else ""),
                        (x, y), xytext=offset,
                        textcoords="offset points", ha=alignment,
                        fontsize=11, color=color, weight="bold" if pick else "normal")
    axes[0].set_ylabel("Measured cell area (µm²)", labelpad=10)
    fig.text(.525, .032, "Measured worst slack (ps)", ha="center", color=SUB)
    fig.savefig(OUT / "genus.png", dpi=165, facecolor="white", bbox_inches="tight", pad_inches=.21)
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    density()
    synthesis()
