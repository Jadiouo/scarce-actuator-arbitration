#!/usr/bin/env python3
"""Figure of the 21 cells of the second retuning in docs/direction2-paper/paper.tex.  Reads saved results only.

Source: the `figure` array of results/direction2_rt2/report.json.
Needs matplotlib 3.7 or later (figure-level legend placed with loc="outside ...").
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs/direction2-paper/figs/rt2_cells.pdf"
BLUE, VERMILION, GRAY = "#0072B2", "#D55E00", "#777777"
CHOSEN = (0.1, 5000)  # (kappa, L) of the setting chosen by the registered rule


def main():
    rows = json.loads((ROOT / "results/direction2_rt2/report.json").read_text())["figure"]
    chosen = [r for r in rows if (r["cfg"]["kref"], r["cfg"]["L"]) == CHOSEN]
    assert len(rows) == 21 and len(chosen) == 1 and chosen[0]["adapted"]
    groups = (
        ([r for r in rows if r["adapted"] and r not in chosen],
         dict(marker="o", color=BLUE, s=22), "adapted cell: strongest gain we found"),
        ([r for r in rows if not r["adapted"]],
         dict(marker="x", color=GRAY, s=22, linewidths=1), "fixed-pool gain (no liar trained on this cell)"),
        (chosen, dict(marker="*", color=VERMILION, s=90), "chosen setting (adapted cell)"),
    )
    plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 8,
                         "ytick.labelsize": 8, "legend.fontsize": 8, "pdf.fonttype": 42, "axes.spines.top": False,
                         "axes.spines.right": False})
    fig, axs = plt.subplots(1, 2, figsize=(6.7, 2.9), sharey=True, layout="constrained")
    panels = (("mean_regret", "rise in welfare loss (honest)"), ("mean_alpha", "rise in honest suspended share"))
    for ax, (key, label) in zip(axs, panels):
        for part, style, text in groups:
            ax.scatter([r["cost"][key] for r in part], [r["max_G_AS"] for r in part], label=text, **style)
        ax.set_xlabel(label)
        ax.xaxis.set_major_locator(MaxNLocator(5))
    axs[0].set_ylabel("liar gain on selection seeds")
    handles, labels = axs[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=2, frameon=False, handletextpad=0.3)
    fig.savefig(OUT, metadata={"CreationDate": None})
    plt.close(fig)
    print("wrote", OUT.relative_to(ROOT))


if __name__ == "__main__":
    main()
