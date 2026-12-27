#!/usr/bin/env python3
"""Main result figure of docs/direction2-paper/paper.tex.  Reads saved results only; no simulation.

(a), (b): the 64 confirmation seeds (results/direction2/holdout/result.json).
(c): mean report minus true urgency by true urgency; learned and handwritten from the validation behaviour summary
(results/direction2/postmain_behavior.json), the fixed curve from results/d2_handwritten_gap_check.json.
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs/direction2-paper/figs/main_result.pdf"
BLUE, VERMILION, GREEN = "#0072B2", "#D55E00", "#009E73"


def read(p):
    return json.loads((ROOT / p).read_text())


def main():
    hold = read("results/direction2/holdout/result.json")
    beh = read("results/direction2/postmain_behavior.json")["rows"]
    gap = read("results/d2_handwritten_gap_check.json")
    plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 8,
                         "ytick.labelsize": 8, "legend.fontsize": 8, "pdf.fonttype": 42, "axes.spines.top": False,
                         "axes.spines.right": False})
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(6.7, 2.55), gridspec_kw=dict(width_ratios=[1, 1, 1.45]),
                                  layout="constrained")

    hw = hold["G_HW"]
    a.errorbar([0], [hw["mean"]], yerr=[hw["half"]], fmt="s", color=VERMILION, capsize=3, ms=5)
    for i, r in enumerate(hold["runs"]):
        g = r["G"]
        a.errorbar([i + 1], [g["mean"]], yerr=[g["half"]], fmt="o", color=BLUE, capsize=3, ms=5)
    ticks = ["hand-\nwritten", "run\n0", "run\n1", "run\n2"]
    a.set_xticks(range(4), ticks)
    a.set_xlim(-0.6, 3.6)
    a.set_ylim(0, 0.04)
    a.set_ylabel("gain over honesty per round")
    a.set_title("(a) Gain $G$")

    rng = np.random.default_rng(0)
    base = np.array(hold["G_HW_per_seed"])
    for i, r in enumerate(hold["runs"]):
        d = np.array(r["G_per_seed"]) - base
        assert abs(d.mean() - r["D"]["mean"]) < 1e-12 and len(d) == 64
        b.plot(i + rng.uniform(-0.22, 0.02, len(d)), d, "o", ms=2.2, mfc="none", mec=BLUE, mew=0.5, alpha=0.8)
        b.errorbar([i + 0.24], [r["D"]["mean"]], yerr=[r["D"]["half"]], fmt="D", color="black", capsize=3, ms=3.5)
    b.axhline(0, color="black", lw=0.8)
    b.axhline(hold["delta"], color="black", lw=0.8, ls=":")
    b.set_xticks(range(3), ["run\n0", "run\n1", "run\n2"])
    b.set_xlim(-0.5, 2.5)
    b.set_ylabel("learned minus handwritten")
    b.set_title("(b) Per-seed advantage $D$")

    x = np.arange(10) / 10 + 0.05
    curve = lambda name: [next(r for r in beh if r["policy"] == name and r["group"] == f"u_bin_{k}")["mean_delta"]
                          for k in range(10)]
    c.plot(x, curve("run0"), "-o", color=BLUE, ms=4, label="learned (run 0)")
    c.plot(x, gap["means_run0"]["offset_by_urgency_bin"]["static"], "-.^", color=GREEN, ms=4, mfc="white",
           label="fixed curve from run 0")
    c.plot(x, curve("dz=0.3"), "--s", color=VERMILION, ms=4, label="handwritten shift")
    c.axhline(0, color="black", lw=0.8)
    c.set_xlim(0, 1)
    c.set_ylim(-0.02, 0.27)
    c.set_xlabel("true urgency")
    c.set_ylabel("report minus true urgency")
    c.set_title("(c) How much is added")
    c.legend(frameon=False, loc="upper center", handlelength=2.6, borderaxespad=0.1, labelspacing=0.2)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, metadata={"CreationDate": None})
    print("wrote", OUT, "| hw G", round(hw["mean"], 4), "| D", [round(r["D"]["mean"], 4) for r in hold["runs"]])


if __name__ == "__main__":
    main()
