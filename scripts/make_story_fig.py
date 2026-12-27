#!/usr/bin/env python3
"""Headline figure of README.md and the project page. Reads saved results only; no simulation.

Left: gain per round of each kind of lie under the original and the retuned audit
(results/direction2_lr1/result.json, 1,024 seeds). Right: report minus true urgency for one lie of the
original list and for the fixed curve picked for each audit (curve formula: scripts/hw2.py, curve2_formula).
Writes docs/figures/portfolio/lies-missed.png and lies-missed-zh.png.
"""
import json
import math
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs/figures/portfolio"
BLUE, ORANGE, GREY = "#1f5fbf", "#d55e00", "#555555"
ROWS = ["list_max", "scan0_frozen", "scan_frozen", "a"]
TEXT = {
    "en": dict(
        file="lies-missed.png", font="DejaVu Sans",
        rows=["best of the 36\nlisted lies", "simple curve,\nnever under-reports",
              "simple curve,\nmay under-report", "strongest liar\nI found (trained)"],
        orig="original audit", new="retuned audit", x1="liar's gain per round over being honest",
        t1="What each kind of lie earns\n(% = share of the strongest liar found under that audit)",
        x2="true urgency", y2="report minus true urgency", t2="How the lies are shaped",
        l=["a listed lie (the best for the original audit)", "curve picked for the original audit", "curve picked for the retuned audit"],
        over="over-reports", under="under-reports"),
    "zh": dict(
        file="lies-missed-zh.png", font="Noto Sans CJK JP",
        rows=["清單上 36 種\n謊裡最好的", "簡單曲線\n（從不少報）", "簡單曲線\n（可以少報）", "我找到最強的\n說謊者（訓練）"],
        orig="原本的稽核", new="重新調過的稽核", x1="說謊者每輪比誠實多賺多少",
        t1="每一類謊能賺多少\n（% = 占該稽核下我找到最強說謊者的比例）",
        x2="真實急迫度", y2="回報 − 真實急迫度", t2="這些謊長什麼樣子",
        l=["清單上的謊（原本稽核下最好的一種）", "為原本稽核挑的曲線", "為調過稽核挑的曲線"],
        over="多報", under="少報"),
}


def curve(u, a, c, w, e, u0=0.92, s=0.03):
    m = math.atanh(a) / 2
    k = (m * (1 + math.tanh((c - 1) / w)) + math.atanh(e)) / (1 + math.tanh((1 - u0) / s))
    return np.tanh(m * np.tanh((c - u) / w) + m - k * (1 + np.tanh((u - u0) / s)))


def main():
    s = json.loads((ROOT / "results/direction2_lr1/result.json").read_text())["settings"]
    u = np.linspace(0.001, 0.999, 600)
    picked = {k: [float(x) for x in re.findall(r"=([\d.]+)", s[k]["table"]["scan_frozen"]["name"])] for k in s}
    fonts = {f.name for f in font_manager.fontManager.ttflist}
    for lang, t in TEXT.items():
        if t["font"] not in fonts:
            print("skipped", t["file"], "- font not installed:", t["font"])
            continue
        plt.rcParams.update({"font.family": [t["font"], "DejaVu Sans"], "font.size": 11, "axes.spines.top": False,
                             "axes.spines.right": False, "axes.unicode_minus": False})
        fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.9), gridspec_kw=dict(width_ratios=[1.25, 1]),
                                   layout="constrained", facecolor="white")
        for j, (key, col, lab) in enumerate([("orig", BLUE, t["orig"]), ("cstar", ORANGE, t["new"])]):
            g = [s[key]["table"][r]["G"] for r in ROWS]
            y = np.arange(4) + (j - 0.5) * 0.38
            m = np.array([x["mean"] for x in g])
            a.barh(y, m, 0.36, color=col, label=lab,
                   xerr=[m - [x["lo"] for x in g], [x["hi"] for x in g] - m], error_kw=dict(lw=1, capsize=2.5))
            for yi, x in zip(y, g):
                share = "" if x is g[-1] else f"  ({x['mean'] / m[-1]:.0%})"
                a.text(x["hi"] + 0.0006, yi, f"{x['mean']:.4f}{share}", va="center", fontsize=10)
        a.set_yticks(range(4), t["rows"])
        a.invert_yaxis()
        a.set_xlim(0, 0.044)
        a.set_xlabel(t["x1"])
        a.set_title(t["t1"], fontsize=11, loc="left")
        a.legend(frameon=False, loc="lower right")
        b.axhline(0, color="black", lw=0.8)
        b.plot(u, norm.cdf(norm.ppf(u) + 0.3) - u, "--", color=GREY, lw=2, label=t["l"][0])
        b.plot(u, curve(u, *picked["orig"]), color=BLUE, lw=2.4, label=t["l"][1])
        b.plot(u, curve(u, *picked["cstar"]), color=ORANGE, lw=2.4, label=t["l"][2])
        b.set_xlim(0, 1)
        b.set_ylim(-0.08, 0.27)
        b.text(0.02, 0.006, t["over"], color=GREY, fontsize=9.5)
        b.text(0.02, -0.008, t["under"], color=GREY, fontsize=9.5, va="top")
        b.set_xlabel(t["x2"])
        b.set_ylabel(t["y2"])
        b.set_title(t["t2"], fontsize=11, loc="left")
        b.legend(frameon=False, loc="upper left", fontsize=9.5)
        fig.savefig(OUT / t["file"], dpi=130)
        plt.close(fig)
        print("wrote", t["file"], picked)


if __name__ == "__main__":
    main()
