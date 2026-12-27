#!/usr/bin/env python3
"""Redraw the figures of docs/paper/paper.tex from the stored JSON results (no simulation, CPU only).

    python3 scripts/make_paper_figs.py            -> docs/paper/figs/*.pdf
    python3 scripts/make_paper_figs.py tables     -> LaTeX rows of the two strategy-search tables (stdout)

Figures are drawn at the paper's text width (6.7 in) so that 8 pt in the file is 8 pt on the page.
"""
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "docs", "paper", "figs")
W = 6.7

BLUE, ORANGE, AQUA, VIOLET, RED, GRAY = "#257de0", "#f47230", "#00b894", "#6a4ce2", "#ec4647", "#777777"
GAME_KEY = "full|truth|eps=0.002"


def load(name):
    with open(os.path.join(ROOT, "results", name)) as fh:
        return json.load(fh)


def plt_setup():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8,
        "legend.fontsize": 8, "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
        "grid.linewidth": 0.4, "grid.alpha": 0.35, "lines.linewidth": 1.3, "pdf.fonttype": 42,
        "text.color": "#191919", "axes.labelcolor": "#191919",
    })
    return plt


def save(plt, fig, name):
    os.makedirs(OUT, exist_ok=True)
    fig.savefig(os.path.join(OUT, name), metadata={"CreationDate": None})
    plt.close(fig)
    print("wrote", os.path.join("docs/paper/figs", name))


def yerr(rows):
    return [[r["mean"] - r["lo"] for r in rows], [r["hi"] - r["mean"] for r in rows]]


def excl0(r):
    return r["lo"] > 0 or r["hi"] < 0


# ------------------------------------------------------------------ 1. VoI_step region map (raw estimate, as in the text)
def fig_regions(plt):
    reg = load("dp_step.json")["region"]
    cells = {(c["shock_frac"], c["spread"], c["service"]): c["VoI_step"] for c in reg["cells"]}
    fr = reg["shock_fracs"]
    vmax = max(v["mean"] for v in cells.values())
    fig, axs = plt.subplots(1, 2, figsize=(W, 2.55), layout="constrained", sharey=True)
    panels = (("(a) service = 5 steps", "rate heterogeneity (spread)", reg["spreads"], lambda f, k: (f, k, 5)),
              ("(b) spread = 0.6", "service time (steps)", reg["services"], lambda f, k: (f, 0.6, k)))
    for ax, (title, xlab, xs, key) in zip(axs, panels):
        M = np.array([[cells[key(f, x)]["mean"] for x in xs] for f in fr])
        ax.imshow(M, cmap="Blues", vmin=0, vmax=vmax * 1.05, aspect="auto", origin="lower")
        for i, f in enumerate(fr):
            for j, x in enumerate(xs):
                c = cells[key(f, x)]
                ax.text(j, i, f"{c['mean']:.3f}" + ("*" if excl0(c) else ""), ha="center", va="center",
                        color="white" if c["mean"] > 0.6 * vmax else "#191919")
        ax.set_xticks(range(len(xs)), [str(x) for x in xs])
        ax.set_yticks(range(len(fr)), [str(f) for f in fr])
        ax.set_title(title)
        ax.set_xlabel(xlab)
        ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_visible(False)
    axs[0].set_ylabel("shock fraction $f$")
    save(plt, fig, "paper_voi_regions.pdf")


# ------------------------------------------------------------------ 2. per-seed gap to the per-step DP (v2, N=3)
GAP_POLS = [("none", "none"), ("none_random", "none_random"), ("index_true", "index_true"),
            ("learned_index", "learned_index"), ("greedy_true", "greedy_true"), ("honest", "honest"),
            ("honest_index", "honest_index"), ("dp_full", "dp_full"), ("dp_age", "dp_age")]


def fig_gap(plt):
    tab = load("dp_step.json")["gap_table"]["v2"]
    rates = ["0.002", "0.004", "0.008", "0.016"]
    fig, axs = plt.subplots(2, 2, figsize=(W, 4.9), layout="constrained", sharex=True, sharey=True)
    for k, (ax, r) in enumerate(zip(axs.ravel(), rates)):
        data = [np.array(tab[r]["gap"][p]["per_seed"]) for p, _ in GAP_POLS]
        bp = ax.boxplot(data, vert=False, widths=0.62, showfliers=False, patch_artist=True,
                        medianprops=dict(color="#111111", lw=1.6), whiskerprops=dict(lw=0.6),
                        capprops=dict(lw=0.6), boxprops=dict(lw=0.6))
        rng = np.random.default_rng(0)
        for i, ((p, _), d) in enumerate(zip(GAP_POLS, data)):
            col = GRAY if p.startswith("dp_") else BLUE
            bp["boxes"][i].set(facecolor=col, alpha=0.25)
            ax.scatter(d, np.full(len(d), i + 1) + rng.uniform(-0.2, 0.2, len(d)), s=4, color=col, alpha=0.7,
                       linewidths=0, zorder=3)
            ax.scatter([d.mean()], [i + 1], marker="D", s=16, color="white", edgecolor="#111111", lw=0.8, zorder=4)
        ax.axvline(0, color="#111111", lw=0.6)
        ax.grid(axis="x")
        ax.set_title(f"({'abcd'[k]}) $r$ = {r}")
    axs[0, 0].set_yticks(range(1, len(GAP_POLS) + 1), [lab for _, lab in GAP_POLS])
    axs[0, 0].invert_yaxis()
    for ax in axs[1]:
        ax.set_xlabel("gap to per-step DP (team health, per seed)")
    save(plt, fig, "paper_gap_v2.pdf")


# ------------------------------------------------------------------ 3. load sweep, paired difference to round-robin (C1)
def fig_load(plt):
    res = load("results.json")["v2_sweep"]
    rates = res["rates"]
    pv = res["configs"]["v2"]["paired_vs_none"]
    keys = [str(r) if str(r) in pv else next(k for k in pv if abs(float(k) - r) < 1e-12) for r in rates]
    series = (("greedy_true", RED, "v"), ("index_true", BLUE, "o"), ("learned_index", AQUA, "s"),
              ("honest_index", ORANGE, "^"))
    fig, axs = plt.subplots(1, 2, figsize=(W, 2.9), layout="constrained", sharey=True)
    for ax, (suffix, title) in zip(axs, (("nopre", "(a) without preemption"), ("pre", "(b) with preemption"))):
        for i, (p, col, mk) in enumerate(series):
            rows = [pv[k][f"{p}|{suffix}"]["mean_health"] for k in keys]
            x = np.array(rates) * 1.05 ** (i - 1.5)
            ax.errorbar(x, [r["mean"] for r in rows], yerr=yerr(rows), color=col, marker=mk, ms=3.8, capsize=1.5,
                        elinewidth=0.8, label=p)
        ax.axhline(0, color="#111111", lw=0.7)
        ax.set_xscale("log")
        ax.set_title(title)
        ax.set_xlabel("load $r$ (log scale)")
        ax.grid(True)
    axs[0].set_ylabel("team health minus round-robin")
    h, lab = axs[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="outside lower center", ncol=4, frameon=False)
    save(plt, fig, "paper_load_sweep.pdf")


# ------------------------------------------------------------------ 4. audits against ignoring reports (C5, C6)
AUDITS = [("audit_index", "arrival: no penalty"),
          ("audit_penalty_index|ignore", "arrival: ignore"),
          ("audit_penalty_index|demote", "arrival: demote"),
          ("audit_disp_index", "dispatch: no penalty"),
          ("audit_disp_penalty_index|ignore", "dispatch: ignore"),
          ("audit_disp_penalty_index|demote", "dispatch: demote"),
          ("audit_disp_index|cal", "dispatch: no penalty, cal."),
          ("audit_disp_penalty_index|ignore|cal", "dispatch: ignore, cal."),
          ("audit_disp_penalty_index|demote|cal", "dispatch: demote, cal."),
          ("audit_disp_penalty_index|ignore|cal+tuned", "dispatch: ignore, cal.+tuned"),
          ("audit_disp_penalty_index|demote|cal+tuned", "dispatch: demote, cal.+tuned")]


def fig_audit(plt):
    cells = load("game.json")["game_v2"]["cells"]
    fig, axs = plt.subplots(2, 2, figsize=(W, 3.9), layout="constrained", sharex="row", sharey="row",
                            height_ratios=[3.6, 8])
    blocks = (AUDITS[:3], AUDITS[3:])                                     # arrival, dispatch: separate x scales
    for col_i, (cell, title) in enumerate((("N3_r0.004_f0.5", "(a) $N$=3, $r$=.004, $f$=.5"),
                                           ("N8_r0.002_f0.5", "(b) $N$=8, $r$=.002, $f$=.5"))):
        for row_i, block in enumerate(blocks):
            ax = axs[row_i, col_i]
            for off, key, col, mk, face, lab in ((-0.16, GAME_KEY, BLUE, "o", BLUE, "search from truthful reporting"),
                                                 (0.18, "full|const0.6|eps=0.002", ORANGE, "D", "white",
                                                  "search from $b$ = 0.6")):
                rows = [cells[cell]["mech"][m]["games"][key]["eq_minus_learned"] for m, _ in block]
                y = np.arange(len(block)) + off
                ax.errorbar([r["mean"] for r in rows], y, xerr=yerr(rows), fmt=mk, ms=3.8, color=col, mfc=face,
                            capsize=1.5, elinewidth=0.8, label=lab)
            ax.axvline(0, color="#111111", lw=0.8)
            ax.grid(axis="x")
        axs[0, col_i].set_title(title)
        axs[1, col_i].set_xlabel("searched profile minus learned_index")
    for row_i, block in enumerate(blocks):
        axs[row_i, 0].set_yticks(range(len(block)), [lab for _, lab in block])
        axs[row_i, 0].set_ylim(len(block) - 0.5, -0.5)
    h, lab = axs[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc="outside lower center", ncol=2, frameon=False)
    save(plt, fig, "paper_audit_vs_ignore.pdf")


# ------------------------------------------------------------------ 5. request pricing (C7)
def fig_pricing(plt):
    cells = load("c_pricing.json")["c1"]["cells"]
    rates = ["0.002", "0.004", "0.008", "0.016"]
    series = (("honest_preempt", "honest, preemption", GRAY, "o"),
              ("priced_preempt", "priced, preemption", ORANGE, "^"),
              ("priced_nopreempt", "priced, no preemption", RED, "v"),
              ("honest_index_ref", "honest_index", AQUA, "s"),
              ("learned_index_ref", "learned_index", BLUE, "D"))
    fig, ax = plt.subplots(figsize=(W, 2.8), layout="constrained")
    for i, (arm, lab, col, mk) in enumerate(series):
        rows = [cells[f"v2|{r}"]["vs_nothrash"][arm] for r in rates]
        ax.errorbar(np.arange(4) + (i - 2) * 0.12, [r["mean"] for r in rows], yerr=yerr(rows), fmt=mk, ms=4.5,
                    color=col, capsize=2, elinewidth=0.8, label=lab)
    ax.axhline(0, color="#111111", lw=0.8)
    ax.set_xticks(range(4), rates)
    ax.set_xlabel("load $r$")
    ax.set_ylabel("team health minus honest,\nno preemption")
    ax.grid(axis="y")
    fig.legend(loc="outside right center", frameon=False)
    save(plt, fig, "paper_pricing.pdf")


# ------------------------------------------------------------------ 6. policies against team size (C8)
def fig_scaling(plt):
    health = load("d_scaling.json")["health"]
    ns = [3, 4, 8, 16]
    series = (("none", "none (round-robin)", GRAY, "o"), ("index_true", "index_true", BLUE, "v"),
              ("learned_index", "learned_index", AQUA, "s"), ("fused_index", "fused_index", ORANGE, "^"),
              ("audit_disp_index", "audit_disp, cal.", VIOLET, "D"), ("honest_index", "honest_index", RED, "P"))
    fig, axs = plt.subplots(1, 2, figsize=(W, 3.0), layout="constrained", sharey=True)
    for ax, (sc, title) in zip(axs, (("A", "(a) calibration A"), ("B", "(b) calibration B"))):
        for i, (p, lab, col, mk) in enumerate(series):
            rows = [health[f"{sc}|{n}"]["pol"][p]["health"] for n in ns]
            ax.errorbar(np.arange(4) + (i - 2.5) * 0.055, [r["mean"] for r in rows], yerr=yerr(rows), color=col,
                        marker=mk, ms=3.8, capsize=1.5, elinewidth=0.7, label=lab)
        ax.set_xticks(range(4), [f"$N$={n}\n$r$={health[f'{sc}|{n}']['rate']:.4f}" for n in ns])
        ax.set_title(title)
        ax.grid(axis="y")
    axs[0].set_ylabel("team mean health (truthful reports)")
    h, lab = axs[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="outside lower center", ncol=3, frameon=False)
    save(plt, fig, "paper_scaling.pdf")


# ------------------------------------------------------------------ LaTeX rows of the strategy-search tables
def tables():
    cells = load("game.json")["game_v2"]["cells"]

    def plain(r):
        v = f"{r['mean']:.3f}"
        if v == "-0.000":
            v = "0.000"
        return f"${v}" + ("^{*}" if excl0(r) else "") + "$"

    print("% loss by strategy family")
    cols = ["fam|const", "fam|timing", "fam|dist10", "fam|dist30", "fam|taulow", "fam|habit",
            GAME_KEY, "full|const0.6|eps=0.002", "coll"]
    for cell, cl in (("N3_r0.004_f0.5", "3"), ("N8_r0.002_f0.5", "8")):
        for mech, lab in (("fused_index", "fused"), ("audit_index", "arrival"), ("audit_disp_index", "dispatch"),
                          ("audit_disp_index|cal", "dispatch, cal.")):
            g = cells[cell]["mech"][mech]["games"]
            print(f"{cl} & {lab} & " + " & ".join(plain(g[c]["loss"]) if c in g else "--" for c in cols) + r"\\")

    def milli(r):
        f = lambda x: "0.0" if f"{1000 * x:.1f}" == "-0.0" else f"{1000 * x:.1f}"
        return f"${f(r['mean'])}$ [${f(r['lo'])}$, ${f(r['hi'])}$]" + (r"\rlap{$^{*}$}" if excl0(r) else "")

    settings = [(f"all, truthful, $\\epsilon={e}$", f"full|truth|eps={e}") for e in ("0.001", "0.002", "0.005")]
    settings += [(f"all, $b{{=}}0.6$, $\\epsilon={e}$", f"full|const0.6|eps={e}") for e in ("0.001", "0.002", "0.005")]
    settings += [(f"\\emph{{{f}}} only", f"fam|{f}") for f in ("const", "timing", "dist10", "dist30", "taulow", "habit")]
    for pair in ((("N3_r0.004_f0.5", "$N{=}3$, $r{=}.004$"), ("N8_r0.002_f0.5", "$N{=}8$, $r{=}.002$")),
                 (("N3_r0.002_f0.5", "$N{=}3$, $r{=}.002$"), ("N3_r0.008_f0.5", "$N{=}3$, $r{=}.008$"))):
        print("% dispatch audit sensitivity, units 1e-3:", pair[0][0], pair[1][0])
        for lab, key in settings:
            if not any(key in cells[c]["mech"]["audit_disp_index"]["games"] for c, _ in pair):
                continue
            out = [lab]
            for cell, _ in pair:
                g = cells[cell]["mech"]["audit_disp_index"]["games"]
                for q in ("loss", "eq_minus_learned"):
                    out.append(milli(g[key][q]) if key in g else "--")
            print(" & ".join(out) + r"\\")


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "tables":
        tables()
        return
    plt = plt_setup()
    for f in (fig_regions, fig_gap, fig_load, fig_audit, fig_pricing, fig_scaling):
        f(plt)


if __name__ == "__main__":
    main()
