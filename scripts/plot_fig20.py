#!/usr/bin/env python3
"""Redraw the fig20 quota figures from results/quota.json (CPU, no simulation).

scripts/run_quota.py is hashed in the direction-2 freeze manifests, so its own figures() stays as it was.
Use this script instead: it leaves quota-only strategies out of M4's gains.

    python3 scripts/plot_fig20.py [fig20a fig20b fig20c]      (default: fig20a)
"""
import json, os, sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RS = [0.5, 0.8, 0.9, 0.99]
EPS_GAIN = 0.002
WS = [50, 200, 1000]


def figures(js, only=None):
    """only: optional subset of {"fig20a", "fig20b", "fig20c"} to write; None writes all three.
    Under M4 the quota-only strategies are identical to honesty, so their zero gains are left out of M4's G."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fd = os.path.join(ROOT, "figures"); os.makedirs(fd, exist_ok=True)
    main = js["main"]

    def get(mech, W, r, var=None):
        for m in main:
            if m["mech"] == mech and m["W"] == W and m["r"] == r and (var is None or m.get("variant") == var):
                return m
    def write(fig, name):
        if only is None or name.split("_")[0] in only:
            fig.savefig(os.path.join(fd, name + ".png"), dpi=130)
        plt.close(fig)

    def gains(row):
        """[mean, half-width] of the max gain over (all strategies, non-oracle strategies)."""
        if row["mech"] != "M4":
            return row["Gmax"], row["Gmax_uninformed"]
        g = {n: v for n, v in row["gains_by_strategy"].items() if not n.startswith("quota_") and "oracle" not in n}
        best = max(g, key=g.get)
        # no interval is stored for a non-oracle strategy unless it is also the best non-quota one
        unf = row["Gmax_nonquota"] if best == row["Gmax_nonquota_strategy"] else [g[best], 0.0]
        return row["Gmax_nonquota"], unf

    cols = {"M0": "#888", "NAIVE": "#bbb", "M3C": "#2ca02c", "M4": "#9467bd", "QM": "#1f77b4", "QT": "#d62728", "QE": "#ff7f0e"}
    cats = [("M0", 0), ("NAIVE", 0), ("M3C", 0), ("M4", 0), ("QM", 50), ("QM", 200), ("QM", 1000), ("QT", 50), ("QT", 200), ("QT", 1000), ("QE", 50), ("QE", 200), ("QE", 1000)]
    fig, ax = plt.subplots(3, len(RS), figsize=(3.6 * len(RS), 9), sharex=True)
    for ri, r in enumerate(RS):
        xs = np.arange(len(cats))
        for i, (m, W) in enumerate(cats):
            row = get(m, W, r, "o" if m in ("QM", "QT", "QE", "M4") else None)
            if row is None or "R_br_b" not in row:
                continue
            if m != "M4":   # M4's stored best-response liar is a quota-only strategy (= honesty): show honest R/T only
                ax[0, ri].bar(i, row["R_br_b"][0], yerr=row["R_br_b"][1], color=cols[m], alpha=1.0 if m != "M0" else .6)
                ax[0, ri].bar(i, row["R_hon_b"][0], color="k", alpha=.35, width=.35)
            else:
                ax[0, ri].bar(i, row["R_hon_b"][0], yerr=row["R_hon_b"][1], color=cols[m], width=.35, hatch="///")
            g_all, g_unf = gains(row)
            ax[1, ri].errorbar(i, g_all[0], g_all[1], fmt="o", color=cols[m])
            ax[1, ri].errorbar(i, g_unf[0], g_unf[1], fmt="s", mfc="none", color=cols[m])
            ax[2, ri].bar(i, row["honest_agent1_util_loss_vs_oracle"][0], yerr=row["honest_agent1_util_loss_vs_oracle"][1], color=cols[m])
        ax[0, ri].set_title(f"r=rho^tau={r}", fontsize=9)
        ax[0, ri].set_yscale("log"); ax[1, ri].axhline(0, color="k", lw=.8); ax[1, ri].axhline(EPS_GAIN, color="k", lw=.5, ls=":")
        ax[2, ri].set_xticks(range(len(cats))); ax[2, ri].set_xticklabels([f"{m}{'' if W == 0 else W}" for m, W in cats], rotation=70, fontsize=7)
    ax[0, 0].set_ylabel("R/T: liar (bar), honest (dark)\nM4: honest only (hatched)", fontsize=8); ax[1, 0].set_ylabel("max lying gain G\no = all, [] = non-oracle", fontsize=8)
    ax[2, 0].set_ylabel("honest-agent utility loss vs oracle")
    ax[1, 0].set_yscale("symlog", linthresh=1e-3)
    fig.suptitle("fig20a  quotas (QM/QT/QE, number = block W) vs audits (M3C, M4) vs M0/NAIVE; T=1e5, eval seeds 5000-5031\nM4 gains exclude quota-only strategies (identical to honesty under M4)", fontsize=10)
    fig.tight_layout(); write(fig, "fig20a_quota_vs_audit")
    # fig20b : honest efficiency / rewrite fraction vs W
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.6))
    for m, ls in (("QM", "-"), ("QT", "--"), ("QE", ":")):
        for ri, r in enumerate(RS):
            rows = [get(m, W, r, "o") for W in WS]
            ax[0].errorbar(WS, [x["R_hon_b"][0] for x in rows], [x["R_hon_b"][1] for x in rows], ls=ls, marker="o", ms=3, color=plt.cm.viridis(ri / 3), label=f"{m} r={r}" if m == "QM" else None)
            ax[1].plot(WS, [x["rewrite_frac_honest"][0] for x in rows], ls=ls, marker="o", ms=3, color=plt.cm.viridis(ri / 3))
    if js.get("ctrl_disc"):
        for ri, r in enumerate(RS):
            rr = [(c["nb"], c["R_b"][0]) for c in js["ctrl_disc"] if c["r"] == r]
            ax[2].plot([x[0] for x in rr], [x[1] for x in rr], marker="o", ms=3, color=plt.cm.viridis(ri / 3), label=f"r={r}")
        ax[2].set_xscale("log"); ax[2].set_yscale("log"); ax[2].set_xlabel("bins nb"); ax[2].set_title("discretisation-only loss (no budget)", fontsize=8); ax[2].legend(fontsize=6)
    for a_, t_ in zip(ax[:2], ("honest R/T (solid QM, dashed QT)", "fraction of honest reports rewritten")):
        a_.set_xscale("log"); a_.set_xlabel("block length W"); a_.set_title(t_, fontsize=8)
    ax[0].set_yscale("log"); ax[0].legend(fontsize=6)
    fig.suptitle("fig20b  where Q's efficiency loss comes from", fontsize=10)
    fig.tight_layout(); write(fig, "fig20b_quota_efficiency_loss")
    # fig20c : horizon sensitivity
    fig, ax = plt.subplots(2, len(RS), figsize=(3.6 * len(RS), 6), sharex=True)
    Tl = [3000, 10000, 100000]
    def at(Tv, mech, W, r, var):
        if Tv == 100000:
            return get(mech, W, r, var)
        for m in js["short"].get(str(Tv), []):
            if m["mech"] == mech and m["W"] == W and m["r"] == r and (var is None or m.get("variant") == var):
                return m
    for ri, r in enumerate(RS):
        for (mech, W, var, lab) in (("M0", 0, None, "M0"), ("M3C", 0, None, "M3C"), ("M4", 0, "o", "M4"), ("QM", 1000, "o", "QM W1000"), ("QM", 200, "o", "QM W200"), ("QT", 1000, "o", "QT W1000"), ("QE", 1000, "o", "QE W1000"), ("QE", 200, "o", "QE W200")):
            rows = [at(Tv, mech, W, r, var) for Tv in Tl]
            if any(x is None for x in rows):
                continue
            ax[0, ri].errorbar(Tl, [x["R_hon_b"][0] for x in rows], [x["R_hon_b"][1] for x in rows], marker="o", ms=3, label=lab)
            gu = [gains(x)[1] for x in rows]
            ax[1, ri].errorbar(Tl, [v[0] for v in gu], [v[1] for v in gu], marker="o", ms=3)
        ax[0, ri].set_xscale("log"); ax[0, ri].set_yscale("log"); ax[0, ri].set_title(f"r={r}", fontsize=9); ax[1, ri].axhline(0, color="k", lw=.8)
        ax[1, ri].set_xlabel("T")
    ax[0, 0].set_ylabel("honest R/T"); ax[1, 0].set_ylabel("G (non-oracle strategies, max)"); ax[0, 0].legend(fontsize=6)
    fig.suptitle("fig20c  horizon sensitivity (params fixed at T=1e5 selections)", fontsize=10)
    fig.tight_layout(); write(fig, "fig20c_horizon")


if __name__ == "__main__":
    with open(os.path.join(ROOT, "results", "quota.json")) as fh:
        figures(json.load(fh), only=set(sys.argv[1:]) or {"fig20a"})
