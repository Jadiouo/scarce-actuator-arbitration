"""Post-hoc check: end-game liar against the M4 raid (CPU, numpy only; not part of any registered experiment).

Rules follow the M4 branch of arbitration/gpu/quota.py (util_b accounting) with the map's parameters
(eps=0.02, rw=1/3, L=2500, K=3).  The liar (requester 1) is honest until T-k, then reports 1 every round.  Before T-k both
runs are identical and honest requesters are never suspended by M4, so only the last k rounds are simulated.
Randomness is numpy's, not the original torch streams: this is an independent re-implementation, not a replay.
Usage: python3 scripts/m4_endgame_check.py   -> results/m4_endgame_check.json
"""
import json, math, os
import numpy as np
EPS, RW, L, K, T = 0.02, 1 / 3, 2500, 3, 100000
KS = [50, 150, 300, 500, 800, 1200, 2000, 3000, 5000]
N = 4000
ERF = np.vectorize(math.erf)
GRID = np.linspace(-8, 8, 160001)
CDF = 0.5 * (1 + ERF(GRID / math.sqrt(2)))
phi = lambda z: np.interp(z, GRID, CDF)


def types(z):
    p = phi(z)
    return np.stack([0.2 + 0.8 * p[:, 0], p[:, 1], np.sqrt(p[:, 2])], 1)


def run(k, rho, seed):
    g = np.random.default_rng([seed, k, int(rho * 100)])
    z = g.standard_normal((N, K)); ut = np.zeros((2, N)); susp = np.full((2, N, K), -1); caught = np.zeros(N, bool)
    ar = np.arange(N)
    for t in range(k):
        if t: z = rho * z + math.sqrt(1 - rho ** 2) * g.standard_normal((N, K))
        u = types(z); a = g.random(N); rx = g.random(N); ro = g.random((N, K)); rr = g.integers(0, K, N)
        for m in (0, 1):                                    # 0 honest, 1 liar (common random numbers)
            v = u.copy()
            if m: v[:, 1] = 1.0
            el = t > susp[m]
            idx = np.where(el, v, -1).argmax(1); win = el.any(1)
            oth = el.copy(); oth[ar, idx] = False
            pw = win & (rx < RW)
            tg = np.where(pw, idx, np.where(oth, ro, -1).argmax(1))
            rd = win & (a < EPS) & (pw | oth.any(1))
            fl = rd & ((v - u)[ar, tg] > 1e-9)
            susp[m][ar[fl], tg[fl]] = t + L
            if m: caught |= fl
            ag = np.where(win & ~rd, idx, rr)
            ut[m] += np.where((ag == 1) & ~rd, u[:, 1], 0)
    d = ut[1] - ut[0]
    return dict(k=k, rho=rho, n=N, gain_total=float(d.mean()), half95=float(1.96 * d.std(ddof=1) / math.sqrt(N)),
                gain_per_round_T1e5=float(d.mean() / T), caught=float(caught.mean()))


if __name__ == "__main__":
    out = [run(k, r, 7) for r in (0.5, 0.9) for k in KS]
    for o in out: print(o)
    p = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "m4_endgame_check.json")
    json.dump(dict(eps=EPS, rw=RW, L=L, K=K, T=T, rows=out), open(p, "w"), indent=1)
