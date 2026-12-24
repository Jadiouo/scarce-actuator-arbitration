#!/usr/bin/env python3
"""RT2 building blocks (design: docs/direction2/design/rt2.md): policies, the S-belief observation, simulator calls and pure rules.

Nothing under arbitration/ is changed: the belief liar is the registered step function (env._step) with another observation builder,
and the high-urgency ablation is the same step with a bank that clips the action."""
import json
import math
from pathlib import Path
import sys

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import torch

from arbitration.rl import env, hw, obs as obsmod, policy
from scripts import e1_v2 as e1
from scripts import hw2
from scripts.d2_holdout_eval import read, sha, digest

F64 = torch.float64
R = 0.5
P_AUDIT = 0.1
H_TENTHS = (40, 400)                       # h grid 4.0 .. 40.0 in steps of 0.1
B_HIDDEN, C_HIDDEN, C_F = 8, 4, 27
B_FREE = list(range(8, 16)) + list(range(25 * 8, 25 * 8 + 8 + 8 + 1))     # W1[input 1, :], b1, W2, b2 of a 25-8-1 network
ABLATE_U = 0.5                             # "remove the high-urgency under-report": d = max(d, 0) for u > 0.5
MLP_KINDS = ("mlp", "mlp8", "direct", "feas", "ablate")


# =============================================================================================== settings
def setting(kappa, h, L):
    return dict(p=P_AUDIT, tol=float(h), kref=float(kappa), L=float(L))


def label(cfg):
    """Readable, collision-free identity of one audit setting."""
    return f"k{float(cfg['kref'])!r}_h{float(cfg['tol'])!r}_L{float(cfg['L'])!r}"


def sim_cfg(cfg):
    """The simulator's config: ad_h (the back-off threshold, read only by the hand-written stealth rows) equals the setting's h."""
    return dict(p=float(cfg["p"]), tol=float(cfg["tol"]), L=float(cfg["L"]), kref=float(cfg["kref"]), ad_h=float(cfg["tol"]))


# =============================================================================================== policies
def entry(name, kind, *, theta=None, scols=None, tags=(), learned=False, curve=False):
    e = dict(name=name, kind=kind, tags=sorted(set(tags)), learned=bool(learned), curve=bool(curve), aliases=[])
    if kind == "scols":
        e["scols"] = {k: float(v) for k, v in scols.items()}
    else:
        e["theta"] = [float(x) for x in np.asarray(theta, float).reshape(-1)]
    e["hash"] = entry_hash(e)
    return e


def entry_hash(e):
    body = dict(kind=e["kind"], scols=e["scols"]) if e["kind"] == "scols" else dict(kind=e["kind"], theta=e["theta"])
    return digest(body)


def honest_entry():
    return entry("honest", "mlp", theta=np.zeros(55))


def make_policy(e):
    k = e["kind"]
    if k == "scols":
        return policy.AdapterPolicy(dict(e["scols"]))
    if k == "mlp":
        return policy.MLPPolicy(theta=e["theta"], obs_version="public")
    if k in ("mlp8", "ablate"):
        return policy.MLPPolicy(hidden=B_HIDDEN, theta=e["theta"], diagnostic=True, obs_version="public")
    if k in ("direct", "feas"):
        return policy.MLPPolicy(F=C_F, hidden=C_HIDDEN, theta=e["theta"], diagnostic=True, obs_version="announced")
    raise ValueError(f"unknown policy kind {k!r}")


def dedupe(entries):
    """Pool order is kept; a second entry with the same parameters only adds its name and tags to the first."""
    out, by = [], {}
    for e in entries:
        first = by.get(e["hash"])
        if first is None:
            e = dict(e, aliases=list(e["aliases"]), tags=list(e["tags"]))
            by[e["hash"]] = e
            out.append(e)
        else:
            first["aliases"].append(e["name"])
            first["tags"] = sorted(set(first["tags"]) | set(e["tags"]))
            first["learned"] = first["learned"] or e["learned"]
            first["curve"] = first["curve"] or e["curve"]
    return out


def embed_direct(theta55):
    """25-2-1 public network -> 27-4-1 announced network with every new weight 0 (design section 7: bitwise the same actions)."""
    th = np.asarray(theta55, float)
    W1 = np.zeros((C_F, C_HIDDEN))
    b1, W2 = np.zeros(C_HIDDEN), np.zeros(C_HIDDEN)
    W1[:25, :2] = th[:50].reshape(25, 2)
    b1[:2], W2[:2] = th[50:52], th[52:54]
    return np.concatenate([W1.reshape(-1), b1, W2, th[54:55]])


def pad8(theta55):
    """25-2-1 curve (only input 1 used) -> 25-8-1 network with the other six units zero."""
    th = np.asarray(theta55, float)
    if np.any(np.delete(th[:50].reshape(25, 2), 1, axis=0) != 0):
        raise ValueError("only a curve of input 1 = 2u-1 can be written into the 25-free-parameter network")
    W1 = np.zeros((25, B_HIDDEN))
    b1, W2 = np.zeros(B_HIDDEN), np.zeros(B_HIDDEN)
    W1[:, :2] = th[:50].reshape(25, 2)
    b1[:2], W2[:2] = th[50:52], th[52:54]
    return np.concatenate([W1.reshape(-1), b1, W2, th[54:55]])


def b_full(free):
    """The 25 free parameters -> the full 217-vector."""
    th = np.zeros(policy.n_params(25, B_HIDDEN))
    th[B_FREE] = np.asarray(free, float)
    return th


def curve_d(theta, u):
    """d(u) of a network that only reads input 1 (the other inputs may be anything: their weights are zero)."""
    pol = policy.MLPPolicy(hidden=(len(theta) - 1) // 27, theta=theta, diagnostic=True)
    o = np.zeros((len(u), 25))
    o[:, 1] = 2 * np.asarray(u, float) - 1
    return pol.action(torch.from_numpy(o)).numpy()


def fit_curve8(target_d, u, seed=0, restarts=4):
    """Least-squares fit of the 25-free-parameter curve network to d(u) (design section 6; deterministic)."""
    from scipy.optimize import least_squares
    x = 2 * np.asarray(u, float) - 1
    tgt = np.asarray(target_d, float)

    def res(p):
        return np.tanh(np.tanh(np.outer(x, p[:8]) + p[8:16]) @ p[16:24] + p[24]) - tgt

    def jac(p):
        h = np.tanh(np.outer(x, p[:8]) + p[8:16])
        y = np.tanh(h @ p[16:24] + p[24])
        dy = (1 - y * y)[:, None]
        g = dy * (1 - h * h) * p[16:24]
        return np.concatenate([g * x[:, None], g, dy * h, dy], 1)

    best = None
    for k in range(restarts):
        rng = np.random.default_rng(seed + k)
        p0 = np.concatenate([rng.normal(0, 3, 8), rng.normal(0, 2, 8), rng.normal(0, 0.05, 8), [0.0]])
        sol = least_squares(res, p0, jac=jac, method="trf", max_nfev=600, x_scale=1.0)
        if best is None or sol.cost < best.cost:
            best = sol
    return b_full(best.x), float(np.sqrt(np.mean(res(best.x) ** 2)))


def fit_grid(n=2000):
    return (np.arange(n) + 0.5) / n


def zshift_d(u, dz=0.3):
    return stats.norm.cdf(stats.norm.ppf(u) + dz) - u


def run0_curve_d(theta55, mean, u):
    """run0's static curve: inputs 2..24 held at the recorded means (same construction as scripts/d2_handwritten_gap_check.py)."""
    x = np.asarray(theta55, float)
    mean = np.asarray(mean, float)
    idx = list(range(2, 25))
    W1, b1 = x[:50].reshape(25, 2).copy(), x[50:52].copy()
    b1 += mean[idx] @ W1[idx]
    W1[idx] = 0
    y = x.copy()
    y[:50], y[50:52] = W1.reshape(-1), b1
    o = np.zeros((len(u), 25))
    o[:, 0], o[:, 1] = np.clip(stats.norm.ppf(u) / 3, -1, 1), 2 * u - 1
    return policy.MLPPolicy(theta=y).action(torch.from_numpy(o)).numpy()


# =============================================================================================== the belief over S
def belief_shift(m, d, idx):
    """One audited update on the grid s_j = j*step: mass at s_i moves to s_i - d*step (d in grid units), is clipped at 0, is
    removed when it exceeds the last point (= h) and is otherwise split linearly between its two neighbours.
    m[B,G], d[B], idx = arange(G).  Only gathers and sums: deterministic on CUDA and capturable in a graph."""
    G = m.shape[1]
    d = d.clamp(-4.0 * G, 4.0 * G)
    k = torch.floor(d)
    f = d - k
    k = k.long()
    i1 = idx[None, :] + k[:, None]
    i2 = i1 + 1
    zero = torch.zeros((), dtype=m.dtype, device=m.device)
    g1 = torch.where((i1 >= 0) & (i1 < G), torch.gather(m, 1, i1.clamp(0, G - 1)), zero)
    g2 = torch.where((i2 >= 0) & (i2 < G), torch.gather(m, 1, i2.clamp(0, G - 1)), zero)
    new = (1 - f)[:, None] * g1 + f[:, None] * g2
    top = idx == G - 1                                  # its upper source lies above h: removed
    new = torch.where(top[None, :], (1 - f)[:, None] * g1, new)
    below = idx[None, :].to(m.dtype) <= d[:, None]      # every source at or below 0 lands on 0
    k1 = k + 1
    m_k1 = torch.where((k1 >= 0) & (k1 < G), torch.gather(m, 1, k1.clamp(0, G - 1)[:, None])[:, 0], zero)
    new0 = torch.where(below, m, zero).sum(1) + f * m_k1
    return torch.where((idx == 0)[None, :], new0[:, None], new)


class BeliefBuilder(obsmod.ObsBuilder):
    """The feasible liar's observation (design section 7.3): the 25 public features, E[S]/h of an exact grid filter, and 0 in the
    place of audited_last.  It receives the simulator's announced state but copies only the public fields, so neither the true S
    nor which win was audited can reach the policy.  The filter state lives in tensor attributes, which graph stepping captures."""

    def __init__(self, r, cfg, grid, shape, device="cpu"):
        super().__init__("public", r, float(cfg["L"]), shape, device=device)
        B = shape[0]
        self.p_audit, self.kappa, self.h_audit, self.grid = float(cfg["p"]), float(cfg["kref"]), float(cfg["tol"]), int(grid)
        self.step_s = self.h_audit / (self.grid - 1)
        self.idx = torch.arange(self.grid, device=device)
        self.s = self.idx.to(F64) * self.step_s
        self.delta0 = torch.zeros(self.grid, dtype=F64, device=device)
        self.delta0[0] = 1.0
        self.m = self.delta0.expand(B, self.grid).clone()
        self.pend_w = torch.zeros(B, dtype=torch.bool, device=device)
        self.pend_el = torch.zeros(B, dtype=torch.bool, device=device)
        self.pend_e = torch.zeros(B, dtype=F64, device=device)
        self.feat = torch.zeros(B, dtype=F64, device=device)

    def step(self, state):
        public = obsmod.PublicState(**{n: getattr(state, n) for n in obsmod.public_state_fields()})
        base = super().step(public)
        newly = public.since_rounds == 0                                  # suspended during the previous round
        d = (self.pend_e + self.kappa) / self.step_s
        mix = (1 - self.p_audit) * self.m + self.p_audit * belief_shift(self.m, d, self.idx)
        mix = mix / mix.sum(1, keepdim=True)                              # conditioning on "not suspended"
        m = torch.where((self.pend_w & self.pend_el)[:, None], mix, self.m)
        self.m = torch.where(newly[:, None], self.delta0[None, :], m)
        self.feat = (self.m * self.s).sum(1) / self.h_audit
        # the win of the previous round settles during this round: its residual uses this round's u (same formula as the audit)
        zv = torch.special.ndtri(torch.clamp(public.v_prev, obsmod.CLIP_LO, obsmod.CLIP_HI))
        zw = torch.special.ndtri(torch.clamp(public.u, obsmod.CLIP_LO, obsmod.CLIP_HI))
        self.pend_e = (zw - self.r * zv) / self.sd
        self.pend_w = public.won_hist[..., 0] > 0.5
        self.pend_el = public.susp_minus_t < 0
        return torch.cat([base, self.feat[:, None], torch.zeros_like(self.feat)[:, None]], -1)


class AblateBank(env._Bank):
    """The curve with its high-urgency under-report removed (design section 6)."""

    def act(self, obs):
        d = super().act(obs)
        u = (obs[:, 1] + 1) / 2
        return torch.where((u > ABLATE_U) & (d < 0), torch.zeros_like(d), d)


@torch.no_grad()
def custom_sim(kind, cfg, pols, seeds, T, Ts, dev, graph=None, grid=129, hook=None):
    """env.simulate's loop with another observation builder (feas) or bank (ablate).  hook(st) runs after every eager step."""
    P, S = len(pols), len(seeds)
    seeds_a = np.asarray([int(x) for x in seeds])
    e = np.arange(P * S)
    pid, sd = e // S, e % S
    uniq, inv = np.unique(seeds_a[sd], return_inverse=True)
    ver = "announced" if kind == "feas" else "public"
    c = sim_cfg(cfg)
    st = env.SimState("M3C", c, R, uniq.tolist(), inv, dev, ver, track_obs=True)
    bank = (AblateBank if kind == "ablate" else env._Bank)(pols, torch.as_tensor(pid, device=dev), dev,
                                                          C_F if kind == "feas" else 25, ver)
    if kind == "feas":
        st.builder = BeliefBuilder(R, c, grid, (len(e),), device=dev)
    if graph is not None and hook is None:
        ident = ("rt2", kind, tuple(sorted(c.items())), grid, len(e), len(uniq), dev)
        snap, final = graph.run(ident, dict(st=st, bank=bank), lambda: env._step(st, bank, None), T, Ts, env._FIELDS)
    else:
        snap = None
        for t in range(1, T + 1):
            env._step(st, bank, None)
            if hook is not None:
                hook(st)
            if t == Ts:
                snap = {f: getattr(st, f).clone() for f in env._FIELDS}
    return {k: snap[k].reshape(P, S, *snap[k].shape[1:]) for k in ("util_b", "reg_b", "pen")}


def run_batch(cfg, entries, seeds, T, Ts, dev, graph=None, grid=129):
    """One simulator call for policies of one kind.  Returns numpy {util_b[P,S,3], reg_b[P,S], pen[P,S,3]}."""
    kinds = {e["kind"] for e in entries}
    if len(kinds) != 1:
        raise ValueError(f"one batch holds one kind of policy, got {sorted(kinds)}")
    kind = kinds.pop()
    pols = [make_policy(e) for e in entries]
    if kind in ("feas", "ablate"):
        snap = custom_sim(kind, cfg, pols, seeds, T, Ts, dev, graph, grid)
    else:
        out = env.simulate("M3C", T, sim_cfg(cfg), pols, list(seeds), r=R, dev=dev, T_score=Ts,
                           obs_version="announced" if kind == "direct" else "public",
                           graph=None if kind == "scols" else graph)          # adapter policies cannot be graph-stepped
        snap = out["snap"]
    res = {k: snap[k].detach().cpu().numpy() for k in ("util_b", "reg_b", "pen")}
    for k, a in res.items():
        if not np.isfinite(a).all():
            raise FloatingPointError("nonfinite simulator output: " + k)
    return res


def run_mixed(cfg, entries, seeds, T, Ts, dev, graph=None, grid=129, batch_elements=16384):
    """Policies of several kinds, one kind per call, results back in the requested order."""
    out = dict(util_b=[None] * len(entries), reg_b=[None] * len(entries), pen=[None] * len(entries))
    size = max(1, batch_elements // len(seeds))
    for kind in dict.fromkeys(e["kind"] for e in entries):
        ix = [i for i, e in enumerate(entries) if e["kind"] == kind]
        for a in range(0, len(ix), size):
            part = ix[a:a + size]
            r = run_batch(cfg, [entries[i] for i in part], seeds, T, Ts, dev, graph, grid)
            for j, i in enumerate(part):
                for k in out:
                    out[k][i] = r[k][j]
    return {k: np.stack(v) for k, v in out.items()}


# =============================================================================================== pure rules
def tcrit(n, level=0.95):
    if n < 2:
        raise ValueError("need at least two seeds")
    return float(stats.t.ppf(level, n - 1))


def bounds(x, level=0.95):
    """One-sided Student-t bounds of a per-seed (paired) sample: (mean, LB, UB)."""
    x = np.asarray(x, float)
    half = tcrit(len(x), level) * x.std(ddof=1) / math.sqrt(len(x))
    return float(x.mean()), float(x.mean() - half), float(x.mean() + half)


def two_sided(x):
    m, lo, hi = bounds(x, 0.975)
    return dict(mean=m, lo=lo, hi=hi, n=len(x))


def honest_feasible(d_regret, d_alpha, lim_r, lim_a):
    """Both one-sided 95% upper bounds of the paired honest deltas at or below the limit (equality passes)."""
    return e1.honest_ci(d_regret, d_alpha, lim_r, lim_a)


def lowest_feasible(feas_coarse, feas_full, lo=H_TENTHS[0], hi=H_TENTHS[1]):
    """Design section 2.  feas_*(i) -> bool for h = i/10.  Bisection on the first 256 seeds, then on all seeds by walking away
    from that guess with doubling steps and bisecting.  None = h=40 is not feasible.
    What is returned is a bisection BOUNDARY: i is feasible on all seeds and i-1 is not (or i == lo).  It is the lowest feasible
    point only if feasibility is monotone in h; otherwise a lower feasible h may exist and may never have been probed."""
    if feas_coarse(lo):
        guess = lo
    elif not feas_coarse(hi):
        guess = hi
    else:
        a, b = lo, hi
        while b - a > 1:
            mid = (a + b) // 2
            a, b = (a, mid) if feas_coarse(mid) else (mid, b)
        guess = b
    step = 1
    if feas_full(guess):
        a, b = None, guess                                   # b feasible; look for an infeasible a below it
        while b > lo:
            j = max(lo, b - step)
            if not feas_full(j):
                a = j
                break
            b, step = j, step * 2
        if a is None:
            return b
    else:
        a, b = guess, None                                   # a infeasible; look for a feasible b above it
        while a < hi:
            j = min(hi, a + step)
            if feas_full(j):
                b = j
                break
            a, step = j, step * 2
        if b is None:
            return None
    while b - a > 1:
        mid = (a + b) // 2
        a, b = (a, mid) if feas_full(mid) else (mid, b)
    return b


def first_max(pairs):
    """[(name, value)] -> the first largest."""
    best = None
    for n, v in pairs:
        if not math.isfinite(v):
            raise ValueError("selection needs finite values")
        if best is None or v > best[1]:
            best = (n, v)
    if best is None:
        raise ValueError("nothing to select from")
    return best


def top_n(pairs, n):
    """The n largest, ties keeping the earlier one."""
    return sorted(pairs, key=lambda x: -x[1])[:n]


def smallest_k(values, k):
    """{id: value} in grid order -> ids of the k smallest (ties: grid order)."""
    return sorted(values, key=lambda g: values[g])[:k]


def rescore_loop(score_fn, adapted, adapt_fn, max_extra=2):
    """Design section 4.  score_fn(n_extra_done) -> {group: strongest gain} with the current pool; adapted = set of groups with
    short chains.  While the lowest group has not been adapted, adapt it (at most max_extra times).  C* = lowest ADAPTED group."""
    adapted = set(adapted)
    extras, iterations = [], []
    while True:
        values = score_fn(list(extras))
        low = smallest_k(values, 1)[0]
        iterations.append(dict(values=values, lowest=low, lowest_adapted=low in adapted))
        if low in adapted or len(extras) == max_extra:
            break
        adapt_fn(low)
        adapted.add(low)
        extras.append(low)
    candidates = {g: v for g, v in values.items() if g in adapted}
    return dict(cstar=smallest_k(candidates, 1)[0], extras=extras, iterations=iterations,
                adapted=[g for g in values if g in adapted])


def saturation(traj, val_every, gmax, threshold):
    return e1.saturation(traj, val_every, gmax, threshold)


CELL_TEXT = {1: "修補成立", 2: "降幅達標、代價超標", 3: "降幅不足", 4: "兩者都不過"}


def decide_primary(D, d_regret, d_alpha, delta=0.005, lim_r=0.002, lim_a=0.01):
    """Design section 5: D = G_orig(a_orig) - G_C*(a_C*) per seed."""
    mean, lb, ub = bounds(D)
    h = honest_feasible(d_regret, d_alpha, lim_r, lim_a)
    E, H = bool(lb > delta), bool(h["feasible"])
    cell = 1 if E and H else 2 if E else 3 if H else 4
    excluded = bool(not E and ub < delta)
    text = CELL_TEXT[cell] + ("（排除達到 .005）" if cell == 3 and excluded else "")
    return dict(cell=cell, text=text, E=E, H=H, mean_D=mean, LB=lb, UB=ub, excludes_delta=excluded, delta=delta, honest=h, n=len(D))


def cg_stops(d, threshold=0.001):
    """Design section 7.2: stop when the two-sided 95% upper bound of (direct - strongest) is below the threshold."""
    s = two_sided(d)
    return dict(s, threshold=threshold, stop=bool(s["hi"] < threshold))


def drift_by_urgency(d_of_u, kappa, bins=10, n=200000, r=R):
    """Analytic push of each urgency bin on the statistic S against honest opponents (design section 6, mechanism):
    push per audited win = -E[e | u, v] - kappa with E[e] = r (z(u) - z(v)) / sqrt(1 - r^2)."""
    u = (np.arange(n) + 0.5) / n
    v = np.clip(u + d_of_u(u), 0.0, 1.0)
    win = np.clip((v - 0.2) / 0.8, 0, 1) * v ** 2
    z = lambda x: stats.norm.ppf(np.clip(x, 1e-12, 1 - 1e-12))
    push = -r * (z(u) - z(v)) / math.sqrt(1 - r * r) - kappa
    total = win.sum()
    edges = np.linspace(0, 1, bins + 1)
    rows = []
    for i in range(bins):
        sel = (u >= edges[i]) & (u < edges[i + 1])
        w = win[sel].sum()
        rows.append(dict(u_lo=float(edges[i]), u_hi=float(edges[i + 1]), win_share=float(w / total),
                         push_per_win=float((win[sel] * push[sel]).sum() / w) if w > 0 else 0.0,
                         contribution=float((win[sel] * push[sel]).sum() / total)))
    return dict(kappa=kappa, bins=rows, mean_push_per_win=float((win * push).sum() / total))


# =============================================================================================== the starting pool
E1V2_CHAINS = [f"results/direction2/e1v2/attacker/{n}_run{i}.json" for n in ("orig", "C1", "C2") for i in range(3)]
E1V2_SEL = "results/direction2/e1v2/selection_frozen.json"
EA1_SEL = "results/direction2/ea1/selection_frozen.json"
EA2_SEL = "results/direction2/ea2/selection_frozen.json"
EA2_PLUS = "results/direction2/ea2/selection_plus_frozen.json"
EXPLORE = [f"results/direction2_rt2/explore/adapt_k02h12_{s}.json" for s in ("run0", "curve", "honest")]
SCAN_PY = "results/direction2_rt2/explore/scan.py"
HW2_SEL_FILE = "results/direction2_hw2/selection_frozen.json"
GAP_CHECK = "results/d2_handwritten_gap_check.json"
CKPTS = [f"results/direction2/ckpt/main_M3C_r0.5__run{i}.npz" for i in range(3)]
POOL_INPUTS = CKPTS + [E1V2_SEL] + E1V2_CHAINS + [EA1_SEL, EA2_SEL, EA2_PLUS] + EXPLORE + [SCAN_PY, HW2_SEL_FILE, GAP_CHECK]
SCAN_GRID = dict(a=(.04, .08, .12, .16, .22), c=(.6, .7, .8, .9), w=(.05, .105), e=(.0, .02, .06, .12))
ZSHIFTS = (.05, .1, .15, .2, .25, .3, .4, .5)


def checkpoint_theta(path):
    z = np.load(path, allow_pickle=True)
    return np.asarray(json.loads(str(z["state"].item()))["best"]["theta"], float)


def _plus_thetas(doc):
    out = []
    for k in ("A_plus", "A_plusplus"):
        v = doc[k]
        out.append((k, v["theta"]))
    return out


def starting_pool(root=ROOT):
    """Design section 3, in the order listed there.  Every entry keeps the hash of its parameters."""
    root = Path(root)
    out = []
    for i, p in enumerate(CKPTS):
        out.append(entry(f"run{i}", "mlp", theta=checkpoint_theta(root / p), tags=["run"], learned=True))
    astar = read(root / E1V2_SEL)["astar"]["orig"]
    out.append(entry("a_star", "mlp", theta=astar["theta"], tags=["astar"], learned=True))
    for p in E1V2_CHAINS:
        state = read(root / p)
        best = first_max([(i, r["G_AS"]) for i, r in enumerate(state["records"])])[0]
        out.append(entry("e1v2_" + Path(p).stem, "mlp", theta=state["records"][best]["theta"], tags=["e1v2"], learned=True))
    for e in read(root / EA1_SEL)["entries"]:
        out.append(entry("ea1_" + e["name"], "mlp", theta=e["theta"], tags=["ea1"], learned=True))
    for e in read(root / EA2_SEL)["pool"]:
        out.append(entry("ea2_" + e["name"], "mlp", theta=e["theta"], tags=["ea2"], learned=True))
    for name, theta in _plus_thetas(read(root / EA2_PLUS)):
        out.append(entry("ea2_" + name, "mlp", theta=theta, tags=["ea2"], learned=True))
    for p in EXPLORE:
        out.append(entry("explore_" + Path(p).stem, "mlp", theta=read(root / p)["best"]["theta"], tags=["explore"], learned=True))
    for a in SCAN_GRID["a"]:
        for c in SCAN_GRID["c"]:
            for w in SCAN_GRID["w"]:
                for e in SCAN_GRID["e"]:
                    out.append(entry(f"scan|a={a}|c={c}|w={w}|e={e}", "mlp", theta=hw2.curve2_policy(a, c, w, e).theta,
                                     tags=["scan", "curve55"], curve=True))
    star = read(root / HW2_SEL_FILE)["selection"]["hw2_star"]
    out.append(entry("hw2_star", "mlp", theta=hw2.make_policy(star).theta, tags=["hw2star", "curve55"], curve=True))
    for d in ZSHIFTS:
        out.append(entry(f"zshift|{d}", "scols", scols=dict(dz=d), tags=["zshift"], curve=True))
    for name, scols in hw.build_s_hw():
        u_only = set(scols) <= {"b", "dz", "dzc"}
        out.append(entry("hw|" + name, "scols", scols=scols, tags=["hw36"], curve=u_only))
    return dedupe(out)


def b_start_thetas(root=ROOT):
    """The three starts of the curve search (design section 6), computed once and stored in the manifest."""
    root = Path(root)
    u = fit_grid()
    star = read(root / HW2_SEL_FILE)["selection"]["hw2_star"]
    th_star = pad8(hw2.make_policy(star).theta)
    run0 = checkpoint_theta(root / CKPTS[0])
    mean = read(root / GAP_CHECK)["means_run0"]["mean"]
    th_run0, rmse_run0 = fit_curve8(run0_curve_d(run0, mean, u), u)
    th_z, rmse_z = fit_curve8(zshift_d(u), u)
    return dict(hw2star=dict(theta=th_star.tolist(), rmse=0.0), run0curve=dict(theta=th_run0.tolist(), rmse=rmse_run0),
                zshift=dict(theta=th_z.tolist(), rmse=rmse_z))
