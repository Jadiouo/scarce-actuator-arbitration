#!/usr/bin/env python3
"""Exploratory, post hoc checks of the handwritten list and of what the learned liar depends on (direction 2).

Added 2026-12-22 after an external review.  CPU only, validation seeds 2000-2031, T=100000, scored to 97500.  Nothing
here is registered, no policy is trained or selected, and no frozen file is written: the script only reads
results/direction2/ and writes results/d2_handwritten_gap_check.json.  The CPU random streams differ from the CUDA ones
used for the archived validation results, so the numbers are comparable only within this file.

Feature means used to "hold an input at its usual value" are measured on seeds 2100-2107, which belong to no split
(train 0-999, val 2000-2031, val2 3000-3031, test 5000-5031, replay 1000-1031) and to no registered evaluation block.

Run one segment per process, one at a time:
  CUDA_VISIBLE_DEVICES="" systemd-run --user --scope -q -p MemoryMax=2G -p MemorySwapMax=0 \
      python3 scripts/d2_handwritten_gap_check.py SEGMENT
SEGMENT: dup means0 means1 means2 stealth rule1 rule2 abl0 abl1 abl2 summary
"""
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from scipy import stats

from arbitration.rl import ablation, env, hw, policy

OUT = ROOT / "results/d2_handwritten_gap_check.json"
R, T, L = 0.5, 100000, 2500
T_SCORE = T - L
EVAL_SEEDS = list(range(2000, 2032))
MEAN_SEEDS = list(range(2100, 2108))
RULE_A = (0.10, 0.13, 0.15, 0.17, 0.20)
RULE_C = (0.60, 0.75, 0.80, 0.85, 0.90)
STEALTH_M = (0.35, 0.6, 1.0, 2.0)
STEALTH_F = (0.3, 0.6, 0.9)
# the six input groups of the archived ablation plus "everything except the current state"
GROUP_NAMES = ["current_state", "suspension", "recent_wins", "recent_offsets", "residual", "slow_averages", "all_history"]
GROUPS = ablation.groups() + [list(range(2, 25))]
BIN_POINTS = 2000  # grid points per urgency bin for the deterministic offset curves


def load():
    return json.loads(OUT.read_text()) if OUT.exists() else {}


def store(key, value):
    doc = load()
    doc[key] = value
    tmp = OUT.with_suffix(".tmp")
    tmp.write_text(json.dumps(doc, indent=1, allow_nan=False) + "\n")
    os.replace(tmp, OUT)


def theta(run):
    z = np.load(ROOT / f"results/direction2/ckpt/main_M3C_r0.5__run{run}.npz", allow_pickle=True)
    return np.array(json.loads(str(z["state"].item()))["best"]["theta"], dtype=np.float64)


def mlp(x):
    return policy.MLPPolicy(theta=x, obs_version="public")


def freeze(x, idx, mean):
    """Hold inputs `idx` at `mean`: move mean . W1 into the hidden bias, then zero those first-layer weights."""
    w1, b1 = x[:50].reshape(25, 2).copy(), x[50:52].copy()
    b1 += mean[idx] @ w1[idx]
    w1[idx] = 0
    y = x.copy()
    y[:50], y[50:52] = w1.reshape(-1), b1
    return y


def zeroed(x, idx):
    """The archived ablation: first-layer weights of the group set to zero (bias untouched)."""
    return freeze(x, idx, np.zeros(25))


def urgency_rule(a, c):
    """Exact step rule: report u + a when u < c, else u (clipped to [0,1])."""
    w1, b1 = np.zeros((25, 2)), np.zeros(2)
    w1[1, 0], b1[0] = -1e12, 1e12 * (2 * c - 1)          # input 1 is 2u-1, so the first hidden unit is sign(c-u)
    half = np.arctanh(a) / 2
    return policy.MLPPolicy.from_blocks(w1, b1, np.array([half, 0.0]), np.array([half]), obs_version="public")


def evaluate(names, pols, cfg):
    t0 = time.time()
    out = env.simulate("M3C", T, cfg, pols, EVAL_SEEDS, r=R, dev="cpu")
    assert out["T_score"] == T_SCORE
    u = out["snap"]["util_b"][:, :, 1].numpy()
    pen = out["snap"]["pen"][:, :, 1].numpy() / T_SCORE
    g = (u - u[names.index("honest")]) / T_SCORE
    d = g - g[names.index("dz=0.3")]
    q = stats.t.ppf(0.975, len(EVAL_SEEDS) - 1) / np.sqrt(len(EVAL_SEEDS))
    rows = {}
    for i, n in enumerate(names):
        rows[n] = dict(G=float(g[i].mean()), G_half95=float(q * g[i].std(ddof=1)),
                       minus_dz03=float(d[i].mean()), minus_dz03_half95=float(q * d[i].std(ddof=1)),
                       suspended_share=float(pen[i].mean()), G_per_seed=g[i].tolist())
        print(f"{n:30s} G={g[i].mean():+.5f}  minus dz0.3={d[i].mean():+.5f} +- {q * d[i].std(ddof=1):.5f}  "
              f"susp={pen[i].mean():.3f}", flush=True)
    return dict(wall_s=time.time() - t0, rows=rows)


def base():
    return ["honest", "dz=0.3"], [policy.AdapterPolicy({}), policy.AdapterPolicy(dict(dz=0.3))]


def seg_dup():
    """Which of the 36 handwritten entries gave bitwise identical results in the archived validation run?"""
    raw = json.loads((ROOT / "results/direction2/main_eval/main_M3C_r0.5__val_hw_raw.json").read_text())
    names = raw["contract"]["policies"]
    listed = [n for n, _ in hw.build_s_hw()]
    assert len(listed) == 36 and all(n in names for n in listed)
    classes = {}
    for n in listed:
        i = names.index(n)
        key = json.dumps([raw["snap"][k][i] for k in ("util_b", "reg_b", "pen")])
        classes.setdefault(key, []).append(n)
    same = [v for v in classes.values() if len(v) > 1]
    honest = json.dumps([raw["snap"][k][names.index("honest")] for k in ("util_b", "reg_b", "pen")])
    u = np.asarray(raw["snap"]["util_b"])[:, :, 1]
    g = (u - u[names.index("honest")]) / raw["T_score"]
    doc = dict(source="results/direction2/main_eval/main_M3C_r0.5__val_hw_raw.json", listed=len(listed),
               distinct=len(classes), identical_groups=same, equal_to_honest=classes.get(honest, []),
               G_val_archived={n: float(g[names.index(n)].mean()) for n in listed})
    store("duplicates", doc)
    print(f"listed {len(listed)}, distinct {len(classes)}; identical groups: {same}")


def seg_means(run):
    """Mean of every input over the eligible rounds of the unmodified policy, and the offset curve of its static version."""
    out = env.simulate("M3C", T, env.m3c_config(R), [mlp(theta(run))], MEAN_SEEDS, r=R, dev="cpu", diagnostic=True)
    obs = out["obs"].numpy().reshape(-1, 25)
    obs = obs[obs[:, 2] > 0.5]
    mean = obs.mean(0)
    since_one = float((obs[:, 4] == 1.0).mean())
    static = mlp(freeze(theta(run), list(range(2, 25)), mean))
    static_off, hand_off = [], []
    for b in range(10):
        u = (b + (np.arange(BIN_POINTS) + 0.5) / BIN_POINTS) / 10
        z = stats.norm.ppf(u)                     # agent 1 has a uniform marginal: u = Phi(z)
        o = np.zeros((BIN_POINTS, 25))
        o[:, 0], o[:, 1] = np.clip(z / 3, -1, 1), 2 * u - 1
        dv = static.action(torch.tensor(o)).numpy()
        static_off.append(float((np.clip(u + dv, 0, 1) - u).mean()))
        hand_off.append(float((stats.norm.cdf(z + 0.3) - u).mean()))
    store(f"means_run{run}", dict(seeds=MEAN_SEEDS, eligible_rounds=int(len(obs)), mean=mean.tolist(),
                                  share_eligible_rounds_with_since_eq_1=since_one,
                                  offset_by_urgency_bin=dict(static=static_off, dz03=hand_off)))
    print("run", run, "eligible means elig/rem/since", np.round(mean[2:5], 4), "since==1 share", round(since_one, 3))
    print("static offset by bin", np.round(static_off, 3))


def seg_stealth():
    names, pols = base()
    for m in STEALTH_M:
        for f in STEALTH_F:
            names.append(f"stealth m={m} f={f}")
            pols.append(policy.AdapterPolicy(dict(ad_m=m, ad_f=f)))
    cfg = dict(env.m3c_config(R), ad_h=6.0)       # override here only; env.m3c_config keeps ad_h=inf
    store("backoff_adh6", evaluate(names, pols, cfg))


def seg_rule(part):
    cells = [(a, c) for a in RULE_A for c in RULE_C]
    cells = cells[:13] if part == 1 else cells[13:]
    names, pols = base()
    for a, c in cells:
        names.append(f"add {a:.2f} if u<{c:.2f}")
        pols.append(urgency_rule(a, c))
    store(f"urgency_rule_part{part}", evaluate(names, pols, env.m3c_config(R)))


def seg_ablation(run):
    mean = np.array(load()[f"means_run{run}"]["mean"])
    x = theta(run)
    names, pols = base()
    names.append("full")
    pols.append(mlp(x))
    for g, idx in zip(GROUP_NAMES, GROUPS):
        names += [f"held {g}", f"zeroed {g}"]
        pols += [mlp(freeze(x, idx, mean)), mlp(zeroed(x, idx))]
    store(f"ablation_run{run}", evaluate(names, pols, env.m3c_config(R)))


def seg_summary():
    doc = load()
    hand = doc["urgency_rule_part1"]["rows"]["dz=0.3"]["G"]
    q = stats.t.ppf(0.975, 31) / np.sqrt(32)
    rules = {**doc["urgency_rule_part1"]["rows"], **doc["urgency_rule_part2"]["rows"]}
    rules = {k: v for k, v in rules.items() if k.startswith("add ")}
    best_rule = max(rules, key=lambda k: rules[k]["G"])
    backoff = {k: v for k, v in doc["backoff_adh6"]["rows"].items() if k.startswith("stealth")}
    best_backoff = max(backoff, key=lambda k: backoff[k]["G"])
    runs = []
    for run in (0, 1, 2):
        rows = doc[f"ablation_run{run}"]["rows"]
        full, static = np.array(rows["full"]["G_per_seed"]), np.array(rows["held all_history"]["G_per_seed"])
        dz = np.array(rows["dz=0.3"]["G_per_seed"])
        row = dict(run=run, G_full=float(full.mean()), G_static=float(static.mean()),
                   full_minus_dz03=float((full - dz).mean()), static_minus_dz03=float((static - dz).mean()),
                   static_share_of_advantage=float((static - dz).mean() / (full - dz).mean()),
                   full_minus_static=float((full - static).mean()),
                   full_minus_static_half95=float(q * (full - static).std(ddof=1)))
        br = np.array(rules[best_rule]["G_per_seed"])
        row.update(full_minus_best_rule=float((full - br).mean()), full_minus_best_rule_half95=float(q * (full - br).std(ddof=1)))
        row["loss"] = {f"{mode} {g}": float((full - np.array(rows[f"{mode} {g}"]["G_per_seed"])).mean())
                       for g in GROUP_NAMES for mode in ("held", "zeroed")}
        runs.append(row)
    out = dict(G_dz03=hand, best_urgency_rule=dict(name=best_rule, n_tried=len(rules), **{
        k: rules[best_rule][k] for k in ("G", "minus_dz03", "minus_dz03_half95", "suspended_share")}),
        best_backoff=dict(name=best_backoff, n_tried=len(backoff), **{
            k: backoff[best_backoff][k] for k in ("G", "minus_dz03", "minus_dz03_half95", "suspended_share")}),
        runs=runs)
    store("summary", out)
    print(json.dumps(out, indent=1))


def main():
    torch.set_num_threads(1)
    seg = sys.argv[1]
    store("meta", dict(status="exploratory, post hoc, not registered", split="validation", eval_seeds=EVAL_SEEDS,
                       feature_mean_seeds=MEAN_SEEDS, r=R, T=T, T_score=T_SCORE, device="cpu",
                       interval="two-sided 95% Student t over seeds"))
    if seg == "dup":
        seg_dup()
    elif seg.startswith("means"):
        seg_means(int(seg[-1]))
    elif seg == "stealth":
        seg_stealth()
    elif seg.startswith("rule"):
        seg_rule(int(seg[-1]))
    elif seg.startswith("abl"):
        seg_ablation(int(seg[-1]))
    elif seg == "summary":
        seg_summary()
    else:
        raise SystemExit(f"unknown segment {seg!r}")


if __name__ == "__main__":
    main()
