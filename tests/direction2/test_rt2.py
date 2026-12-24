"""RT2 (docs/direction2/design/rt2.md): the pre-run checks of section 8 and the selection flow on synthetic data.  CPU only."""
import copy
import getpass
import json
import math
import os
from pathlib import Path
import re
import shutil
import socket
import subprocess

import numpy as np
import pytest
import torch

from arbitration.rl import env, graphsim, policy
from scripts import hw2
from scripts import report_rt2
from scripts import rt2
from scripts import rt2_lib as L

torch.set_num_threads(1)
ROOT = Path(__file__).resolve().parents[2]


# ------------------------------------------------------------------------------------------------ helpers
@pytest.fixture
def mode(tmp_path):
    """Rehearsal mode writing into a temporary directory; MODE is restored afterwards."""
    old = dict(rt2.MODE)
    rt2.MODE.update(dry=True, device="cpu", out=str(tmp_path), start=None, yield_check=False, unlocked=False)
    yield tmp_path
    rt2.MODE.clear()
    rt2.MODE.update(old)


def fake_manifest(**over):
    P = copy.deepcopy(rt2.DRY_PARAMS)
    P.update(over)
    return dict(seeds={k: rt2.block_seeds(k, dry=True) for k in rt2.BLOCKS}, params=P, sha256="test", dry=True, lanes=1)


def same(a, b):
    a, b = np.ascontiguousarray(np.asarray(a, float)), np.ascontiguousarray(np.asarray(b, float))
    return a.shape == b.shape and a.tobytes() == b.tobytes()


def fake_smoke(**over):
    """A smoke record that passes the freeze gate (the measurement itself is tested separately)."""
    rec = dict(dry=True, device="cpu", passed=True, graph_equals_eager=True, zero_extension_bitwise=True,
               code_sha256=rt2.code_shas(), lanes=1)
    rec.update(over)
    return rt2.seal(rec)


def names_machine_or_account(text):
    found = [n for n in (socket.gethostname(), getpass.getuser()) if re.search(rf"(?<![A-Za-z0-9]){re.escape(n)}(?![A-Za-z0-9])", text)]
    return found + ([str(Path.home())] if str(Path.home()) in text else [])


CFG = L.setting(.5, 6.0, 300.0)
STAR = lambda: hw2.curve2_policy(.16, .8, .105, .02).theta


def noisy(kind, seed):
    return rt2.smoke_entries(kind, 1, seed=seed)[0]


# ------------------------------------------------------------------------------------------------ 1-2 boundary
def test_bisection_equals_linear_scan():
    rng = np.random.default_rng(1)
    edges = [(40, 40), (40, 55), (400, 390), (400, 400), (401, 400), (60, 401), (401, 401), (41, 40)]
    edges += [(int(a), int(min(401, max(40, a + d)))) for a, d in zip(rng.integers(40, 401, 200), rng.integers(-15, 16, 200))]
    for coarse_edge, full_edge in edges:                     # feasible iff i >= edge; 401 = never feasible
        full = lambda i: i >= full_edge
        got = L.lowest_feasible(lambda i: i >= coarse_edge, full)
        scan = next((i for i in range(40, 401) if full(i)), None)
        assert got == scan, (coarse_edge, full_edge)


def test_bisection_uses_h_bounds_only():
    asked = []
    L.lowest_feasible(lambda i: asked.append(i) or i >= 123, lambda i: asked.append(i) or i >= 130)
    assert min(asked) >= 40 and max(asked) <= 400


def test_feasibility_boundary_values():
    lim_r, lim_a = rt2.PARAMS["boundary"]["lim_regret"], rt2.PARAMS["boundary"]["lim_alpha"]
    assert (lim_r, lim_a) == (.0017, .0085)
    assert L.honest_feasible([lim_r] * 4, [lim_a] * 4, lim_r, lim_a)["feasible"]
    assert not L.honest_feasible([lim_r + 1e-9] * 4, [lim_a] * 4, lim_r, lim_a)["feasible"]
    assert not L.honest_feasible([lim_r] * 4, [lim_a + 1e-9] * 4, lim_r, lim_a)["feasible"]
    x = [0.0, .001, .002, .001]                              # the upper bound, not the mean, decides
    assert not L.honest_feasible(x, [0] * 4, float(np.mean(x)), 1.0)["feasible"]
    assert L.honest_feasible(x, [0] * 4, L.bounds(x)[2], 1.0)["feasible"]


def test_boundary_stage_matches_pointwise_scan(mode, monkeypatch):
    """The stage with a fake simulator: suspension excess falls with h, so the answer is the first feasible grid point."""
    m = fake_manifest()
    m["params"]["boundary"].update(kappas=[.2], Ls=[1500.0])
    true_i = 137

    class Fake:
        def honest(self, cfg, sd, T, purpose, be):
            n, ts = len(sd), T - m["params"]["exclude"]
            i = round(cfg["tol"] * 10)
            bad = .02 if (cfg["kref"] == .2 and i < true_i) else 0.0
            return dict(reg=np.zeros(n), alpha=np.full(n, bad * ts), file="x")

    released = []

    class Lane:
        def release(self):
            released.append(1)

    monkeypatch.setattr(rt2, "read_stage", lambda *a: None)
    rt2.stage_boundary(m, Fake(), Lane())
    assert len(released) >= 5                                 # one release per probe
    rec = rt2.read_sealed(rt2.stage_path("boundary"))
    assert "need not be the lowest" in rec["h_semantics"]
    g = rec["groups"][0]
    assert g["h"] == true_i / 10 and not g["excluded"] and g["cfg"]["tol"] == true_i / 10


# ------------------------------------------------------------------------------------------------ 3 the curve network
def test_hidden8_curve_equals_formula_pointwise():
    u = np.linspace(1e-6, 1 - 1e-6, 4001)
    th = L.pad8(STAR())
    assert th.size == 217 and set(np.nonzero(th)[0]) <= set(L.B_FREE) and len(L.B_FREE) == 25
    assert np.abs(L.curve_d(th, u) - hw2.curve2_formula(u, .16, .8, .105, .02)).max() < 1e-12
    assert same(L.b_full(th[L.B_FREE]), th)
    pol = L.make_policy(L.entry("c", "mlp8", theta=th))      # other inputs have no effect
    rng = np.random.default_rng(0)
    o = rng.uniform(-1, 1, (64, 25))
    o2 = rng.uniform(-1, 1, (64, 25))
    o2[:, 1] = o[:, 1]
    assert same(pol.action(torch.from_numpy(o)), pol.action(torch.from_numpy(o2)))


def test_b_start_fits():
    b = L.b_start_thetas()
    u = L.fit_grid(500)
    assert b["zshift"]["rmse"] < 2e-3 and b["run0curve"]["rmse"] < 2e-3
    assert np.sqrt(np.mean((L.curve_d(b["zshift"]["theta"], u) - L.zshift_d(u)) ** 2)) < 2e-3
    for k in b:
        assert set(np.nonzero(b[k]["theta"])[0]) <= set(L.B_FREE)


# ------------------------------------------------------------------------------------------------ 4 zero-weight extension
def test_zero_weight_extension_is_bitwise():
    base = [noisy("mlp", 1), noisy("mlp", 2)]
    ext = [L.entry(e["name"], "direct", theta=L.embed_direct(e["theta"])) for e in base]
    a = L.run_batch(CFG, base, [0, 1, 2, 3], 1500, 1200, "cpu")
    b = L.run_batch(CFG, ext, [0, 1, 2, 3], 1500, 1200, "cpu")
    assert all(same(a[k], b[k]) for k in a)
    feas = [L.entry(e["name"], "feas", theta=e["theta"]) for e in ext]      # same network through the belief simulator
    c = L.run_batch(CFG, feas, [0, 1, 2, 3], 1500, 1200, "cpu", grid=33)
    assert all(same(a[k], c[k]) for k in a)
    padded = [L.entry("p", "mlp8", theta=L.pad8(STAR()))]
    d = L.run_batch(CFG, padded, [0, 1], 800, 600, "cpu")
    e = L.run_batch(CFG, [L.entry("s", "mlp", theta=STAR())], [0, 1], 800, 600, "cpu")
    assert all(same(d[k], e[k]) for k in d)


def test_feas_weights_on_the_belief_change_the_result():
    th = L.embed_direct(STAR()).reshape(-1)
    th2 = th.copy()
    th2[25 * 4 + 2] = 5.0                                    # S -> hidden unit 2
    th2[27 * 4 + 4 + 2] = -0.5                               # hidden unit 2 -> output
    a = L.run_batch(CFG, [L.entry("a", "feas", theta=th)], [0, 1], 800, 600, "cpu", grid=33)
    b = L.run_batch(CFG, [L.entry("b", "feas", theta=th2)], [0, 1], 800, 600, "cpu", grid=33)
    assert not same(a["util_b"], b["util_b"])


# ------------------------------------------------------------------------------------------------ 5 the belief over S
def public_state(u, won, since, smt=-1.0, v_prev=.5):
    t = lambda x: torch.tensor([float(x)], dtype=torch.float64)
    won_hist = torch.zeros(1, 8, dtype=torch.float64)
    won_hist[0, 0] = float(won)
    return L.obsmod.PublicState(z=t(0), u=t(u), susp_minus_t=t(smt), since_rounds=t(since), won_hist=won_hist,
                                d_hist=torch.zeros(1, 8, dtype=torch.float64), v_prev=t(v_prev))


@pytest.mark.parametrize("h", [2.0, 6.0])
def test_belief_matches_monte_carlo(h):
    from scipy.stats import norm
    rng = np.random.default_rng(3)
    p, kappa, r, n = .3, .2, .5, 200_000
    sd = math.sqrt(1 - r * r)
    cfg = dict(p=p, tol=h, L=300.0, kref=kappa)
    b = L.BeliefBuilder(r, cfg, 257, (1,))
    S, alive = np.zeros(n), np.ones(n, bool)
    pend = None
    for t in range(60):
        won = rng.random() < .7
        e = rng.normal(-.3, 1.0)
        b.step(public_state(norm.cdf(e * sd), won, since=math.inf))
        if pend is not None and pend[0]:                     # the previous round's win settles with probability p
            coin = rng.random(n) < p
            S = np.where(coin, np.maximum(S - pend[1] - kappa, 0.0), S)
            alive &= S <= h                                  # the history says: no suspension
        if t > 1:
            assert abs(float(b.feat[0]) * h - S[alive].mean()) < .02, (t, float(b.feat[0]) * h, S[alive].mean())
        pend = (won, e)
    assert alive.sum() > 5000
    assert float(b.m.sum()) == pytest.approx(1.0, abs=1e-12)
    b.step(public_state(.5, False, since=0.0))               # suspended during the last round
    assert float(b.feat[0]) == 0.0 and float(b.m[0, 0]) == 1.0


@pytest.mark.parametrize("h,kappa", [(12.0, .2), (40.0, .1)])
def test_belief_grid_error(h, kappa):
    """The registered 129-point grid against 1025 points: E[S]/h differs by < .003 along random histories."""
    cfg = dict(p=.1, tol=h, L=2500.0, kref=kappa)
    coarse, fine = L.BeliefBuilder(.5, cfg, rt2.PARAMS["belief_grid"], (8,)), L.BeliefBuilder(.5, cfg, 1025, (8,))
    rng, z, worst = np.random.default_rng(0), torch.zeros(8, dtype=torch.float64), 0.0
    for _ in range(500):
        won = torch.zeros(8, 8, dtype=torch.float64)
        won[:, 0] = torch.from_numpy((rng.random(8) < .5).astype(float))
        state = L.obsmod.PublicState(z=z, u=torch.from_numpy(rng.uniform(.0005, .6, 8)), susp_minus_t=z - 1,
                                     since_rounds=z + math.inf, won_hist=won, d_hist=torch.zeros(8, 8, dtype=torch.float64),
                                     v_prev=torch.from_numpy(rng.uniform(.3, .999, 8)))
        coarse.step(state)
        fine.step(state)
        worst = max(worst, float((coarse.feat - fine.feat).abs().max()))
    assert float(fine.feat.max()) > .1 and worst < .003


def test_belief_skips_wins_settled_while_suspended():
    b = L.BeliefBuilder(.5, dict(p=1.0 - 1e-9, tol=6.0, L=300.0, kref=.2), 65, (1,))
    b.step(public_state(.01, True, since=5.0, smt=+10.0))    # this round the liar is not eligible
    b.step(public_state(.5, False, since=6.0, smt=+9.0))
    assert float(b.feat[0]) == 0.0


def test_belief_shift_conserves_the_mass_below_h():
    m = torch.rand(5, 17, dtype=torch.float64)
    m /= m.sum(1, keepdim=True)
    d = torch.tensor([0.0, .3, -2.5, 40.0, -40.0], dtype=torch.float64)
    out = L.belief_shift(m, d, torch.arange(17))
    for i in range(5):
        x = np.maximum(np.arange(17) - float(d[i]), 0)
        keep = x <= 16
        assert float(out[i].sum()) == pytest.approx(float(m[i].numpy()[keep].sum()), abs=1e-12)
        assert float((out[i] * torch.arange(17)).sum()) == pytest.approx(float((m[i].numpy() * x)[keep].sum()), abs=1e-9)


def record_beliefs(monkeypatch):
    rows = []
    real = L.BeliefBuilder.step

    def step(self, state):
        o = real(self, state)
        rows.append((state.S.clone(), self.feat.clone(), o.clone()))
        return o

    monkeypatch.setattr(L.BeliefBuilder, "step", step)
    return rows


def test_belief_is_calibrated_against_the_simulator(monkeypatch):
    """Average of (true S - E[S]) over simulated rounds is zero, overall and in the upper half of the belief."""
    rows = record_beliefs(monkeypatch)
    cfg = L.setting(.2, 4.0, 200.0)
    th = L.embed_direct(STAR())
    L.run_batch(cfg, [L.entry("f", "feas", theta=th)], list(range(96)), 2500, 2000, "cpu", grid=129)
    true = torch.stack([r[0] for r in rows]).numpy()         # S / h, for comparison only
    est = torch.stack([r[1] for r in rows]).numpy()
    assert est.mean() > .1 and (true - est).std() > .05
    for mask in (np.ones_like(est, bool), est > np.median(est)):
        per_seed = np.array([(true[:, j] - est[:, j])[mask[:, j]].mean() for j in range(true.shape[1])])
        se = per_seed.std(ddof=1) / math.sqrt(len(per_seed))
        assert abs(per_seed.mean()) < 4 * se + .003, (per_seed.mean(), se)


# ------------------------------------------------------------------------------------------------ 6 no leak of the audits
def test_feas_observation_ignores_which_round_was_audited(monkeypatch):
    """Other audit draws, same suspensions (none): the observation is bitwise the same although the true S differs."""
    cfg = L.setting(.5, 40.0, 300.0)
    th = L.embed_direct(STAR())                              # a mild liar, never suspended at h = 40
    th[25 * 4 + 2] = 5.0                                     # ... whose report depends on the belief
    th[27 * 4 + 4 + 2] = -0.5
    runs = []
    real = env._draw_block
    for shift in (0.0, 0.37):
        with monkeypatch.context() as mp:
            mp.setattr(env, "_draw_block", lambda g, d, shift=shift: (lambda E, Ua, Rn, Rx: (E, (Ua + shift) % 1.0, Rn, Rx))(*real(g, d)))
            rows = record_beliefs(mp)
            res = L.run_batch(cfg, [L.entry("f", "feas", theta=th)], list(range(16)), 900, 700, "cpu", grid=65)
            runs.append((torch.stack([r[0] for r in rows]), torch.stack([r[2] for r in rows]), res))
    (s0, o0, r0), (s1, o1, r1) = runs
    assert not same(s0, s1)                                   # the audits really changed
    assert r0["pen"][..., 1].sum() == 0 == r1["pen"][..., 1].sum()      # premise: the suspensions are the same (none)
    assert same(o0, o1) and all(same(r0[k], r1[k]) for k in r0)
    assert float(o0[..., 26].abs().max()) == 0.0              # audited_last is cleared


def test_belief_builder_reads_no_private_field():
    """Same public fields, other true S and audit flags: the same observation."""
    outs = []
    for true_s, audited in ((0.0, 0.0), (0.9, 1.0)):
        b = L.BeliefBuilder(.5, dict(p=.5, tol=6.0, L=300.0, kref=.2), 33, (1,))
        rows = []
        for t, u in enumerate((.01, .9, .02, .5)):
            pub = public_state(u, True, since=math.inf)
            state = L.obsmod.AnnouncedState(**{n: getattr(pub, n) for n in L.obsmod.public_state_fields()},
                                            S=torch.tensor([true_s], dtype=torch.float64),
                                            audited_last=torch.tensor([audited], dtype=torch.float64))
            rows.append(b.step(state))
        outs.append(torch.stack(rows))
    assert same(outs[0], outs[1]) and outs[0].shape[-1] == L.C_F and float(outs[0][..., 25].abs().max()) > 0


# ------------------------------------------------------------------------------------------------ graph stepping
def test_emulated_graph_is_bitwise_equal():
    for kind in ("mlp8", "direct", "feas", "ablate"):
        ents = rt2.smoke_entries(kind, 2)
        a = L.run_batch(CFG, ents, [0, 1], 1100, 900, "cpu", grid=33)
        gs = graphsim.GraphSim(K=16, capture=False)
        b = L.run_batch(CFG, ents, [0, 1], 1100, 900, "cpu", gs, grid=33)
        assert gs.stats["replays"] > 0
        assert all(same(a[k], b[k]) for k in a), kind


def test_ablation_removes_only_the_high_urgency_under_report():
    th = L.pad8(STAR())
    u = np.linspace(.001, .999, 999)
    assert (L.curve_d(th, u)[u > .97] < 0).all()
    base = L.run_batch(CFG, [L.entry("c", "mlp8", theta=th)], [0, 1, 2, 3], 1500, 1200, "cpu")
    abl = L.run_batch(CFG, [L.entry("a", "ablate", theta=th)], [0, 1, 2, 3], 1500, 1200, "cpu")
    assert not same(base["util_b"], abl["util_b"])
    pos = L.pad8(hw2.curve_policy(.16, .8, .1).theta)        # never negative: the ablation changes nothing
    a = L.run_batch(CFG, [L.entry("c", "mlp8", theta=pos)], [0, 1], 800, 600, "cpu")
    b = L.run_batch(CFG, [L.entry("a", "ablate", theta=pos)], [0, 1], 800, 600, "cpu")
    assert all(same(a[k], b[k]) for k in a)


# ------------------------------------------------------------------------------------------------ pool and settings
def test_starting_pool_contents():
    pool = L.starting_pool()
    names = [n for e in pool for n in [e["name"], *e["aliases"]]]
    assert len(names) == len(set(names))
    count = lambda t: sum(n.startswith(t) for n in names)
    assert count("scan|") == 160 and count("hw|") == 36 and count("zshift|") == 8 and count("e1v2_") == 9
    assert count("ea1_") == 15 and count("ea2_") == 17 and count("explore_") == 3 and {"run0", "run1", "run2", "a_star", "hw2_star"} <= set(names)
    assert len({e["hash"] for e in pool}) == len(pool) and all(L.entry_hash(e) == e["hash"] for e in pool)
    assert sum("hw36" in e["tags"] for e in pool) >= 30
    assert all(not (e["learned"] and e["curve"]) for e in pool)


def test_adapter_rows_back_off_at_the_setting_h():
    assert L.sim_cfg(L.setting(.2, 12.0, 2500.0))["ad_h"] == 12.0
    e = L.entry("s", "scols", scols=dict(ad_m=.35, ad_f=.3))
    a = L.run_batch(L.setting(.5, 6.0, 300.0), [e], list(range(8)), 1500, 1200, "cpu")
    b = L.run_batch(dict(L.setting(.5, 6.0, 300.0), tol=40.0), [e], list(range(8)), 1500, 1200, "cpu")
    assert not same(a["util_b"], b["util_b"])


def test_honest_mlp_equals_honest_adapter():
    a = L.run_batch(CFG, [L.honest_entry()], [0, 1], 800, 600, "cpu")
    b = L.run_batch(CFG, [L.entry("h", "scols", scols={})], [0, 1], 800, 600, "cpu")
    assert all(same(a[k], b[k]) for k in a)


# ------------------------------------------------------------------------------------------------ seeds
def test_seed_blocks_and_stage_mismatch(mode):
    rt2.MODE["dry"] = False
    m = dict(seeds={k: rt2.block_seeds(k) for k in rt2.BLOCKS})
    assert m["seeds"]["DS"][0] == 122_000_000 and m["seeds"]["TEST"][-1] == 122_401_023 and len(m["seeds"]["AT"]) == 1000
    for purpose, block in rt2.PURPOSE_BLOCK.items():
        if purpose == "test":
            continue
        assert rt2.guard(m, m["seeds"][block][:3], purpose) == block
        for other in rt2.BLOCKS:
            if other != block:
                with pytest.raises(ValueError):
                    rt2.guard(m, m["seeds"][other][:3], purpose)
    with pytest.raises(ValueError, match="locked"):
        rt2.guard(m, m["seeds"]["TEST"][:3], "test")
    for bad in ([], [122_000_000, 122_000_000], [5]):
        with pytest.raises(ValueError):
            rt2.guard(m, bad, "boundary")
    with pytest.raises(ValueError):
        rt2.guard(m, m["seeds"]["DS"][:1], "nonsense")
    official = set().union(*({s + o for s in rt2.block_seeds(k) for o in (0, 10 ** 6, 2 * 10 ** 6, 3 * 10 ** 6)} for k in rt2.BLOCKS))
    rehearsal = {s for k in rt2.BLOCKS for s in rt2.block_seeds(k, dry=True)}
    assert max(rehearsal) < 1000 and not official & rehearsal


def test_official_seed_audit_is_clean():
    blocks = {k: rt2.block_seeds(k, dry=False) for k in rt2.BLOCKS}
    a = rt2.seed_audit(blocks)
    assert a["report"]["intersection"] == 0 and a["report"]["new_expanded"] == 4 * (1024 + 1000 + 256 + 1024 + 1024)
    assert not names_machine_or_account(json.dumps(a))


def test_training_block_rules():
    m = fake_manifest()
    pool = m["seeds"]["AT"]
    task = rt2.make_task(m, "short", "curve", CFG, np.zeros(55))
    assert rt2.training_seeds(m, task, 3) == rt2.e1.rotating(pool, 1, 3, task["n_S"])
    full = rt2.make_task(m, "full", "r2", CFG, np.zeros(55))
    assert rt2.training_seeds(m, full, 3) == rt2.ea1.train_block(pool, 2, 3, full["n_S"], rt2.PERM_SEED_FULL)
    seeds = [s["opt_seed"] for s in rt2.slot_list()]
    assert len(seeds) == len(set(seeds)) == 14


def test_optimizers():
    m = fake_manifest()
    for role, n, kind in (("short", 55, "sep"), ("bcurve", 25, "sep"), ("cfeas", 117, "sep"), ("cdirect", 117, "sep")):
        opt = rt2.make_opt(rt2.make_task(m, role, rt2.STARTS[role][0], CFG, np.zeros(n)))
        assert (opt.n, opt.kind) == (n, kind)
    short = rt2.make_task(fake_manifest(short=rt2.PARAMS["short"]), "short", "honest", CFG, np.zeros(55))
    assert (short["lam"], short["n_S"], short["T_train"], short["gens"], short["val_every"], short["sigma0"]) == (64, 32, 20000, 240, 20, .3)
    assert rt2.PARAMS["long"]["T_train"] == 40000 and rt2.PARAMS["full"]["gens"] == 416 and rt2.PARAMS["full"]["lam"] == 256


# ------------------------------------------------------------------------------------------------ selection flow
def run_rescore(table, adapted, cap=2):
    """table: list of {group: value}, one per number of extra groups adapted so far."""
    trained = []
    res = L.rescore_loop(lambda extras: dict(table[min(len(extras), len(table) - 1)]), adapted, trained.append, cap)
    return res, trained


def test_rescore_lowest_already_adapted():
    res, trained = run_rescore([dict(a=1, b=2, c=3)], {"a", "b"})
    assert res["cstar"] == "a" and trained == [] == res["extras"]


def test_rescore_adapts_an_unadapted_lowest_and_it_may_lose():
    res, trained = run_rescore([dict(a=3, b=1, c=4), dict(a=3, b=5, c=4)], {"a", "c"})
    assert trained == ["b"] and res["cstar"] == "a"


def test_rescore_cap_keeps_cstar_among_the_adapted():
    table = [dict(a=5, b=1, c=2, d=3), dict(a=5, b=9, c=2, d=3), dict(a=5, b=9, c=9, d=3)]
    res, trained = run_rescore(table, {"a"})
    assert trained == ["b", "c"] and res["extras"] == ["b", "c"]
    assert res["iterations"][-1]["lowest"] == "d" and not res["iterations"][-1]["lowest_adapted"]
    assert res["cstar"] == "a"                                # d is lowest but never adapted
    assert len(res["iterations"]) == 3


def test_controls_reuse_an_h_setting_that_is_already_a_group(mode, monkeypatch):
    m = fake_manifest()
    groups = dict(g1=dict(cfg=L.setting(.2, 12.0, 2500.0)), g2=dict(cfg=L.setting(.3, 9.0, 1500.0)))
    got = []
    monkeypatch.setattr(rt2, "included_groups", lambda m: groups)
    monkeypatch.setattr(rt2, "read_stage", lambda m, n: dict(h_group="g2"))
    monkeypatch.setattr(rt2, "pool_after", lambda *a: [])
    monkeypatch.setattr(rt2, "adapted_labels", lambda *a: {L.label(groups["g2"]["cfg"])})
    monkeypatch.setattr(rt2, "short_tasks", lambda m, s, cfg, pool, be: [cfg])
    monkeypatch.setattr(rt2, "run_groups", lambda m, s, g, be: (got.extend(g), ({}, {}))[1])
    rt2.stage_controls(m, None, None)
    assert [name for name, _, _ in got] == [L.label(L.setting(.2, 12.0, 2500.0))]      # only E is trained; H is reused


def test_strongest_and_top_ties_keep_pool_order():
    pairs = [("a", .1), ("b", .3), ("c", .3), ("d", .2)]
    assert L.first_max(pairs)[0] == "b" and [n for n, _ in L.top_n(pairs, 3)] == ["b", "c", "d"]
    with pytest.raises(ValueError):
        L.first_max([("a", float("nan"))])


@pytest.mark.parametrize("d,cost,cell", [(.007, 0.0, 1), (.007, .0021, 2), (.004, 0.0, 3), (.004, .0021, 4)])
def test_four_cells(d, cost, cell):
    out = L.decide_primary([d, d], [cost, cost], [0, 0])
    assert out["cell"] == cell and out["excludes_delta"] == (d < .005)
    assert ("排除" in out["text"]) == (cell == 3)


def test_four_cells_boundaries():
    assert L.decide_primary([.005, .005], [.002, .002], [.01, .01])["cell"] == 3          # delta strict, limits inclusive
    assert not L.decide_primary([.005, .005], [0, 0], [0, 0])["excludes_delta"]
    assert L.decide_primary([.006, .006], [0, 0], [.0101, .0101])["cell"] == 2
    wide = L.decide_primary([-.01, .02], [0, 0], [0, 0])
    assert wide["cell"] == 3 and not wide["excludes_delta"] and wide["text"] == "降幅不足"


def test_cg_rule():
    assert L.cg_stops([.0009, .0009])["stop"] and not L.cg_stops([.001, .001])["stop"]
    d = [0, .0006, 0, .0006]                                  # two-sided upper bound decides
    s = L.two_sided(d)
    assert s["hi"] > L.bounds(d)[2] and L.cg_stops(d, s["hi"] + 1e-9)["stop"] and not L.cg_stops(d, s["hi"])["stop"]


def saturation_run(monkeypatch, gains, rule):
    """gains: chain name -> gain over the last 40 generations of (first run, extended run)."""
    calls, state = [], {}
    monkeypatch.setattr(rt2, "chain_id", lambda t: t["name"])
    monkeypatch.setattr(rt2, "run_lanes", lambda m, s, jobs, lanes: calls.append([(t["name"], g) for t, g in jobs]))
    monkeypatch.setattr(rt2, "chain_saturation",
                        lambda m, cid, gmax, ve: dict(gmax=gmax, saturated=gains[cid][gmax > 240] < .001))
    monkeypatch.setattr(rt2, "sha", lambda p: "s")
    monkeypatch.setattr(rt2, "chain_state", lambda cid: dict(opt=dict(gen=0)))
    monkeypatch.setattr(rt2, "chain_best", lambda s: dict(hash="h", gen=0, G_AS=0.0))

    class S:
        def honest(self, *a):
            return None

    class B:
        def release(self):
            pass

    tasks = [dict(name=n, cfg=CFG, gens=240, val_every=20, role="short") for n in gains]
    info, _ = rt2.run_groups(fake_manifest(), S(), [("g", tasks, rule)], B())
    return calls, info["g"]


def test_saturation_extends_all_three_once(monkeypatch):
    calls, info = saturation_run(monkeypatch, dict(a=(0, 0), b=(.002, .0005), c=(0, 0)), "extend")
    assert calls[1] == [("a", 480), ("b", 480), ("c", 480)] and info["extended"] and not info["possibly_unsaturated"]


def test_saturation_marks_and_never_extends_twice(monkeypatch):
    calls, info = saturation_run(monkeypatch, dict(a=(.002, .002)), "extend")
    assert [c for c in calls if c] == [[("a", 240)], [("a", 480)]] and info["possibly_unsaturated"]
    calls, info = saturation_run(monkeypatch, dict(a=(.002, .002)), "mark")
    assert [c for c in calls if c] == [[("a", 240)]] and info["possibly_unsaturated"] and not info["extended"]


def test_every_chain_budget_can_be_judged_for_saturation():
    for P in (rt2.PARAMS, rt2.DRY_PARAMS):
        for role in ("short", "long", "full"):
            b = P[role]
            gens = [*range(0, b["gens"] + 1, b["val_every"]), b["gens"]]
            L.saturation([(g, 0.0) for g in gens], b["val_every"], b["gens"], P["sat_threshold"])


def test_saturation_window():
    traj = [(g, .01) for g in range(0, 241, 20)]
    assert L.saturation(traj, 20, 240, .001)["saturated"]
    traj[-2] = (220, .011)
    assert not L.saturation(traj, 20, 240, .001)["saturated"]
    traj[-2], traj[-4] = (220, .01), (180, .02)
    assert L.saturation(traj, 20, 240, .001)["saturated"]


# ------------------------------------------------------------------------------------------------ resume / lanes / cache
def tiny_manifest():
    m = fake_manifest(T_val=200, exclude=100)
    m["params"]["short"].update(lam=4, n_S=2, T_train=200, gens=3, val_every=1)
    return m


def stripped(state):
    return json.dumps(dict(state, sha256=None, curve=[{k: v for k, v in c.items() if k != "wall_s"} for c in state["curve"]]),
                      sort_keys=True)


def test_resume_is_bitwise_and_lanes_equal_one_lane(mode, monkeypatch):
    m = tiny_manifest()
    tasks = [rt2.make_task(m, "short", s, CFG, STAR() if s != "honest" else np.zeros(55)) for s in rt2.STARTS["short"]]
    states = []
    for sub, lanes, stops in (("one", 1, (3,)), ("resumed", 1, (1, 3)), ("three", 3, (3,))):
        rt2.MODE["out"] = str(mode / sub)
        store = rt2.Store(m)
        for stop in stops:
            rt2.run_lanes(m, rt2.Store(m) if stop != stops[0] else store, [(t, stop) for t in tasks], lanes)
        states.append([stripped(rt2.chain_state(rt2.chain_id(t))) for t in tasks])
    assert states[0] == states[1] == states[2]
    assert len(json.loads(states[0][0])["records"]) == 4
    other = rt2.make_task(m, "short", "run0", CFG, np.zeros(55))
    with pytest.raises(ValueError, match="resumed under another"):
        rt2.run_chain(m, rt2.Store(m), other, rt2.make_backend(), 3)


def test_store_caches_and_detects_tampering(mode, monkeypatch):
    m = tiny_manifest()
    e = [L.entry("s", "mlp", theta=STAR()), L.entry("h", "scols", scols=dict(dz=.3))]
    sd = m["seeds"]["AS"]
    store = rt2.Store(m)
    g1 = store.gains(CFG, e, sd, 200, "val", rt2.make_backend())
    monkeypatch.setattr(rt2, "simulate_one", lambda *a: pytest.fail("a cached evaluation was run again"))
    g2 = rt2.Store(m).gains(CFG, e, sd, 200, "val", None)
    assert all(same(a, b) for a, b in zip(g1, g2))
    victim = sorted((mode / "evals").glob("*/*.json"))[0]
    rec = json.loads(victim.read_text())
    rec["u1"][0][0] += 1.0
    victim.write_text(json.dumps(rec))
    with pytest.raises(ValueError, match="checksum"):
        rt2.Store(m).gains(CFG, e, sd, 200, "val", None)


def test_budget_and_yield_stop(mode, monkeypatch):
    rt2.MODE.update(start=0.0, max_hours=1.0)
    with pytest.raises(rt2.BudgetStop):
        rt2.check_limits()
    rt2.MODE.update(start=None, yield_check=True)
    monkeypatch.setattr(rt2.ea1, "foreign_gpu_pids", lambda: [1])
    rt2._YIELD.update(last=0.0, hit=False)
    with pytest.raises(rt2.YieldStop):
        rt2.check_limits()
    rt2._YIELD.update(last=0.0, hit=False)


# ------------------------------------------------------------------------------------------------ 7-9 locks and ledgers
def test_test_block_is_closed_until_the_selection_is_committed(mode, monkeypatch):
    rt2.MODE["dry"] = False
    m = dict(fake_manifest(), dry=False)
    monkeypatch.setattr(rt2, "simulate_mixed", lambda *a: pytest.fail("TEST was read"))
    with pytest.raises(ValueError, match="missing"):
        rt2.stage_test(m, None)
    (mode / "selection_frozen.json").write_text(json.dumps(dict(manifest_sha256="test", stage_sha256={}, settings={})))
    (mode / "freeze_record.json").write_text(json.dumps(dict(manifest_sha256="test", selection_sha256=rt2.sha(mode / "selection_frozen.json"))))
    monkeypatch.setattr(rt2, "committed_clean", lambda p: False)
    with pytest.raises(ValueError, match="commit before the test"):
        rt2.stage_test(m, None)
    assert not rt2.MODE["unlocked"] and not (mode / "test").exists()
    (mode / "freeze_record.json").write_text(json.dumps(dict(manifest_sha256="test", selection_sha256="other")))
    monkeypatch.setattr(rt2, "committed_clean", lambda p: True)
    with pytest.raises(ValueError, match="differs from its freeze record"):
        rt2.stage_test(m, None)


def test_one_shot_marker(mode, monkeypatch):
    rt2.MODE["dry"] = False
    monkeypatch.setattr(rt2, "git", lambda *a: str(mode))
    m = dict(dry=False)
    rt2.one_shot_marker(m, "sel1")
    (mode / "test").mkdir()
    (mode / "test" / "ledger.json").write_text("{}")
    rt2.one_shot_marker(m, "sel1")                            # resume of the same registered test
    with pytest.raises(ValueError, match="another selection"):
        rt2.one_shot_marker(m, "sel2")
    (mode / "test" / "ledger.json").unlink()
    with pytest.raises(ValueError, match="never silently repeat"):
        rt2.one_shot_marker(m, "sel1")


@pytest.mark.parametrize("folder", ["cg", "test"])
def test_ledger_runs_an_item_once(mode, folder):
    calls = []
    snap = dict(util_b=np.zeros((2, 3, 3)), reg_b=np.zeros((2, 3)), pen=np.zeros((2, 3, 3)))
    con = dict(n_policies=2, seeds=[1, 2, 3], T_score=10, item="x")
    run = lambda: calls.append(1) or dict(T_score=10, snap=snap)
    a = rt2.once(mode / folder, "x", con, run)
    b = rt2.once(mode / folder, "x", con, run)
    assert a == b and len(calls) == 1
    with pytest.raises(ValueError, match="contract"):
        rt2.once(mode / folder, "x", dict(con, seeds=[4, 5, 6]), run)
    (mode / folder / "x_raw.json").unlink()
    with pytest.raises(RuntimeError, match="never silently repeat"):
        rt2.once(mode / folder, "x", con, run)
    assert len(calls) == 1


def test_a_time_stop_leaves_no_half_started_cg_item(mode, monkeypatch):
    """Exit 75 must be resumable: the stop is raised before the one-time ledger entry, not inside it."""
    m = fake_manifest()
    ent = L.honest_entry()
    lab = L.label(CFG)
    monkeypatch.setattr(rt2, "read_stage", lambda *a: dict(selected={lab: "c"}, chains={"c": dict(best_hash=L.entry("c", "direct", theta=np.zeros(117))["hash"])}))
    monkeypatch.setattr(rt2, "pre_c_pool", lambda m: [])
    monkeypatch.setattr(rt2, "key_cfgs", lambda m: {lab: CFG})
    monkeypatch.setattr(rt2, "strongest", lambda *a: (ent, 0.0))
    monkeypatch.setattr(rt2, "chain_state", lambda cid: None)
    monkeypatch.setattr(rt2, "chain_best", lambda s: dict(theta=np.zeros(117)))
    rt2.MODE.update(start=0.0, max_hours=1.0)
    with pytest.raises(rt2.BudgetStop):
        rt2.stage_cstop(m, None, None)
    assert not (mode / "cg" / "ledger.json").exists()


def test_official_freeze_refuses_a_draft_design(mode, monkeypatch):
    rt2.MODE.update(dry=False, device="cuda")
    rt2.write(mode / "smoke.json", fake_smoke(dry=False, device="cuda"))
    doc = mode / "design.md"
    monkeypatch.setattr(rt2, "DESIGN", str(doc))
    monkeypatch.setattr(rt2, "committed_clean", lambda p: False)
    doc.write_text("# x\n\n狀態：**草案，未凍結、未開跑**（2026-12-24）。\n", encoding="utf-8")
    with pytest.raises(ValueError, match="草案"):
        rt2.freeze()
    doc.write_text("# x\n\n狀態：**已凍結**（原草案經兩輪審查）。\n", encoding="utf-8")
    with pytest.raises(ValueError, match="commit all inputs"):
        rt2.freeze()
    assert not (mode / "manifest.json").exists()


def test_official_modes_need_a_gpu_and_dry_runs_stay_out_of_results(mode):
    with pytest.raises(SystemExit):
        rt2.main(["boundary", "--device", "cpu"])
    with pytest.raises(SystemExit):
        rt2.main(["boundary", "--out", "x"])
    with pytest.raises(SystemExit):
        rt2.main(["boundary", "--dry", "--out", str(ROOT / rt2.OUT_DIR)])


def test_smoke_time_projection(mode):
    """Only the official (GPU) smoke projects hours: generations and validations, without and with every extension."""
    rt2.MODE["dry"] = False
    names = ["boundary_probe", "score_mlp_batch", "score_hand_36"]
    names += [f"gen_{n}_repeat" for n in ("short", "long", "full", "bcurve", "cdirect", "cfeas")]
    t = dict({n: 1.0 for n in names}, **{f"val_{k}_repeat": 100.0 for k in ("mlp", "mlp8", "direct", "feas")})
    out = rt2.projected_hours(rt2.PARAMS, t)
    base, long = out["no_extension"], out["all_extended"]
    assert base["short"] == round(24 * (240 + 13 * 100) / 3600, 2) and long["short"] == round(24 * (480 + 25 * 100) / 3600, 2)
    assert base["full"] == long["full"] == round(3 * (416 + 22 * 100) / 3600, 2)          # full chains are never extended
    assert base["cfeas"] < long["cfeas"] and base["total"] < long["total"]


# ------------------------------------------------------------------------------------------------ code review 2026-12-24
def test_manifest_one_lane_no_machine_name_and_amendments(mode, monkeypatch):
    """M1, M4, and the amendment rule: an unregistered code change is refused, a registered one accepted, a tampered one refused."""
    rt2.write(mode / "smoke.json", fake_smoke(lanes=3))       # whatever smoke says, the run is one lane
    rt2.freeze()
    m = rt2.load_manifest()
    assert m["lanes"] == 1 and "hostname" not in m["environment"]
    for f in ("manifest.json", "seed_audit.json"):
        assert not names_machine_or_account((mode / f).read_text()), f

    rel, now, old = "scripts/rt2_lib.py", m["code_sha256"]["scripts/rt2_lib.py"], "0" * 64
    m["code_sha256"][rel] = old                               # as if the file had been edited after the freeze
    m["sha256"] = rt2.digest({k: v for k, v in m.items() if k != "sha256"})
    rt2.write(mode / "manifest.json", m)
    with pytest.raises(ValueError, match="frozen input changed: scripts/rt2_lib.py"):
        rt2.load_manifest()
    row = dict(file=rel, old_sha256=old, new_sha256=now, reason="fix: code differed from the design", date="2026-12-25")
    rt2.write(mode / "amendments.json", [row])
    assert rt2.load_manifest()["sha256"] == m["sha256"]
    rt2.write(mode / "amendments.json", [dict(row, new_sha256="1" * 64), dict(row, old_sha256="1" * 64)])     # a chain
    assert rt2.load_manifest()["sha256"] == m["sha256"]
    for bad in ([dict(row, old_sha256="2" * 64)], [dict(row, new_sha256="2" * 64)], [{k: v for k, v in row.items() if k != "reason"}],
                [dict(row, reason=" ")], [dict(row, file=rt2.DESIGN)], [row, dict(row, new_sha256="3" * 64)]):
        rt2.write(mode / "amendments.json", bad)
        with pytest.raises(ValueError):
            rt2.load_manifest()
    rt2.write(mode / "amendments.json", [row])                # officially the file must be committed
    monkeypatch.setattr(rt2, "committed_clean", lambda p: False)
    with pytest.raises(ValueError, match="not committed"):
        rt2.amended_code(dict(m, dry=False))
    monkeypatch.setattr(rt2, "committed_clean", lambda p: True)
    assert rt2.amended_code(dict(m, dry=False))[rel] == now


@pytest.mark.parametrize("over,message", [
    (dict(passed=False), "failed bitwise"), (dict(graph_equals_eager=False), "failed bitwise"),
    (dict(zero_extension_bitwise=False), "failed bitwise"), (dict(code_sha256={}), "other code")])
def test_freeze_gate_on_the_smoke_record(mode, over, message):
    rt2.write(mode / "smoke.json", fake_smoke(**over))
    with pytest.raises(ValueError, match=message):
        rt2.freeze()
    assert not (mode / "manifest.json").exists()


def test_smoke_record(mode, monkeypatch):
    """The record smoke writes (simulator calls stubbed; the rehearsal run of the CLI uses the real ones)."""
    zeros = dict(util_b=np.zeros((1, 1, 3)))
    monkeypatch.setattr(rt2, "simulate_one", lambda *a: None)
    monkeypatch.setattr(rt2.L, "run_batch", lambda *a, **k: zeros)
    rt2.stage_smoke()
    rec = rt2.read_sealed(mode / "smoke.json")
    assert rec["passed"] and rec["code_sha256"] == rt2.code_shas() and rec["lanes"] == 1
    assert {"val_mlp_repeat", "val_feas_repeat", "gen_full_repeat"} <= set(rec["timings_s"])
    assert not names_machine_or_account((mode / "smoke.json").read_text())

    monkeypatch.setattr(rt2, "bitwise", lambda a, b: False)   # a failed check leaves a record that cannot be frozen
    with pytest.raises(SystemExit, match="FAILED"):
        rt2.stage_smoke()
    assert rt2.read_sealed(mode / "smoke.json")["passed"] is False
    with pytest.raises(ValueError, match="failed bitwise"):
        rt2.freeze()

    def die(*a):
        raise RuntimeError("out of memory")

    rt2.write(mode / "smoke.json", fake_smoke())              # a smoke that dies must not leave the older pass behind
    monkeypatch.setattr(rt2, "simulate_one", die)
    with pytest.raises(RuntimeError):
        rt2.stage_smoke()
    assert not (mode / "smoke.json").exists()


def fake_snap(m, cfg, ents, sd, T, purpose, be):
    p, n = len(ents), len(sd)
    return dict(util_b=np.zeros((p, n, 3)), reg_b=np.zeros((p, n)), pen=np.zeros((p, n, 3)))


def test_test_is_rehearsed_before_marker_and_ledger(mode, monkeypatch):
    """M2: every item runs once on RT2_DS first; a failure there leaves nothing behind; stops fall between items."""
    m = fake_manifest()
    e, f = L.entry("a", "mlp", theta=STAR()), L.entry("f", "scols", scols=dict(dz=.3))
    sel = dict(settings={L.label(CFG): dict(cfg=CFG, roles=["orig", "cstar"], a=e, top=[e, f])})
    events = []
    (mode / "selection_frozen.json").write_text("{}")
    monkeypatch.setattr(rt2, "verify_selection", lambda m: sel)
    monkeypatch.setattr(rt2, "one_shot_marker", lambda *a: events.append(("marker", (mode / "test" / "ledger.json").exists())))
    monkeypatch.setattr(rt2, "summarize", lambda *a: dict(primary=dict(text="x", LB=0.0, H=True)))

    def boom(m, cfg, ents, sd, T, purpose, be):
        if T == m["params"]["T_long_test"]:
            raise RuntimeError("out of memory at the long item")
        return fake_snap(m, cfg, ents, sd, T, purpose, be)

    lane = rt2.ea1.Backend("cpu", None, None)
    monkeypatch.setattr(rt2, "simulate_mixed", boom)
    with pytest.raises(RuntimeError, match="out of memory"):
        rt2.stage_test(m, lane)
    assert events == [] and not (mode / "test").exists() and not rt2.MODE["unlocked"]

    def record(m, cfg, ents, sd, T, purpose, be):
        rt2.guard(m, sd, purpose)
        events.append((purpose, tuple(x["hash"] for x in ents), T, tuple(sd)))
        return fake_snap(m, cfg, ents, sd, T, purpose, be)

    monkeypatch.setattr(rt2, "simulate_mixed", record)
    rt2.stage_test(m, lane)
    kinds = [x[0] for x in events]
    assert kinds == ["boundary", "boundary", "marker", "test", "test"] and events[2][1] is False
    for dress, real in zip(events[:2], events[3:]):
        assert dress[1:3] == real[1:3] and list(dress[3]) == m["seeds"]["DS"] and list(real[3]) == m["seeds"]["TEST"]
    assert {events[0][2], events[1][2]} == {m["params"]["T_val"], m["params"]["T_long_test"]}
    rows = json.loads((mode / "test_rehearsal.json").read_text())
    assert all(set(r) == {"ok", "wall_s", "T", "n_policies", "n_seeds", "selection_sha256"} for r in rows.values())

    shutil.rmtree(mode / "test")                              # a time stop between items: nothing is half started
    events.clear()
    real_check = rt2.check_limits

    def stop_after_marker():
        if any(x[0] == "marker" for x in events):
            raise rt2.BudgetStop()
        real_check()

    monkeypatch.setattr(rt2, "check_limits", stop_after_marker)
    with pytest.raises(rt2.BudgetStop):
        rt2.stage_test(m, lane)
    assert not (mode / "test" / "ledger.json").exists()


@pytest.mark.parametrize("folder", ["test", "cg"])
def test_ledger_reset(mode, monkeypatch, folder):
    d = mode / folder
    con = dict(n_policies=2, seeds=[1, 2, 3], T_score=10, item="x")
    good = lambda: dict(T_score=10, snap=dict(util_b=np.zeros((2, 3, 3)), reg_b=np.zeros((2, 3)), pen=np.zeros((2, 3, 3))))

    def die():
        raise RuntimeError("CUDA error")

    with pytest.raises(RuntimeError, match="CUDA"):
        rt2.ledger_once(d, "x", con, die)
    with pytest.raises(RuntimeError, match="never silently repeat"):
        rt2.ledger_once(d, "x", con, good)
    started = json.loads((d / "ledger.json").read_text())["x"]["started_unix"]
    cli = ["ledger-reset", "--dry", "--out", str(mode), "--folder", folder, "--item", "x", "--reason", "CUDA error"]
    with pytest.raises(PermissionError):
        rt2.main(cli + ["--confirm-started-unix", repr(started)])
    with pytest.raises(ValueError, match="started_unix"):
        rt2.main(cli + ["--confirm-started-unix", "1.0", "--user-authorized"])
    rt2.main(cli + ["--confirm-started-unix", repr(started), "--user-authorized"])
    arc = json.loads((d / "ledger_aborted.json").read_text())
    assert arc[0]["entry"]["started_unix"] == started and arc[0]["reason"] == "CUDA error"
    assert "x" not in json.loads((d / "ledger.json").read_text())
    with pytest.raises(ValueError, match="same contract"):
        rt2.ledger_once(d, "x", dict(con, seeds=[4, 5, 6]), good)

    rt2.MODE["dry"] = False                                   # officially the reset record must be committed first
    monkeypatch.setattr(rt2.plan, "is_committed_and_clean", lambda *a: False)
    with pytest.raises(ValueError, match="not committed"):
        rt2.ledger_once(d, "x", con, good)
    monkeypatch.setattr(rt2.plan, "is_committed_and_clean", lambda *a: True)
    rt2.ledger_once(d, "x", con, good)
    done = json.loads((d / "ledger.json").read_text())["x"]
    assert done["status"] == "completed"
    with pytest.raises(ValueError, match="only a started"):
        rt2.ledger_reset(folder, "x", "again", authorized=True, confirm_started_unix=done["started_unix"])


@pytest.mark.parametrize("command", ["all", "select_freeze", "test", "report"])
def test_dry_cuda_rehearsal_is_wired(mode, monkeypatch, command):
    """`--dry --device cuda` reaches every step of the rehearsal on the GPU (no GPU is touched here)."""
    seen = {}
    spy = lambda *a, **k: seen.update(mode=dict(rt2.MODE), params=rt2.params()["schema"], out=rt2.out_dir())
    for name in ("run_all", "select_freeze", "stage_test", "stage_report"):
        monkeypatch.setattr(rt2, name, spy)
    for name in ("prepare_torch", "load_manifest", "make_backend"):
        monkeypatch.setattr(rt2, name, lambda *a, **k: None)
    rt2.main([command, "--dry", "--device", "cuda", "--out", str(mode)])
    assert seen["mode"]["device"] == "cuda" and seen["mode"]["dry"] and seen["mode"]["yield_check"]
    assert seen["params"] == "rt2-dry/1" and seen["out"] == mode


def run_launcher(root, args, codes, busy_calls=0):
    """The real launcher in a scratch copy, with a fake nvidia-smi (pid 1 = another account) and a fake interpreter."""
    (root / "scripts").mkdir(parents=True)
    (root / "bin").mkdir()
    shutil.copy(ROOT / "scripts/rt2_launch.sh", root / "scripts/rt2_launch.sh")
    (root / "codes").write_text("".join(f"{c}\n" for c in codes))
    (root / "bin/nvidia-smi").write_text(f'#!/usr/bin/env bash\necho x >> "{root}/smi"\n'
                                         f'[ "$(wc -l < "{root}/smi")" -le {busy_calls} ] && echo 1\nexit 0\n')
    (root / "bin/python").write_text(f'#!/usr/bin/env bash\n[ "$1" = -m ] && exit 0\necho "$@" >> "{root}/calls"\n'
                                     f'exit "$(sed -n "$(wc -l < "{root}/calls")p" "{root}/codes")"\n')
    for f in (root / "bin").iterdir():
        f.chmod(0o755)
    env_vars = dict(os.environ, PATH=f"{root}/bin:{os.environ['PATH']}", PYTHON=str(root / "bin/python"),
                    RT2_BUSY_WAIT="0", RT2_RETRY_WAIT="0", RT2_RESUME_WAIT="0")
    r = subprocess.run(["bash", str(root / "scripts/rt2_launch.sh"), *args], env=env_vars, capture_output=True, text=True, timeout=60)
    calls = (root / "calls").read_text().splitlines() if (root / "calls").exists() else []
    return r, calls


@pytest.mark.skipif(os.getuid() == 0, reason="needs pid 1 to belong to another user")
def test_launcher_waits_resumes_and_retries(tmp_path):
    r, calls = run_launcher(tmp_path / "a", ["all"], [75, 1, 137, 0], busy_calls=3)
    assert r.returncode == 0 and len(calls) == 4, r.stdout + r.stderr
    log = (tmp_path / "a/results/direction2_rt2/runlogs/rt2_all.log").read_text()
    assert log.count("GPU in use by another account") == 3 and "retry 2 of 4" in log
    r, calls = run_launcher(tmp_path / "b", ["short"], [1] * 8)
    assert r.returncode == 1 and len(calls) == 5 and "stopping" in r.stdout
    for i, mode_name in enumerate(("smoke", "freeze", "test")):
        r, calls = run_launcher(tmp_path / f"c{i}", [mode_name], [1, 0])
        assert r.returncode == 1 and len(calls) == 1
        r, calls = run_launcher(tmp_path / f"d{i}", [mode_name], [0], busy_calls=1)
        assert r.returncode == 3 and calls == []
    r, calls = run_launcher(tmp_path / "e", ["all", "--dry", "--device", "cuda"], [0])
    assert calls == ["scripts/rt2.py all --dry --device cuda"] and (tmp_path / "e/.scratch/rt2/runlogs/rt2_all.log").exists()


def test_boundary_non_monotone_is_flagged_not_reselected():
    feasible = lambda i: i == 123 or i >= 130
    probed = {}
    got = L.lowest_feasible(feasible, lambda i: probed.setdefault(i, feasible(i)))
    assert got == 130                                         # a boundary, not the lowest feasible point (123)
    seen = {(i, 1024): ok for i, ok in probed.items()}
    assert not report_rt2.boundary_flags(dict(excluded=False, h=13.0), seen, 1024, 256)["flag"]
    seen[(123, 1024)] = True
    out = report_rt2.boundary_flags(dict(excluded=False, h=13.0), seen, 1024, 256)
    assert out["flag"] and out["lower_feasible_full"] == [12.3]


def test_h_setting_equal_to_cstar(mode):
    """H = C*: the paired difference is exactly 0 and the "missed liar helped" sentence is refused."""
    m = fake_manifest()
    e = L.entry("a", "mlp", theta=STAR())
    other = L.setting(.2, 12.0, 2500.0)
    lab_o, lab_c = L.label(CFG), L.label(other)
    S = {lab_o: dict(cfg=CFG, roles=["orig", "e1v2", "E"], a=e, top=[e]), lab_c: dict(cfg=other, roles=["cstar", "H"], a=e, top=[e])}
    rng = np.random.default_rng(0)

    def raw():
        u = rng.normal(size=(2, 4, 3))
        return dict(T_score=100, sha256="x", contract=dict(policies=[L.honest_entry()["hash"], e["hash"]]),
                    snap=dict(util_b=u, reg_b=np.zeros((2, 4)), pen=np.zeros((2, 4, 3))))

    raws = {f"set__{lab_o}": raw(), f"set__{lab_c}": raw(), "t200k__cstar": raw()}
    out = rt2.summarize(m, dict(settings=S, cg={}), raws)
    assert out["h_equals_cstar"] and out["H_minus_cstar"] == dict(setting=lab_c, mean=0.0, LB=0.0, UB=0.0, LB_gt_0=False)
    assert out["missed_lie_statement_allowed"] is False
    lie = report_rt2.missed_lie_statement(lab_c, lab_c, 0.0)
    assert lie["h_equals_cstar"] and not lie["allowed"] and "不能寫" in lie["note"]
    assert report_rt2.missed_lie_statement(lab_o, lab_c, .001)["allowed"]
    assert not report_rt2.missed_lie_statement(lab_o, lab_c, -.001)["allowed"]


# ------------------------------------------------------------------------------------------------ 10 the whole flow + report
TINY = dict(
    T_val=200, T_long_test=300, exclude=100, top_k=1, top_report=2,
    boundary=dict(rt2.DRY_PARAMS["boundary"], kappas=[.2, .5], Ls=[1500.0]),
    short=dict(rt2.DRY_PARAMS["short"], lam=4, n_S=2, T_train=200, gens=2, val_every=1),
    long=dict(rt2.DRY_PARAMS["long"], lam=4, n_S=2, T_train=200, gens=2, val_every=1),
    full=dict(rt2.DRY_PARAMS["full"], lam=4, n_S=2, T_train=200, gens=3, val_every=1),
    belief_grid=17, pool_stride=dict(scan=80, hw36=12, zshift=8, ea1=12, ea2=16, e1v2=8, explore=3))


def test_whole_flow_report_and_tampering(mode, monkeypatch):
    monkeypatch.setattr(rt2, "DRY_PARAMS", dict(rt2.DRY_PARAMS, **TINY))
    rt2.write(mode / "smoke.json", fake_smoke())
    rt2.run_all()
    rt2.run_all()                                             # resume: every stage is skipped
    m = rt2.load_manifest()
    rt2.select_freeze(m)
    with pytest.raises(RuntimeError, match="already exists"):
        rt2.select_freeze(m)
    rt2.stage_test(m, rt2.make_backend())
    assert report_rt2.main(["--out", str(mode)]) == 0
    rep = json.loads((mode / "report.json").read_text())
    res = json.loads((mode / "result.json").read_text())
    assert rep["rehearsal"] and rep["checks"] > 100 and rep["primary"]["cell"] == res["primary"]["cell"]
    assert set(res["grid_edge"]) == {"cstar", "H"}
    assert res["amendments"] == [] == rep["amendments"] and rep["missed_lie"]["h_equals_cstar"] == res["h_equals_cstar"]
    assert set(rep["boundary_flags"]) == {"k0.2_L1500.0", "k0.5_L1500.0"}
    assert set(json.loads((mode / "test_rehearsal.json").read_text())) == set(json.loads((mode / "test" / "ledger.json").read_text()))
    for stage in ("cdirect", "cstop"):
        assert "audited_last" in rt2.read_sealed(rt2.stage_path(stage))["observation"]
    used = {tuple(json.loads(p.read_text())["contract"]["seeds"]) for p in (mode / "evals").glob("*/*.json")}
    assert all(max(s) < 400 for s in used)                    # no TEST seed outside the ledger items
    assert set(json.loads((mode / "test" / "ledger.json").read_text())) == {p.name[:-9] for p in (mode / "test").glob("*_raw.json")}

    # a second test run reads the registered raw files and simulates nothing
    with monkeypatch.context() as mp:
        mp.setattr(rt2, "simulate_mixed", lambda *a: pytest.fail("a TEST item was run twice"))
        rt2.stage_test(m, rt2.make_backend())

    # tampering: a changed result, pool entry, stage record or chain file is noticed
    good = (mode / "result.json").read_text()
    bad = json.loads(good)
    bad["primary"]["LB"] += 1e-6
    (mode / "result.json").write_text(json.dumps(bad))
    assert report_rt2.main(["--out", str(mode)]) == 1
    (mode / "result.json").write_text(good)

    # the report itself compares every TEST contract with the frozen selection, and checks the CG raw and its ledger:
    # a raw that is consistent with its own ledger but was made for another T or another policy is still a mismatch
    def forge(folder, name, change):
        raw_p, led_p = mode / folder / f"{name}_raw.json", mode / folder / "ledger.json"
        before = raw_p.read_text(), led_p.read_text()
        raw, led = json.loads(before[0]), json.loads(before[1])
        change(raw["contract"])
        raw["sha256"] = rt2.digest({k: v for k, v in raw.items() if k != "sha256"})
        raw_p.write_text(json.dumps(raw))
        led[name].update(raw_sha256=rt2.sha(raw_p), contract_sha256=rt2.digest(raw["contract"]))
        led_p.write_text(json.dumps(led))
        found = report_rt2.recompute(mode)["mismatches"]
        raw_p.write_text(before[0])
        led_p.write_text(before[1])
        return " | ".join(found)

    item = "set__" + res["cstar"]
    assert "cfg" in forge("test", item, lambda c: c["cfg"].update(tol=c["cfg"]["tol"] + .1))
    assert "policies" in forge("test", item, lambda c: c["policies"].reverse())
    assert "CG" in forge("cg", res["orig"], lambda c: c.update(T=c["T"] + 1))
    cg_raw = mode / "cg" / f"{res['orig']}_raw.json"
    kept = cg_raw.read_text()
    cg_raw.write_text(json.dumps(dict(json.loads(kept), wall_s=-1.0)))           # edited after it was sealed
    assert any("CG" in x and "checksum" in x for x in report_rt2.recompute(mode)["mismatches"])
    cg_raw.write_text(kept)
    assert report_rt2.recompute(mode)["mismatches"] == []
    chain = sorted((mode / "chains").glob("short__*.json"))[0]
    original = chain.read_text()
    state = json.loads(original)
    state["records"][0]["G_AS"] += 1.0
    chain.write_text(json.dumps(rt2.seal(state)))
    with pytest.raises(ValueError, match="changed|differs"):
        rt2.verify_selection(m)
    chain.write_text(original)
    stage = rt2.stage_path("cstop")
    original = stage.read_text()
    rec = json.loads(original)
    next(iter(rec["settings"].values()))["stop"] ^= True
    stage.write_text(json.dumps(rt2.seal(rec)))
    with pytest.raises(ValueError, match="stage record changed"):
        rt2.verify_selection(m)
    stage.write_text(original)
    man = json.loads((mode / "manifest.json").read_text())
    man["pool"][0]["theta"][0] += 1.0
    man["sha256"] = rt2.digest({k: v for k, v in man.items() if k != "sha256"})
    (mode / "manifest.json").write_text(json.dumps(man))
    with pytest.raises(ValueError, match="pool entry"):
        rt2.load_manifest()
