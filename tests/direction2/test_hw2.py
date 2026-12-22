"""HW2 (docs/direction2/design/hw2.md section 7).  CPU, a few HW2_TRAIN / validation seeds, short horizons; HW2_SEL and
HW2_TEST seeds never reach a simulator.  GPU tests are skipped unless HW2_GPU_TESTS=1 (run those through gpujob)."""
import hashlib
import json
import math
import os
import shutil
import subprocess

import numpy as np
import pytest
import torch

from arbitration.rl import env, hw, policy
from scripts import hw2
from scripts import report_hw2 as rep

gpu_opt = pytest.mark.skipif(os.environ.get("HW2_GPU_TESTS") != "1", reason="set HW2_GPU_TESTS=1 and run through gpujob")
LOCKED_STREAMS = {s + o for first, n in ((102_100_000, 512), (102_200_000, 1024)) for s in range(first, first + n)
                  for o in (0, 10**6, 2 * 10**6, 3 * 10**6)}                      # HW2_SEL and HW2_TEST
REAL_SIMULATE = env.simulate
REAL_MARKER_PATH = hw2.marker_path
REAL_ROOT = hw2.ROOT


@pytest.fixture(autouse=True)
def hw2_env(monkeypatch, tmp_path):
    """Every test: CPU, private output directory, one thread, and a hard stop if a SEL or TEST stream reaches the simulator."""
    torch.set_num_threads(1)
    monkeypatch.setattr(hw2, "MODE", dict(hw2.MODE, device="cpu", out=str(tmp_path / "out"), smoke=False, start=0.0,
                                          max_hours=None))

    def guarded(mech, T, cfg, pols, sd, **kw):
        assert not {int(s) + o for s in sd for o in (0, 10**6, 2 * 10**6)} & LOCKED_STREAMS, "SEL/TEST seeds in a test"
        return REAL_SIMULATE(mech, T, cfg, pols, sd, **kw)
    monkeypatch.setattr(env, "simulate", guarded)
    monkeypatch.setattr(hw2, "marker_path", lambda: tmp_path / "hw2-test-started")          # never the real .git
    real_marker = REAL_MARKER_PATH()                       # resolved now: a test may still have ROOT patched at teardown
    before = real_marker.exists()
    yield
    assert real_marker.exists() == before, "a test touched the real one-shot marker"


@pytest.fixture(scope="module")
def cks():
    return hw2.load_context()[1]


def train_seeds(n):
    return hw2.block_seeds("HW2_TRAIN")[:n]


def git_in(root, *args):
    return subprocess.run(["git", "-C", str(root), "-c", "user.email=t@t", "-c", "user.name=t", *args], check=True,
                          capture_output=True, text=True).stdout.strip()


# ------------------------------------------------------------------------------------------------ candidates and policies
def test_candidate_grids():
    c = hw2.coarse_candidates()
    assert [sum(x["family"] == f for x in c) for f in hw2.FAMILIES] == [23, 64, 480, 240, 80, 36]
    assert list(dict.fromkeys(x["family"] for x in c)) == ["A", "B", "C", "C2", "D", "E"]          # list order breaks ties
    for f, keys in (("A", ["dz"]), ("B", "ac"), ("C", "acw"), ("C2", "acwe"), ("D", ["ad_m", "ad_f"])):
        points = [tuple(x["params"][k] for k in keys) for x in c if x["family"] == f]
        assert points == sorted(points), f                                                        # ascending parameters
    dz = [x["params"]["dz"] for x in c if x["family"] == "A"]
    assert dz[0] == 0.05 and dz[-1] == 0.6 and hw2.DZ_BASE in dz
    assert [x["params"] for x in c if x["family"] == "E"] == [d for _, d in hw.build_s_hw()]
    assert sum("ad_m" in x["params"] for x in c if x["family"] == "E") == 4
    center = next(x for x in c if x["id"] == "C|a=0.16|c=0.75|w=0.10")
    r = hw2.refine_candidates(center)
    assert len(r) == 75 and any(x["params"] == center["params"] for x in r)
    assert {x["params"]["a"] for x in r} == {.14, .15, .16, .17, .18}
    assert {x["params"]["w"] for x in r} == {.07, .1, .14}
    center2 = next(x for x in c if x["id"] == "C2|a=0.18|c=0.75|w=0.10|e=0.02")
    r2 = hw2.refine_candidates(center2)
    assert len(r2) == 75 and {x["params"]["e"] for x in r2} == {.02} and {x["family"] for x in r2} == {"C2"}
    assert hw2.mech_cfg() == dict(p=0.1, tol=6.0, L=2500.0, kref=0.5, ad_h=6.0)
    assert env.m3c_config(0.5)["ad_h"] == float("inf")                          # arbitration/ itself is untouched


def test_entrants_are_deduplicated_and_keep_the_tie_order():
    c = hw2.coarse_candidates()
    by = {x["id"]: x for x in c}
    top = {f: [x for x in c if x["family"] == f][:hw2.TOP[f]] for f in hw2.FAMILIES}
    top["E"] = [next(x for x in c if x["family"] == "E" and x["params"] == dict(dz=0.3))] + top["E"][:3]
    top["A"] = [by["A|dz=0.300"]] + top["A"][:7]
    refined = {f: hw2.refine_candidates(top[f][0]) for f in hw2.REFINED}
    refine_top = {f: refined[f][:8] + [next(x for x in refined[f] if x["params"] == top[f][0]["params"])] for f in hw2.REFINED}
    out = hw2.entrants_list(c, top, refine_top, refined)
    keys = [hw2.param_key(x) for x in out]
    assert len(keys) == len(set(keys))
    assert [x["family"] for x in out] == sorted((x["family"] for x in out), key=list(hw2.FAMILIES).index)
    same = next(x for x in out if x["params"] == dict(dz=0.3))
    assert same["family"] == "A" and same["families"] == ["A", "E"]              # kept once, still E's nominee
    for f in hw2.REFINED:                                                        # refined copy of the centre is dropped
        assert sum(x["params"] == top[f][0]["params"] for x in out) == 1
        assert all(x["families"] == [f] for x in out if x["family"] == f)
    a_ids = [x["id"] for x in out if x["family"] == "A"]
    assert a_ids == sorted(a_ids)                                                # parameters ascending, not by score
    b = hw2.boundary_report(dict(top, A=[by["A|dz=0.600"]], B=[by["B|a=0.14|c=0.70"]]))
    assert [(x["parameter"], x["side"]) for x in b if x["family"] == "A"] == [("dz", "high")]
    assert not [x for x in b if x["family"] == "B"]


def test_c2_formula_independent_check():
    """hw2.md section 3 written out again here: d(1) = -e, network = formula, never reports 1 when a + c <= 1."""
    u = np.linspace(0, 1, 20001)
    obs = torch.zeros((len(u), 25), dtype=torch.float64)
    obs[:, 1] = torch.as_tensor(2 * u - 1)
    cells = 0
    for a, c, w, e in ((.14, .85, .20, .01), (.22, .70, .06, .04), (.18, .80, .15, .02)):
        m = math.atanh(a) / 2
        h1, h2 = np.tanh((c - u) / w), np.tanh((u - 0.92) / 0.03)
        k = (m * (1 + h1[-1]) + math.atanh(e)) / (1 + h2[-1])
        d = np.tanh(m * h1 + m - k * (1 + h2))
        got = hw2.curve2_policy(a, c, w, e).action(obs).numpy()
        assert np.abs(got - d).max() < 1e-12 and abs(got[-1] + e) < 1e-12
    for x in hw2.coarse_candidates():
        p = x["params"]
        if x["family"] == "C2" and p["a"] + p["c"] <= 1 + 1e-12:
            cells += 1
            assert (u + hw2.make_policy(x).action(obs).numpy() >= 1).mean() == 0, x["id"]
    assert cells > 0


def test_curve_and_step_policies_match_formula_in_network_and_simulator():
    out = hw2.check_curves(T=1200)
    assert out["passed"], out
    assert out["max_abs_curve"] < 1e-12 and out["max_abs_step"] < 1e-12 and out["max_abs_report_in_simulator"] < 1e-12
    u = np.array([0.0, 0.699999, 0.700001, 1.0])
    obs = torch.zeros((4, 25), dtype=torch.float64)
    obs[:, 1] = torch.as_tensor(2 * u - 1)
    d = hw2.step_policy(.14, .70).action(obs).numpy()
    assert np.abs(d[:2] - .14).max() < 1e-15 and (d[2:] == 0).all()
    assert out["max_abs_curve2"] < 1e-12 and out["max_abs_d_at_1_plus_e"] < 1e-12 and out["c2_points_reporting_one"] == 0


def test_ad_h_override_leaves_others_unchanged_and_backoff_stops(cks):
    out = hw2.check_ad_h_and_backoff(cks, 7500, train_seeds(2))
    assert out["non_stealth_unchanged"], out
    assert out["backoff_active"], out                # the suspended share moves with f and differs from ad_h=inf


def test_run0_recompute_on_validation_seeds(cks):
    val = list(range(2000, 2003))
    pols = [hw2.make_policy(hw2.HONEST), hw2.make_policy(hw2._cand("run0", "-", "run", run=0), cks),
            policy.MLPPolicy(obs_version="public")]
    a = hw2.simulate(pols, val, "val_replay", T=2600)
    b = hw2.simulate(pols, val, "val_replay", T=2600)
    assert all(np.array_equal(a["snap"][k], b["snap"][k]) for k in a["snap"]) and a["T_score"] == 100
    assert np.any(a["snap"]["util_b"][1] != a["snap"]["util_b"][0])
    assert all(np.array_equal(a["snap"][k][2], a["snap"][k][0]) for k in a["snap"])      # honest G = 0 exactly


def test_batch_composition_does_not_change_results(cks):
    out = hw2.check_composition(cks, 2600, train_seeds(3))
    assert out["passed"], out


# ------------------------------------------------------------------------------------------------ verdict
@pytest.mark.parametrize("lo,hi,code,ruled", [
    (0.0051, 0.02, "confirmed_material_advantage", False),
    (0.005, 0.02, "confirmed_positive_only", False),              # lower bound exactly delta does not confirm
    (0.001, 0.004, "confirmed_positive_only", True),
    (0.001, 0.005, "confirmed_positive_only", False),             # upper bound exactly delta does not rule out
    (0.0, 0.02, "inconclusive", False),
    (-0.01, 0.0, "inconclusive", True),
    (-0.01, -1e-9, "handwritten_better", False),
    (-0.01, 0.01, "inconclusive", False),
    (-0.01, 0.0049, "inconclusive", True)])
def test_verdict_boundaries(monkeypatch, lo, hi, code, ruled):
    monkeypatch.setattr(hw2, "interval", lambda x, family=1: dict(mean=(lo + hi) / 2, lo=lo, hi=hi))
    v = hw2.verdict(np.zeros(3))
    assert (v["code"], v["material_advantage_ruled_out"]) == (code, ruled)
    assert rep.judge(dict(lo=lo, hi=hi)) == (code, ruled)


def test_interval_matches_independent_copy():
    x = np.random.default_rng(1).normal(.01, .02, 64)
    for family in (1, 3):
        a, b = hw2.interval(x, family), rep.t_interval(x, family)
        assert all(abs(a[k] - b[k]) < 1e-14 for k in a)
    assert rep.DELTA == hw2.DELTA and rep.TOP == hw2.TOP and rep.TEST_FIRST == hw2.BLOCKS["HW2_TEST"][0]
    assert (rep.TEST_N, rep.SEL_N, rep.TRAIN_N) == tuple(hw2.BLOCKS[k][1] for k in ("HW2_TEST", "HW2_SEL", "HW2_TRAIN"))
    assert (hw2.N_BOOT, hw2.BOOT_SEED) == (rep.N_BOOT, rep.BOOT_SEED) == (10_000, 20261222)
    assert rep.COUNTS == hw2.COUNTS and tuple(rep.TOP) == hw2.FAMILIES and rep.REFINED == hw2.REFINED
    assert (rep.REFINE_DA, rep.REFINE_DC, rep.REFINE_WF) == (hw2.REFINE_DA, hw2.REFINE_DC, hw2.REFINE_WF)
    half = (hw2.interval(x, 3)["hi"] - x.mean()) / (x.std(ddof=1) / 8)
    from scipy import stats
    assert abs(half - stats.t.ppf(1 - 0.05 / 6, 63)) < 1e-9


@pytest.mark.parametrize("lo,hi,branch", [
    (0.006, 0.02, "result_1"), (0.005, 0.02, "result_2_upper_not_below_delta"), (0.001, 0.005, "result_2_upper_not_below_delta"),
    (0.001, 0.004, "result_2_upper_below_delta"), (-0.01, -0.001, "result_3"), (-0.001, 0.004, "result_4_upper_below_delta"),
    (-0.001, 0.005, "result_4_upper_not_below_delta")])
def test_paper_branches(lo, hi, branch):
    r = rep.paper_rules(dict(mean=(lo + hi) / 2, lo=lo, hi=hi), {})
    assert r["branch"] == branch and r["upper_below_delta"] == (hi < 0.005)
    text = "".join(r["obligations"])
    assert ("曲線形狀取自學習策略" in text) == (branch == "result_2_upper_below_delta" or branch[:8] in ("result_3", "result_4"))
    assert ("追平" in text) == branch.startswith("result_4")


def test_family_winner_condition_and_report_is_never_overwritten(tmp_path):
    primary = dict(mean=.01, lo=.008, hi=.012)
    r = rep.paper_rules(primary, dict(B=dict(mean=.006, lo=.005, hi=.007), C=dict(mean=.009, lo=.006, hi=.01)))
    assert r["families_above_hw2_star"] == ["B", "C"] and r["families_that_qualify_result_1"] == ["B"]
    assert "必須同時寫出" in r["obligations"][-1]
    first = rep.save(tmp_path, dict(a=1))
    assert rep.save(tmp_path, dict(a=1)) == first
    second = rep.save(tmp_path, dict(a=2))
    assert second.name == "report_rev1.json" and json.loads(first.read_text()) == dict(a=1)



# ------------------------------------------------------------------------------------------------ seeds
def test_seed_blocks_audit_and_collisions(monkeypatch):
    assert hw2.BLOCKS == dict(HW2_TRAIN=(102_000_000, 256), HW2_SEL=(102_100_000, 512), HW2_TEST=(102_200_000, 1024))
    monkeypatch.setattr(hw2, "scan_saved_seeds", lambda root=None: (set(), {}))
    a = hw2.seed_audit()
    assert a["report"]["new_expanded"] == 7168 and a["report"]["intersection"] == 0
    for bad in (102_200_005, 102_200_005 - 3 * 10**6):        # a saved seed field, directly or through an offset
        monkeypatch.setattr(hw2, "scan_saved_seeds", lambda root=None: ({bad}, {}))
        with pytest.raises(ValueError, match="overlap"):
            hw2.seed_audit()
    monkeypatch.setattr(hw2, "scan_saved_seeds", lambda root=None: (set(), {}))
    ranges = hw2.existing_ranges()
    assert {"ea2_EA2_TRAIN", "ea2_EA2_SEL", "ea2_EA2_AT", "ea2_EA2_TEST", "ea1_EA1_TEST", "holdout", "e1_pilot"} <= set(ranges)
    assert ranges["gap_check_feature_means"] == list(range(2100, 2108))
    monkeypatch.setattr(hw2, "existing_ranges", lambda root=None: dict(ranges, other=[102_100_000 + 10**6]))
    with pytest.raises(ValueError, match="overlap"):
        hw2.seed_audit()


def test_test_and_selection_seeds_are_locked():
    test = hw2.block_seeds("HW2_TEST")
    sel = hw2.block_seeds("HW2_SEL")
    for purpose in ("grid", "refine", "checks", "preflight"):
        with pytest.raises(ValueError, match="split"):
            hw2.guard_seeds(sel[:4], purpose)
    hw2.guard_seeds(sel, "select")
    for purpose in ("grid", "refine", "select", "checks", "preflight"):
        for bad in ([test[0]], [test[-1]], [test[0] + 10**6], [test[0] - 2 * 10**6]):
            with pytest.raises(ValueError, match="locked|split"):
                hw2.guard_seeds(bad, purpose)
    with pytest.raises(ValueError, match="ledger"):
        hw2.guard_seeds(test, "test")                                  # no started ledger entry
    with pytest.raises(ValueError):
        hw2.guard_seeds(test[:4], "test")
    hw2.MODE["smoke"] = True
    for stage in ("grid", "refine", "select"):
        assert set(hw2.stage_seeds(stage)) <= set(hw2.block_seeds("HW2_TRAIN"))
        hw2.guard_seeds(hw2.stage_seeds(stage), stage)
    with pytest.raises(ValueError, match="split"):
        hw2.guard_seeds(sel[:4], "select")                             # smoke never reaches HW2_SEL
    with pytest.raises(ValueError):
        hw2.stage_seeds("test")
    with pytest.raises(ValueError):
        hw2.cmd_test()


def test_preflight_uses_1024_distinct_train_and_validation_seeds(monkeypatch):
    sd = hw2.preflight_seeds(1024)
    assert sd == list(range(1000)) + list(range(2000, 2024)) and len(set(sd)) == 1024
    hw2.guard_seeds(sd, "preflight")
    for purpose in ("grid", "refine", "select", "checks"):
        with pytest.raises(ValueError, match="split"):
            hw2.guard_seeds(sd, purpose)
    for bad, why in ((hw2.block_seeds("HW2_TEST")[:1], "locked"), (hw2.block_seeds("HW2_SEL")[:1], "split"), ([2024], "split")):
        with pytest.raises(ValueError, match=why):
            hw2.guard_seeds(bad, "preflight")
    with pytest.raises(ValueError):
        hw2.preflight_seeds(1025)
    seen = []
    monkeypatch.setattr(env, "simulate", lambda mech, T, cfg, pols, s, **kw: seen.append((len(pols), list(s), T)) or dict(
        T_score=kw["T_score"], snap={k: torch.zeros(1) for k in ("util_b", "reg_b", "pen")}))
    hw2.preflight([hw2.make_policy(hw2.HONEST)] * 12, 1024)
    assert seen == [(12, sd, 5000)]


def test_marker_lives_in_the_git_common_dir(monkeypatch, tmp_path):
    root, wt = tmp_path / "repo", tmp_path / "wt"
    root.mkdir()
    git_in(root, "init", "-q")
    git_in(root, "commit", "-q", "--allow-empty", "-m", "x")
    git_in(root, "worktree", "add", "-q", str(wt), "-b", "side")
    monkeypatch.setattr(hw2, "marker_path", REAL_MARKER_PATH)
    for base in (root, wt):                                    # a worktree sees the same marker
        monkeypatch.setattr(hw2, "ROOT", base)
        assert hw2.marker_path() == (root / ".git/hw2-test-started").resolve()
    hw2.write_marker("abc")
    assert json.loads((root / ".git/hw2-test-started").read_text())["selection_frozen_sha256"] == "abc"
    with pytest.raises(RuntimeError, match="already exists"):
        hw2.write_marker("abc")
    with pytest.raises(RuntimeError, match="marker"):
        hw2.refuse_after_test()
    monkeypatch.setattr(hw2, "marker_path", lambda: tmp_path / "hw2-test-started")   # restore before the fixture checks
    monkeypatch.setattr(hw2, "ROOT", REAL_ROOT)


def test_committed_clean_in_a_throwaway_repo(monkeypatch, tmp_path):
    root = tmp_path / "repo"
    root.mkdir()
    git = lambda *a: subprocess.run(["git", "-C", str(root), *a], check=True, capture_output=True)
    git("init", "-q")
    (root / "f.json").write_text("1")
    monkeypatch.setattr(hw2, "ROOT", root)
    assert not hw2.committed_clean("f.json") and not hw2.in_git_history("f.json")
    git("add", "f.json")
    git("-c", "user.email=t@t", "-c", "user.name=t", "commit", "-q", "-m", "x")
    assert hw2.committed_clean("f.json") and hw2.in_git_history("f.json")
    head = hw2.git_head()
    pinned = {"f.json": hashlib.sha256(b"1").hexdigest()}
    for ok in (hw2.git_commit_ok, lambda c, h: rep.git_commit_ok(root, c, h)):
        assert ok(head, pinned)
        assert not ok(head, {"f.json": hashlib.sha256(b"2").hexdigest()}) and not ok(head, {"g.json": pinned["f.json"]})
        assert not ok("0" * 40, pinned)
    (root / "f.json").write_text("2")
    assert not hw2.committed_clean("f.json")


def test_draft_design_is_detected(monkeypatch, tmp_path):
    monkeypatch.setattr(hw2, "ROOT", tmp_path)
    p = tmp_path / hw2.DESIGN
    p.parent.mkdir(parents=True)
    p.write_text("# x\n\n狀態：草稿，待獨立審查\n", encoding="utf-8")
    assert hw2.design_is_draft()
    p.write_text("# x\n\n狀態：凍結版（2026）\n", encoding="utf-8")
    assert not hw2.design_is_draft()


# ------------------------------------------------------------------------------------------------ whole pipeline, fake engine
class FakeEngine:
    """Stands in for env.simulate: per (policy, seed) numbers that do not depend on the batch composition."""

    def __init__(self):
        self.calls, self.fail, self.honest_shift = [], False, 0.0

    def __call__(self, mech, T, cfg, pols, sd, *, r, dev, T_score, **kw):
        self.calls.append((len(pols), len(sd), T))
        if self.fail:
            raise RuntimeError("simulated crash")
        P, S = len(pols), len(sd)
        noise = np.array([np.random.default_rng(int(s) % 2**32).random() for s in sd])
        u, reg, pen = np.zeros((P, S, 3)), np.zeros((P, S)), np.zeros((P, S, 3))
        for i, p in enumerate(pols):
            key = p.theta.tobytes() if isinstance(p, policy.MLPPolicy) else repr(sorted(p.scols.items())).encode()
            h = int.from_bytes(hashlib.sha256(key).digest()[:4], "little")
            honest = not isinstance(p, policy.MLPPolicy) and not p.scols
            q = 0.0 if honest else (h % 1000) / 1e5
            jitter = 0.0 if honest else np.random.default_rng(h).random(S) * 1e-3
            u[i, :, 1] = T_score * (0.3 + 0.01 * noise + q + jitter + (self.honest_shift if honest else 0))
            reg[i] = T_score * (0.1 + q)
            pen[i] = np.floor(T_score * q)
        return dict(T_score=T_score, snap=dict(util_b=torch.tensor(u), reg_b=torch.tensor(reg), pen=torch.tensor(pen)))


@pytest.fixture
def pipeline(monkeypatch):
    """Tiny dummy seed blocks (the TEST block is a made-up range), fake engine, commit/draft gates switched on by hand."""
    fake = FakeEngine()
    monkeypatch.setattr(env, "simulate", fake)
    blocks = dict(HW2_TRAIN=(102_000_000, 4), HW2_SEL=(560_000_000, 6), HW2_TEST=(555_000_000, 8))
    monkeypatch.setattr(hw2, "BLOCKS", blocks)
    monkeypatch.setattr(hw2, "N_BOOT", 200)
    for name, value in (("TRAIN_N", 4), ("SEL_FIRST", 560_000_000), ("SEL_N", 6), ("TEST_FIRST", 555_000_000), ("TEST_N", 8),
                        ("N_BOOT", 200)):
        monkeypatch.setattr(rep, name, value)
    monkeypatch.setattr(hw2, "scan_saved_seeds", lambda root=None: (set(), {}))
    ex = hw2.existing_ranges()
    monkeypatch.setattr(hw2, "existing_ranges", lambda root=None: ex)
    monkeypatch.setattr(hw2, "committed_clean", lambda rel: True)
    monkeypatch.setattr(hw2, "design_is_draft", lambda: False)
    monkeypatch.setattr(hw2, "in_git_history", lambda rel: False)
    monkeypatch.setattr(hw2, "git_head", lambda: "0" * 40)
    monkeypatch.setattr(hw2, "git_commit_ok", lambda commit, hashes: True)
    monkeypatch.setattr(rep, "git_commit_ok", lambda root, commit, hashes: True)
    ok = lambda *a, **k: dict(passed=True)
    for name in ("check_curves", "check_ad_h_and_backoff", "check_composition", "check_val_replay"):
        monkeypatch.setattr(hw2, name, ok)
    hw2.MODE["batch_elements"] = 400
    return fake


def run_to_freeze():
    hw2.build_manifest()
    hw2.cmd_checks()
    hw2.cmd_grid()
    hw2.cmd_refine()
    hw2.cmd_select()
    return hw2.cmd_freeze()


def test_stage_order_resume_time_cap_and_honest_guard(pipeline):
    fake = pipeline
    hw2.build_manifest()
    with pytest.raises(ValueError, match="checks"):
        hw2.cmd_grid()
    with pytest.raises(RuntimeError, match="already exists"):
        hw2.build_manifest()
    hw2.cmd_checks()
    with pytest.raises(ValueError, match="incomplete"):
        hw2.cmd_refine()
    hw2.MODE.update(max_hours=0.0)
    with pytest.raises(hw2.BudgetStop):
        hw2.cmd_grid()
    assert hw2.batch_paths("grid") == []
    hw2.MODE.update(max_hours=None)
    fake.calls.clear()
    real, n = hw2.budget_check, []

    def stop_after_two():
        n.append(1)
        if len(n) > 2:
            raise hw2.BudgetStop()
    hw2.budget_check = stop_after_two
    try:
        with pytest.raises(hw2.BudgetStop):
            hw2.cmd_grid()
    finally:
        hw2.budget_check = real
    assert len(hw2.batch_paths("grid")) == 2
    hw2.MODE["batch_elements"] = 1000                      # resume with another batch size: only the missing candidates
    hw2.cmd_grid()
    m = hw2.load_manifest()
    table = hw2.gains_table(m, "grid", hw2.coarse_candidates())
    assert len(table) == 923
    done = len(fake.calls)
    hw2.cmd_grid()
    assert len(fake.calls) == done                          # nothing left to score
    fake.honest_shift = 1e-9                                # a later batch whose honest rows differ must stop the run
    with pytest.raises(RuntimeError, match="honest"):
        hw2.cmd_refine()
    assert hw2.batch_paths("refine") == []
    fake.honest_shift = 0.0
    hw2.cmd_refine()
    hw2.cmd_select()
    bad = hw2.batch_paths("grid")[0]
    b = json.loads(bad.read_text())
    b["snap"]["util_b"][1][0][1] += 1
    bad.write_text(json.dumps(b))
    with pytest.raises(ValueError, match="checksum"):
        hw2.cmd_freeze()


def test_manifest_pins_constants(pipeline, monkeypatch):
    hw2.build_manifest()
    hw2.cmd_checks()
    monkeypatch.setattr(hw2, "DELTA", 0.004)
    with pytest.raises(ValueError, match="constants"):
        hw2.cmd_grid()


def test_one_shot_ledger_and_independent_report(pipeline, monkeypatch, tmp_path):
    fake = pipeline
    frozen = run_to_freeze()
    out = hw2.out_dir()
    sel = frozen["selection"]
    fams = {f: [c for c in sel["entrants"] if f in c["families"]] for f in hw2.FAMILIES}
    assert len(fams["A"]) == 8 and len(fams["E"]) == 4 and all(8 <= len(fams[f]) <= 16 for f in hw2.REFINED)
    assert len({hw2.param_key(c) for c in sel["entrants"]}) == len(sel["entrants"])
    assert frozen["git_commit"] == "0" * 40 and set(frozen["run_theta_sha256"]) == {"run0", "run1", "run2"}
    assert {"scripts/hw2.py", "scripts/report_hw2.py", "tests/direction2/test_hw2.py"} <= set(frozen["code_sha256"])
    assert sel["hw2_star"]["G_sel"] == max(c["G_sel"] for c in sel["entrants"])
    assert [p["label"] for p in frozen["test_policies"]] == ["honest", "dz03", "hw2_star", "best_A", "best_B", "best_C",
                                                             "best_C2", "best_D", "best_E", "run0", "run1", "run2"]
    with pytest.raises(RuntimeError, match="never overwritten"):
        hw2.cmd_freeze()

    monkeypatch.setattr(hw2, "committed_clean", lambda rel: not str(rel).endswith("selection_frozen.json"))
    fake.calls.clear()
    with pytest.raises(ValueError, match="not committed"):
        hw2.cmd_test()
    assert not fake.calls and not (out / "test").exists()
    monkeypatch.setattr(hw2, "committed_clean", lambda rel: True)
    monkeypatch.setattr(hw2, "design_is_draft", lambda: True)
    with pytest.raises(ValueError, match="draft"):
        hw2.cmd_test()
    monkeypatch.setattr(hw2, "design_is_draft", lambda: False)
    monkeypatch.setattr(hw2, "git_commit_ok", lambda commit, hashes: False)
    with pytest.raises(ValueError, match="git commit"):
        hw2.cmd_test()
    monkeypatch.setattr(hw2, "git_commit_ok", lambda commit, hashes: True)
    assert not fake.calls and not (out / "test").exists()

    real_sim, seen = hw2.simulate, []

    def spy(pols, sd, purpose, **kw):                       # the marker must be on disk before the TEST simulation starts
        mark = hw2.marker_path()
        seen.append((purpose, json.loads(mark.read_text())["selection_frozen_sha256"] if mark.exists() else None))
        return real_sim(pols, sd, purpose, **kw)
    monkeypatch.setattr(hw2, "simulate", spy)
    result = hw2.cmd_test()
    monkeypatch.setattr(hw2, "simulate", real_sim)
    assert seen == [("preflight", None), ("test", hw2.sha(out / "selection_frozen.json"))]
    assert (out / "test/unvalidated_snap.npz").exists()
    assert [c[1:] for c in fake.calls] == [(8, 5000), (8, hw2.T_FULL)]           # preflight, then ONE test call
    ledger = json.loads((out / "test/ledger.json").read_text())
    assert ledger["test"]["status"] == "completed"
    report = rep.build_report(hw2.ROOT, out)
    assert report["primary"]["code"] == result["primary"]["code"]
    assert report["hw2_star"] == result["hw2_star"]
    assert rep.main(["--out", str(out)]) == 0 and (out / "report.json").exists()
    assert report["paper"]["branch"].startswith("result_") and report["code_changed_since_freeze"] == []
    assert set(report["family_best_above_hw2_star"]) == set(result["family_best_above_hw2_star"])

    for name, change, why in (("candidates.json", lambda b: b + b"\n", "candidates.json"), ("result.json", None, "families differ")):
        target = out / name
        keep = target.read_bytes()
        if change is None:
            bad = json.loads(keep)
            bad["family_best_above_hw2_star"]["extra"] = dict(mean=0.0)
            target.write_text(json.dumps(bad))
        else:
            target.write_bytes(change(keep))
        with pytest.raises(ValueError, match=why):
            rep.build_report(hw2.ROOT, out)
        target.write_bytes(keep)
    rep.check_fixed_policies(out, frozen)
    for label, change, why in (("honest", dict(params=dict(dz=0.1)), "honest"), ("dz03", dict(params=dict(dz=0.2)), "dz=0.3"),
                               ("run0", dict(kind="scols"), "run0"), ("run1", dict(params=dict(run=2)), "run1"),
                               ("run2", dict(theta_sha256="0" * 64), "run2"), ("best_A", dict(label="x"), "labels")):
        bad = json.loads(json.dumps(frozen))
        next(p for p in bad["test_policies"] if p["label"] == label).update(change)
        with pytest.raises(ValueError, match=why):
            rep.check_fixed_policies(out, bad)

    fake.calls.clear()
    hw2.cmd_test()                                                               # raw exists: recompute, never resimulate
    assert not fake.calls
    for cmd in (hw2.cmd_checks, hw2.cmd_select, hw2.cmd_freeze, hw2.build_manifest):
        with pytest.raises(RuntimeError, match="ledger"):
            cmd()

    mark = hw2.marker_path()
    keep = mark.read_text()
    mark.write_text(json.dumps(dict(selection_frozen_sha256="other")))
    with pytest.raises(RuntimeError, match="another frozen selection"):
        hw2.cmd_test()
    mark.write_text(keep)
    shutil.copytree(out / "test", tmp_path / "test_copy")                        # results deleted: the marker still locks
    shutil.rmtree(out / "test")
    with pytest.raises(RuntimeError, match="STOP"):
        hw2.cmd_test()
    for cmd in (hw2.refuse_after_test, hw2.cmd_select):
        with pytest.raises(RuntimeError, match="marker"):
            cmd()
    assert not fake.calls and not (out / "test").exists()
    shutil.copytree(tmp_path / "test_copy", out / "test")

    raw_path = out / "test/test_raw.json"
    good = raw_path.read_bytes()
    raw = json.loads(good)
    raw["snap"]["util_b"][-3][0][1] += 100                                       # run0, one seed
    raw_path.write_text(json.dumps(raw))
    with pytest.raises(ValueError):
        hw2.cmd_test()
    with pytest.raises(ValueError):
        rep.build_report(hw2.ROOT, out)
    raw_path.unlink()                                                            # started/completed without raw: stop
    with pytest.raises(RuntimeError, match="STOP"):
        hw2.cmd_test()
    assert not fake.calls
    (out / "test/ledger.json").unlink()
    mark.unlink()                                                                # the git-history guard on its own
    (out / "test/unvalidated_snap.npz").unlink()
    monkeypatch.setattr(hw2, "in_git_history", lambda rel: True)
    with pytest.raises(RuntimeError, match="STOP"):
        hw2.cmd_test()
    assert not fake.calls


def test_crashed_or_non_finite_test_is_never_repeated(pipeline, tmp_path):
    fake = pipeline
    run_to_freeze()
    out, mark = hw2.out_dir(), hw2.marker_path()
    shutil.copytree(out, tmp_path / "frozen_copy")
    real_sim = hw2.simulate

    def crash(pols, sd, purpose, **kw):
        if purpose == "test":
            raise RuntimeError("out of memory")
        return real_sim(pols, sd, purpose, **kw)

    def not_finite(pols, sd, purpose, **kw):
        res = real_sim(pols, sd, purpose, **kw)
        if purpose == "test":
            res["snap"]["util_b"][0, 0, 1] = np.nan
        return res

    for broken, error, why in ((crash, RuntimeError, "out of memory"), (not_finite, ValueError, None)):
        shutil.rmtree(out)
        shutil.copytree(tmp_path / "frozen_copy", out)
        mark.unlink(missing_ok=True)
        hw2.simulate = broken
        try:
            with pytest.raises(error, match=why):
                hw2.cmd_test()
        finally:
            hw2.simulate = real_sim
        assert mark.exists() and not (out / "test/test_raw.json").exists()
        assert json.loads((out / "test/ledger.json").read_text())["test"]["status"] == "started"
        npz = out / "test/unvalidated_snap.npz"
        assert npz.exists() == (broken is not_finite)
        fake.calls.clear()
        with pytest.raises(RuntimeError, match="never rerun"):
            hw2.cmd_test()
        with pytest.raises(RuntimeError, match="ledger"):
            hw2.refuse_after_test()
        assert not fake.calls
    with np.load(npz) as z:                                                      # the NaN output is kept as evidence
        assert np.isnan(z["util_b"]).sum() == 1 and z["reg_b"].shape == (12, 8)
    (out / "test/ledger.json").unlink()
    mark.unlink()                                                                # even then the npz alone locks TEST
    with pytest.raises(RuntimeError, match="never rerun"):
        hw2.cmd_test()
    with pytest.raises(RuntimeError, match="no design step"):
        hw2.refuse_after_test()
    assert not fake.calls


# ------------------------------------------------------------------------------------------------ GPU (opt-in)
@gpu_opt
@pytest.mark.gpu
def test_gpu_run0_reproduces_archived_validation_and_composition(cks):
    assert torch.cuda.is_available()
    hw2.MODE["device"] = "cuda"
    hw2.prepare_torch("cuda")
    out = hw2.check_val_replay(cks)
    assert out["passed"], out
    assert hw2.check_composition(cks, 20_000, train_seeds(8))["passed"]
