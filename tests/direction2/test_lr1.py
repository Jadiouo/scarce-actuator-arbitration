"""LR1 (docs/direction2/design/lr1.md): the pre-run checks of section 7.2.  CPU only; no LR1 seed is ever simulated."""
import copy
import getpass
import json
from pathlib import Path
import re
import shutil
import socket

import numpy as np
import pytest
import torch

from scripts import hw2
from scripts import lr1
from scripts import report_lr1
from scripts import rt2
from scripts import rt2_lib as L
from scripts.d2_holdout_eval import read

torch.set_num_threads(1)
ROOT = Path(__file__).resolve().parents[2]
HONEST = L.honest_entry()["hash"]
TINY = dict(lr1.DRY_PARAMS, T=200, exclude=50, T_check=200, T_rehearse=100, belief_grid=17)
FIELDS = ("util_b", "reg_b", "pen")


# ------------------------------------------------------------------------------------------------ helpers
@pytest.fixture
def mode(tmp_path):
    """Rehearsal mode writing into a temporary directory; MODE is restored afterwards."""
    old = dict(lr1.MODE)
    lr1.MODE.update(dry=True, device="cpu", out=str(tmp_path), unlocked=False)
    yield tmp_path
    lr1.MODE.clear()
    lr1.MODE.update(old)


@pytest.fixture(scope="module")
def frozen(tmp_path_factory):
    """One dry manifest.  Its strategies and frozen items come from the real RT2 files, as officially."""
    old = dict(lr1.MODE)
    lr1.MODE.update(dry=True, device="cpu", out=str(tmp_path_factory.mktemp("frozen")), unlocked=False)
    try:
        lr1.freeze()
        return lr1.load_manifest()
    finally:
        lr1.MODE.clear()
        lr1.MODE.update(old)


@pytest.fixture(scope="module")
def rt2files():
    return lr1.rt2_sources()


def by_hash(m):
    return {e["hash"]: e for e in m["strategies"]}


def same(a, b):
    a, b = np.ascontiguousarray(np.asarray(a, float)), np.ascontiguousarray(np.asarray(b, float))
    return a.shape == b.shape and a.tobytes() == b.tobytes()


def names_machine_or_account(text):
    found = [n for n in (socket.gethostname(), getpass.getuser()) if re.search(rf"(?<![A-Za-z0-9]){re.escape(n)}(?![A-Za-z0-9])", text)]
    return found + ([str(Path.home())] if str(Path.home()) in text else [])


def fake_raws(m, gain):
    """Raw items whose per-seed gains are gain[hash] (0 where not given)."""
    n, ts = len(m["seeds"]["TEST"]), m["params"]["T"] - m["params"]["exclude"]
    base = np.arange(n, dtype=float)
    out = {}
    for name, it in lr1.items(m).items():
        u = np.zeros((len(it["entries"]), n, 3))
        for i, e in enumerate(it["entries"]):
            u[i, :, 1] = base + ts * np.asarray(gain.get(e["hash"], np.zeros(n)))
        snap = dict(util_b=u.tolist(), reg_b=np.zeros((len(u), n)).tolist(), pen=np.zeros((len(u), n, 3)).tolist())
        out[name] = dict(contract=dict(policies=[e["hash"] for e in it["entries"]]), snap=snap, T_score=ts, sha256=name)
    return out


# ------------------------------------------------------------------------------------------------ 1 the strategies
def test_strategy_sets(frozen, rt2files):
    rm, sel, labels = rt2files
    pool = rm["pool"]
    hw36 = [e for e in pool if "hw36" in e["tags"]]
    scan = [e for e in pool if "scan" in e["tags"]]
    assert len({e["hash"] for e in hw36}) == 36 and len({e["hash"] for e in scan}) == 160
    assert sum(e["name"].endswith("|e=0.0") for e in scan) == 40
    assert frozen["list"] == [e["hash"] for e in hw36]
    assert sum(e["name"].startswith("zshift|") for e in hw36) == 6                      # rows merged under another name
    star = read(ROOT / L.HW2_SEL_FILE)["selection"]["hw2_star"]
    star_hash = L.entry("x", "mlp", theta=hw2.make_policy(star).theta)["hash"]
    assert [e["hash"] for e in pool if "hw2_star" in e["aliases"]] == [star_hash] == [frozen["hw2_star"]]
    by = by_hash(frozen)
    for role in lr1.ROLES:
        s = sel["settings"][labels[role]]
        keys = frozen["roles"][role]
        assert (keys["a"], keys["b"]) == (s["a"]["hash"], s["b"]["hash"])
        ablated = by[keys["ablated"]]
        assert (ablated["name"], ablated["kind"]) == (f"ablated|{role}", "ablate") and ablated["theta"] == by[keys["b"]]["theta"]
    assert all(L.entry_hash(e) == e["hash"] for e in frozen["strategies"])
    items = lr1.items(frozen)
    assert list(items) == ["core__orig", "list__orig", "core__cstar", "list__cstar"]
    for role in lr1.ROLES:
        core, rows = items[f"core__{role}"]["entries"], items[f"list__{role}"]["entries"]
        assert (len(core), len(rows)) == (11, 37) and core[0]["hash"] == rows[0]["hash"] == HONEST
        assert len({e["hash"] for e in core + rows}) == 47
        for ents in (core, rows):
            assert len({e["name"] for e in ents}) == len(ents)
        assert {e["kind"] for e in core} == {"mlp", "feas", "mlp8", "ablate"} and {e["kind"] for e in rows} == {"mlp", "scols"}
    assert len(frozen["strategies"]) == 47


# ------------------------------------------------------------------------------------------------ 2 the frozen items
def test_frozen_items_are_recomputed_and_match_the_design(frozen, rt2files):
    want = dict(orig=("zshift|0.3", "scan|a=0.16|c=0.8|w=0.105|e=0.0", "scan|a=0.16|c=0.8|w=0.105|e=0.02"),
                cstar=("hw|edge_uninf thr band=0.1", "scan|a=0.08|c=0.7|w=0.05|e=0.0", "scan|a=0.08|c=0.8|w=0.105|e=0.06"))
    again = report_lr1.frozen_again(rt2files[0])                                       # code of its own
    by = by_hash(frozen)
    for role in lr1.ROLES:
        keys = [frozen["roles"][role][k] for k in ("list_frozen", "scan0_frozen", "scan_frozen")]
        assert tuple(by[h]["name"] for h in keys) == want[role]
        assert keys == [again[role][k] for k in ("list_frozen", "scan0_frozen", "scan_frozen")]
    assert frozen["roles"]["orig"]["scan_frozen"] == frozen["hw2_star"]


# ------------------------------------------------------------------------------------------------ 3-4 settings and gains
def test_settings(frozen):
    for name, it in lr1.items(frozen).items():
        h, length = (6.0, 2500.0) if it["role"] == "orig" else (21.4, 5000.0)
        c = L.sim_cfg(it["cfg"])
        assert (c["ad_h"], c["tol"], c["L"]) == (h, h, length), name
    assert (lr1.PARAMS["T"], lr1.PARAMS["T"] - lr1.PARAMS["exclude"]) == (100_000, 95_000)
    assert lr1.BLOCKS["TEST"] == (142_000_000, 1024)


def test_gain_formula_equals_rt2_on_stored_records(rt2files):
    rm, sel, labels = rt2files
    records = lr1.rt2_records(rm)
    for role in lr1.ROLES:
        s = sel["settings"][labels[role]]
        rows = lr1.stored_rows(records, lr1.SETTINGS[role])
        g = lr1.gains(rows[s["a"]["hash"]][0], rows[HONEST][0], 95_000)
        assert g.shape == (256,) and float(g.mean()) == s["G_AS"]


# ------------------------------------------------------------------------------------------------ 5-6 statistics
def test_bootstrap_by_hand():
    idx = np.array([[0, 0], [1, 1], [0, 1]])
    W = lr1.boot_weights(idx)
    assert same(W, [[1, 0], [0, 1], [.5, .5]])
    G = np.array([[1.0, 0.0], [0.0, 1.0]])
    assert same(lr1.resampled_max(W, G), [1, 1, .5])          # the maximum is chosen again: row 0 alone would give 1, 0, .5
    idx = lr1.boot_index(8, 10_000, 20261228)
    assert np.array_equal(idx, np.random.default_rng(20261228).integers(0, 8, size=(10_000, 8)))
    x = np.random.default_rng(1).standard_normal(8)
    assert np.allclose(lr1.boot_weights(idx) @ x, x[idx].mean(1), rtol=0, atol=1e-12)
    assert lr1.interval(np.arange(101.0)) == (2.5, 97.5)


def test_summary_ties_ratios_and_segments(frozen):
    m = copy.deepcopy(frozen)
    n = len(m["seeds"]["TEST"])
    wave = np.linspace(-1, 1, n) * 1e-4
    keys, first, second = m["roles"]["orig"], m["list"][3], m["list"][7]
    others = [h for h in m["list"] if h != keys["list_frozen"]]
    first, second = others[3], others[7]
    gain = {keys["list_frozen"]: .010 + wave, first: .012 + wave, second: .012 + wave, keys["scan0_frozen"]: .016 - wave,
            keys["scan_frozen"]: .020 + wave, keys["a"]: .030 + 2 * wave, keys["b"]: .022 + wave}
    s = lr1.summarize(m, fake_raws(m, gain))["settings"]["orig"]
    t = s["table"]
    assert t["list_max"]["hash"] == first and s["theta"]["argmax"] == t["list_max"]["name"]      # tie: the earlier pool row
    assert t["list_max"]["G"]["mean"] == pytest.approx(.012)
    assert s["theta"]["value"] == pytest.approx(.018) and s["theta"]["LB"] < s["theta"]["value"]
    assert t["a"]["ratio"] == dict(value=1.0, lo=1.0, hi=1.0)
    assert t["scan_frozen"]["ratio"]["value"] == pytest.approx(2 / 3)
    seg = s["segments"]
    assert sum(v["mean"] for v in seg["values"].values()) == pytest.approx(t["a"]["G"]["mean"] - t["list_frozen"]["G"]["mean"])
    assert sum(seg["share"].values()) == pytest.approx(1.0) and seg["largest"] == "scan_to_a"
    assert s["minus_list"]["scan_frozen"]["point_minus_max"] == pytest.approx(.008)


# ------------------------------------------------------------------------------------------------ 7 guards
def test_test_seeds_are_locked(frozen, mode, monkeypatch):
    m = frozen
    for offset in (0, 10**6, 2 * 10**6, 3 * 10**6):
        for purpose in ("rehearse", "reproduce", "check"):
            with pytest.raises(ValueError, match="locked"):
                lr1.guard(m, [142_000_000 + offset], purpose)
    with pytest.raises(ValueError, match="locked"):
        lr1.guard(m, m["seeds"]["TEST"], "test")
    with pytest.raises(ValueError, match="wrong seed split"):
        lr1.guard(m, m["seeds"]["TEST"], "rehearse")
    with pytest.raises(ValueError, match="unknown purpose"):
        lr1.guard(m, m["seeds"]["DS"], "train")
    monkeypatch.setattr(L, "run_mixed", lambda *a, **k: pytest.fail("the simulator was reached"))
    with pytest.raises(ValueError, match="locked"):
        lr1.simulate(m, lr1.SETTINGS["orig"], [L.honest_entry()], m["seeds"]["TEST"], 200, "test", lr1.make_backend(), 16384)
    lr1.MODE["unlocked"] = True
    with pytest.raises(ValueError, match="whole TEST block"):
        lr1.guard(m, m["seeds"]["TEST"][:-1], "test")
    lr1.guard(m, m["seeds"]["TEST"], "test")


def test_ledger_runs_an_item_once(mode):
    con = dict(n_policies=1, seeds=[1, 2], T_score=3, item="x")
    calls = []

    def runner():
        calls.append(1)
        return dict(T_score=3, snap=dict(util_b=np.ones((1, 2, 3)), reg_b=np.ones((1, 2)), pen=np.ones((1, 2, 3))))

    folder = mode / "test"
    first = lr1.ledger_once(folder, "x", con, runner)
    assert lr1.ledger_once(folder, "x", con, runner) == first and len(calls) == 1           # a raw file is read back
    with pytest.raises(ValueError, match="contract mismatch"):
        lr1.ledger_once(folder, "x", dict(con, T_score=4), runner)
    (folder / "x_raw.json").unlink()
    with pytest.raises(RuntimeError, match="never silently repeat"):
        lr1.ledger_once(folder, "x", con, runner)
    assert len(calls) == 1
    with pytest.raises(PermissionError):
        lr1.ledger_reset("x", "why")


def test_honest_is_zero_and_a_curve_without_under_report_is_not_changed_by_ablation(frozen):
    cfg, sd, by = lr1.SETTINGS["orig"], [500, 501, 502], by_hash(frozen)
    run = lambda e: L.run_batch(cfg, [e], sd, 600, 400, "cpu", None, 33)
    honest = run(L.honest_entry())
    adapter = run(L.entry("h", "scols", scols={}))
    assert same(lr1.gains(adapter["util_b"][0, :, 1], honest["util_b"][0, :, 1], 400), np.zeros(3))
    keys = frozen["roles"]["orig"]
    for key, unchanged in (("scan0_frozen", True), ("scan_frozen", False)):                   # e=0.0 and e=0.02
        theta = L.pad8(by[keys[key]]["theta"])
        x, y = run(L.entry("c", "mlp8", theta=theta)), run(L.entry("a", "ablate", theta=theta))
        assert all(same(x[f], y[f]) for f in FIELDS) == unchanged, key


# ------------------------------------------------------------------------------------------------ 8 one call or several
@pytest.mark.parametrize("role", lr1.ROLES)
def test_hand_written_rows_in_one_call_equal_several_calls(frozen, monkeypatch, role):
    rows = [by_hash(frozen)[h] for h in frozen["list"]]
    cfg, sd, calls, real = lr1.SETTINGS[role], [500, 501, 502], [], L.run_batch
    monkeypatch.setattr(L, "run_batch", lambda cfg, entries, *a: calls.append(len(entries)) or real(cfg, entries, *a))
    one = L.run_mixed(cfg, rows, sd, 600, 400, "cpu", batch_elements=36 * len(sd))
    split = L.run_mixed(cfg, rows, sd, 600, 400, "cpu", batch_elements=16 * len(sd))
    assert calls == [36, 16, 16, 4]
    assert all(same(one[f], split[f]) for f in FIELDS)


# ------------------------------------------------------------------------------------------------ 9 whole flow
def test_whole_flow_report_and_tampering(mode, monkeypatch, capsys):
    monkeypatch.setattr(lr1, "DRY_PARAMS", TINY)
    args = ["--dry", "--out", str(mode)]
    lr1.main(["freeze", *args])
    with pytest.raises(RuntimeError, match="already exists"):
        lr1.main(["freeze", *args])
    with pytest.raises(ValueError, match="preflight"):
        lr1.main(["run", *args])
    lr1.main(["preflight", *args])
    with pytest.raises(ValueError, match="rehearse"):
        lr1.main(["run", *args])
    assert not (mode / "test").exists()
    lr1.main(["rehearse", *args])
    first = read(mode / "rehearsal.json")["items"]
    for row in first.values():
        assert row["T"] == 100 and row["estimated_full_wall_s"] == pytest.approx(row["wall_s"] * 2)
    with monkeypatch.context() as mp:                                                  # passed items are not run again
        mp.setattr(lr1, "simulate", lambda *a, **k: pytest.fail("a passed item was rehearsed twice"))
        lr1.main(["rehearse", *args])
        m = lr1.load_manifest()
        lr1.require_checks(m)
        mp.setattr(lr1, "code_shas", lambda: {"scripts/lr1.py": "amended"})           # records of other code do not count
        with pytest.raises(ValueError, match="preflight"):
            lr1.require_checks(m)
        with pytest.raises(pytest.fail.Exception, match="twice"):
            lr1.rehearse()
    third = mode / "third"                                                             # the honest comparison in rehearsal
    third.mkdir()
    for f in ("manifest.json", "seed_audit.json", "preflight.json"):
        shutil.copy(mode / f, third / f)
    real = lr1.simulate

    def skewed(m, cfg, entries, sd, T, purpose, be, batch_elements):
        out = real(m, cfg, entries, sd, T, purpose, be, batch_elements)
        if purpose in ("rehearse", "test") and len(entries) == 37:
            out["util_b"][0, 0, 1] += 1e-9
        return out

    with monkeypatch.context() as mp:
        mp.setattr(lr1, "simulate", skewed)
        lr1.MODE["out"] = str(third)
        with pytest.raises(SystemExit, match="honest values"):
            lr1.rehearse()
        rows = read(third / "rehearsal.json")["items"]
        assert [rows[k]["ok"] for k in ("core__orig", "list__orig")] == [False, False]
        with pytest.raises(ValueError, match="rehearse"):
            lr1.require_checks(lr1.load_manifest())
        lr1.MODE["out"] = str(mode)
    other = mode / "other"                                                             # a second copy for the honest check
    other.mkdir()
    for f in ("manifest.json", "seed_audit.json", "preflight.json", "rehearsal.json"):
        shutil.copy(mode / f, other / f)
    lr1.main(["run", *args])
    lr1.main(["report", *args])
    lr1.main(["status", *args])
    assert report_lr1.main(["--out", str(mode)]) == 0
    rep, result = read(mode / "report.json"), read(mode / "result.json")
    assert rep["rehearsal"] and rep["checks"] > 500 and rep["mismatches"] == [] and result["rehearsal"]
    ledger = read(mode / "test" / "ledger.json")
    assert set(ledger) == set(report_lr1.ITEMS) and {e["status"] for e in ledger.values()} == {"completed"}
    for name in report_lr1.ITEMS:
        assert max(read(mode / "test" / f"{name}_raw.json")["contract"]["seeds"]) < 1000   # old TRAIN seeds only
    assert set(read(mode / "rehearsal.json")["items"]) == set(report_lr1.ITEMS)
    assert "u1" not in (mode / "rehearsal.json").read_text()

    with monkeypatch.context() as mp:                                                  # a second run simulates nothing
        mp.setattr(lr1, "simulate", lambda *a, **k: pytest.fail("a TEST item was run twice"))
        lr1.main(["run", *args])
    assert read(mode / "result.json") == result

    good = (mode / "result.json").read_text()
    bad = json.loads(good)
    bad["settings"]["orig"]["theta"]["LB"] += 1e-6
    (mode / "result.json").write_text(json.dumps(bad))
    assert report_lr1.main(["--out", str(mode)]) == 1
    (mode / "result.json").write_text(good)

    raw_path, ledger_path = mode / "test" / "core__orig_raw.json", mode / "test" / "ledger.json"
    before = raw_path.read_text(), ledger_path.read_text()
    raw = json.loads(before[0])
    raw["snap"]["util_b"][1][0][1] += 1.0                                              # edited, not resealed
    raw_path.write_text(json.dumps(raw))
    assert any("core__orig checksum" in x for x in report_lr1.recompute(mode)["mismatches"])
    raw["sha256"] = rt2.digest({k: v for k, v in raw.items() if k != "sha256"})        # resealed, ledger made to agree
    raw_path.write_text(json.dumps(raw))
    led = json.loads(before[1])
    led["core__orig"]["raw_sha256"] = rt2.sha(raw_path)
    ledger_path.write_text(json.dumps(led))
    found = report_lr1.recompute(mode)["mismatches"]
    assert any(x.startswith("result.settings.orig") for x in found) and not any("checksum" in x for x in found)
    raw_path.write_text(before[0])
    ledger_path.write_text(before[1])
    assert report_lr1.recompute(mode)["mismatches"] == []

    lr1.MODE["out"] = str(other)
    monkeypatch.setattr(lr1, "simulate", skewed)
    with pytest.raises(ValueError, match="honest values"):
        lr1.run()
    assert not (other / "result.json").exists() and lr1.MODE["unlocked"] is False


# ------------------------------------------------------------------------------------------------ 10 official mode
def test_preflight_compares_with_the_stored_bits(frozen, mode, monkeypatch):
    """The official comparison with a fake simulator that returns what RT2 stored."""
    m = dict(frozen, dry=False, params=lr1.PARAMS, seeds={k: lr1.block_seeds(k, dry=False) for k in lr1.BLOCKS})
    lr1.MODE.update(dry=False)
    records = {tuple(rec["contract"]["policies"]) + (rec["contract"]["cfg"]["tol"],): rec for _, rec in lr1.rt2_records(lr1.rt2_sources()[0])}
    skew, asked = dict(u1=0.0, reg=0.0, alpha=0.0), []

    def fake(m_, cfg, entries, sd, T, purpose, be, batch_elements):
        lr1.guard(m_, sd, purpose)
        asked.append((purpose, len(entries), len(sd), T))
        p, s = len(entries), len(sd)
        out = dict(util_b=np.zeros((p, s, 3)), reg_b=np.zeros((p, s)), pen=np.zeros((p, s, 3)))
        if purpose == "reproduce":
            rec = records[tuple(e["hash"] for e in entries) + (cfg["tol"],)]
            out["util_b"][:, :, 1] = np.asarray(rec["u1"]) + skew["u1"]
            if "reg" in rec:
                out["reg_b"] = np.asarray(rec["reg"]) + skew["reg"]
                out["pen"] = np.asarray(rec["alpha"])[:, :, None] + skew["alpha"]    # its mean over the agents is alpha itself
        return out

    monkeypatch.setattr(lr1, "load_manifest", lambda clean=True: m)
    monkeypatch.setattr(lr1, "simulate", fake)
    lr1.preflight()
    rec = rt2.read_sealed(mode / "preflight.json")
    assert rec["passed"] and len(rec["rows"]) == 12
    assert sorted({(r["setting"], r["kind"]) for r in rec["rows"]}) == sorted(
        (role, k) for role in lr1.ROLES for k in (*lr1.PREFLIGHT_KINDS, "honest", "ablate"))
    assert {r["n_policies"] for r in rec["rows"] if r["kind"] == "honest"} == {1}
    assert {r["n_policies"] for r in rec["rows"] if r["kind"] == "scols"} == {38}
    assert {(s, T) for p, _, s, T in asked if p == "reproduce"} == {(256, 100_000)}      # RT2 selection seeds, never its TEST
    assert {(s, T) for p, _, s, T in asked if p == "check"} == {(4, 11_000)}
    assert lr1.PARAMS["T_check"] - lr1.PARAMS["exclude"] == 6000                         # the step the comparison reaches
    for field in skew:
        skew[field] = 1e-12
        with pytest.raises(SystemExit, match="bitwise"):
            lr1.preflight()
        rows = rt2.read_sealed(mode / "preflight.json")["rows"]
        bad = {r["kind"] for r in rows if not r["ok"]}
        assert bad == ({"mlp", "scols", "feas", "mlp8", "honest"} if field == "u1" else {"honest"}), field
        skew[field] = 0.0
    skew["reg"] = 1e-12
    with pytest.raises(SystemExit):
        lr1.preflight()
    with pytest.raises(ValueError, match="preflight"):
        lr1.require_checks(m)


def test_one_shot_marker_follows_the_ledger_and_report_holds_its_own_constants(frozen, mode, monkeypatch):
    """Official mode with a fake simulator; the git common directory is redirected, nothing is written below .git."""
    real_git = rt2.git
    real_marker = ROOT / real_git("rev-parse", "--git-common-dir") / lr1.MARKER
    before = real_marker.read_text() if real_marker.exists() else None
    gitdir = mode / "gitdir"
    gitdir.mkdir()
    monkeypatch.setattr(rt2, "git", lambda *a: str(gitdir) if "--git-common-dir" in a else real_git(*a))
    lr1.MODE.update(dry=False)
    (mode / "seed_audit.json").write_text("{}")
    m = dict(frozen, dry=False, params=json.loads(json.dumps(lr1.PARAMS)), seed_audit_sha256=rt2.sha(mode / "seed_audit.json"),
             seeds={k: lr1.block_seeds(k, dry=False) for k in lr1.BLOCKS})
    m["sha256"] = rt2.digest({k: v for k, v in m.items() if k != "sha256"})
    rt2.write(mode / "manifest.json", m)
    calls = []

    def fake(m_, cfg, entries, sd, T, purpose, be, batch_elements):
        lr1.guard(m_, sd, purpose)
        calls.append(len(entries))
        p, s = len(entries), len(sd)
        u = np.zeros((p, s, 3))
        for i, e in enumerate(entries):
            k = 0 if e["hash"] == HONEST else int(e["hash"][:4], 16)
            u[i, :, 1] = np.arange(s) + k / 100 * (1 + np.arange(s) % 3)
        return dict(util_b=u, reg_b=np.zeros((p, s)), pen=np.zeros((p, s, 3)))

    def busy():
        raise SystemExit(75)

    monkeypatch.setattr(lr1, "load_manifest", lambda clean=True: m)
    monkeypatch.setattr(lr1, "require_checks", lambda m_: None)
    monkeypatch.setattr(lr1, "simulate", fake)
    marker, ledger = gitdir / lr1.MARKER, mode / "test" / "ledger.json"

    with monkeypatch.context() as mp:                                   # another account holds the GPU at the start
        mp.setattr(lr1, "check_yield", busy)
        with pytest.raises(SystemExit):
            lr1.run()
    assert not marker.exists() and not ledger.exists() and calls == []

    monkeypatch.setattr(lr1, "check_yield", lambda: None)
    lr1.run()                                                           # the same command again reaches the simulator
    assert calls == [11, 37, 11, 37] and marker.read_text().strip() == m["sha256"]

    ledger.unlink()                                                     # deleting the ledger does not open a second run
    with pytest.raises(ValueError, match="ledger is gone"):
        lr1.run()
    assert len(calls) == 4 and not ledger.exists()
    assert (real_marker.read_text() if real_marker.exists() else None) == before

    # the report: the ledger is restored from the raw files, then the official constants and the names are its own
    led = {p.name[:-len("_raw.json")]: dict(status="completed", raw_sha256=rt2.sha(p), contract_sha256=rt2.digest(read(p)["contract"]))
           for p in (mode / "test").glob("*_raw.json")}
    ledger.write_text(json.dumps(led))
    assert report_lr1.recompute(mode)["mismatches"] == []
    bad = json.loads(json.dumps(m))
    bad["params"]["boot_seed"] += 1
    (mode / "manifest.json").write_text(json.dumps(bad))
    found = report_lr1.recompute(mode)["mismatches"]
    assert any(x.startswith("params boot_seed") for x in found) and not any(x.startswith("result.") for x in found)
    bad = json.loads(json.dumps(m))
    next(e for e in bad["strategies"] if e["name"] == "zshift|0.3")["name"] = "zshift|0.5"
    (mode / "manifest.json").write_text(json.dumps(bad))
    assert any(x.startswith("strategy name") for x in report_lr1.recompute(mode)["mismatches"])


def test_official_freeze_in_a_temporary_directory(mode, monkeypatch):
    lr1.MODE.update(dry=False)
    monkeypatch.setattr(lr1, "require_gpu", lambda: None)
    with monkeypatch.context() as mp:
        for text, draft in (("# t\n\n**草稿：未凍結**（第二版）。\n", True), ("# t\n\n**已凍結**（第二版）。\n- 原為草稿\n", False)):
            (mode / "design.md").write_text(text, encoding="utf-8")
            mp.setattr(lr1, "DESIGN", str(mode / "design.md"))
            assert lr1.design_is_draft() is draft
    with monkeypatch.context() as mp:
        mp.setattr(lr1, "committed_clean", lambda p: True)
        mp.setattr(lr1, "design_is_draft", lambda: True)
        with pytest.raises(ValueError, match="草稿"):
            lr1.freeze()
    assert not (mode / "manifest.json").exists()
    with monkeypatch.context() as mp:
        mp.setattr(lr1, "design_is_draft", lambda: False)
        mp.setattr(lr1, "committed_clean", lambda p: True)
        lr1.freeze()
        m = lr1.load_manifest()
    assert m["seeds"]["TEST"] == list(range(142_000_000, 142_001_024)) and len(m["strategies"]) == 47
    audit = read(mode / "seed_audit.json")
    assert audit["report"]["new_expanded"] == 4096 and audit["report"]["intersection"] == 0
    assert set(m["code_sha256"]) == set(lr1.CODE_FILES) and m["environment_differs_from_rt2"] is not None
    assert {f"{lr1.RT2_DIR}/manifest.json", L.HW2_SEL_FILE} <= set(m["inputs_sha256"])
    for f in ("manifest.json", "seed_audit.json"):
        assert not names_machine_or_account((mode / f).read_text()), f
    for call in (lr1.load_manifest, lr1.run):                                          # nothing opens without the commit
        with pytest.raises(ValueError, match="uncommitted"):
            call()
    assert not (mode / "test").exists()


def test_official_modes_need_a_gpu_and_dry_runs_stay_out_of_results(mode):
    with pytest.raises(SystemExit):
        lr1.main(["run", "--device", "cpu"])
    with pytest.raises(SystemExit):
        lr1.main(["run", "--out", str(mode)])
    with pytest.raises(SystemExit):
        lr1.main(["freeze", "--dry", "--out", str(ROOT / lr1.OUT_DIR / "x")])
    assert not (ROOT / lr1.OUT_DIR / "x").exists()


def test_new_files_name_no_machine_account_or_home():
    for rel in ("scripts/lr1.py", "scripts/report_lr1.py", "tests/direction2/test_lr1.py", lr1.DESIGN):
        assert not names_machine_or_account((ROOT / rel).read_text(encoding="utf-8")), rel
