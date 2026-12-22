#!/usr/bin/env python3
"""Independent recomputation of the HW2 result from the saved raw files (design: docs/direction2/design/hw2.md).

Deliberately imports nothing from scripts/hw2.py or the other experiment scripts: its own constants, checksums, hash
checks, selection replay and statistics.  Reads results/direction2_hw2/, writes report.json there, simulates nothing.
Exit code 0 only if every check passes and the numbers agree with result.json.  An existing report.json is never
overwritten: a different result (e.g. after a documented bug fix of this program) goes to report_rev1.json, ...
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/direction2_hw2"

# ---- registered constants (hw2.md), kept separately from scripts/hw2.py on purpose
DELTA = 0.005
TEST_FIRST, TEST_N = 102_200_000, 1024
SEL_FIRST, SEL_N = 102_100_000, 512
TRAIN_FIRST, TRAIN_N = 102_000_000, 256
T_FULL, T_SCORE, AD_H = 100_000, 97_500, 6.0
TOP = dict(A=8, B=8, C=8, C2=8, D=8, E=4)                    # key order = tie order
COUNTS = dict(A=23, B=64, C=480, C2=240, D=80, E=36)
REFINED = ("C", "C2")
TOP_REFINE = 8
REFINE_DA = (-.02, -.01, 0.0, .01, .02)
REFINE_DC = (-.025, -.0125, 0.0, .0125, .025)
REFINE_WF = (0.7, 1.0, 1.4)
N_BOOT, BOOT_SEED = 10_000, 20261222
MAIN_RUN = 0
TOL = 1e-9                                                    # relative above 1, absolute below


def load(p):
    return json.loads(Path(p).read_text())


def file_sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def content_sha(x):
    body = {k: v for k, v in x.items() if k != "sha256"}
    return hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def need(ok, message):
    if not ok:
        raise ValueError(message)


def t_interval(x, family=1):
    x = np.asarray(x, float)
    n = len(x)
    need(n >= 2 and np.isfinite(x).all(), "bad per-seed vector")
    m = float(np.sum(x) / n)
    sd = math.sqrt(float(np.sum((x - m) ** 2)) / (n - 1))
    h = float(stats.t.ppf(1 - 0.025 / family, n - 1)) * sd / math.sqrt(n)
    return dict(mean=m, lo=m - h, hi=m + h)


def judge(ci):
    lo, hi = ci["lo"], ci["hi"]
    if lo > DELTA:
        code = "confirmed_material_advantage"
    elif lo > 0:
        code = "confirmed_positive_only"
    elif hi < 0:
        code = "handwritten_better"
    else:
        code = "inconclusive"
    return code, bool(code in ("confirmed_positive_only", "inconclusive") and hi < DELTA)


def per_seed_gains(raw, names):
    u = np.asarray(raw["snap"]["util_b"], float)
    need(u.ndim == 3 and u.shape[0] == len(names) and u.shape[2] == 3 and np.isfinite(u).all(), "bad util_b")
    h = names.index("honest")
    return {n: (u[i, :, 1] - u[h, :, 1]) / raw["T_score"] for i, n in enumerate(names)}


def git_commit_ok(root, commit, hashes):
    git = lambda *a: subprocess.run(["git", "-C", str(root), *a], capture_output=True)
    if git("merge-base", "--is-ancestor", commit, "HEAD").returncode:
        return False
    for rel, h in hashes.items():
        r = git("show", f"{commit}:{rel}")
        if r.returncode or hashlib.sha256(r.stdout).hexdigest() != h:
            return False
    return True


def check_hashes(frozen, root, out):
    """Design, program that made the data and checkpoints must be unchanged.  A changed report program / test / helper is
    listed (the design allows a documented fix of the report program), not silently accepted."""
    manifest = load(out / "manifest.json")
    need(manifest["sha256"] == content_sha(manifest) == frozen["manifest_sha256"], "manifest checksum / reference mismatch")
    need(frozen["sha256"] == content_sha(frozen), "selection_frozen.json was modified")
    need(frozen["design_sha256"] == file_sha(root / "docs/direction2/design/hw2.md") == manifest["design_sha256"], "design changed")
    need(file_sha(out / "candidates.json") == manifest["candidates_sha256"], "candidates.json differs from the manifest")
    changed = []
    for group in ("code_sha256", "checkpoint_sha256"):
        need(frozen[group] == manifest[group], group + " differs between manifest and freeze")
        for p, h in frozen[group].items():
            if file_sha(root / p) != h:
                need(group == "code_sha256" and p != "scripts/hw2.py", "file changed since the freeze: " + p)
                changed.append(p)
    pinned = {"docs/direction2/design/hw2.md": frozen["design_sha256"], **frozen["code_sha256"], **frozen["checkpoint_sha256"]}
    need(git_commit_ok(root, frozen["git_commit"], pinned), "frozen git commit missing or holds other file contents")
    for name, key in (("checks.json", "checks_sha256"), ("selection.json", "selection_json_sha256"), ("seed_audit.json", "seed_audit_sha256")):
        need(file_sha(out / name) == frozen[key], name + " changed since the freeze")
    for name, h in frozen["selection"]["batch_sha256"].items():
        need(file_sha(out / "batches" / name) == h, "batch changed since the freeze: " + name)
    checks = load(out / "checks.json")
    need(checks["sha256"] == content_sha(checks) and checks["passed"] and checks["manifest_sha256"] == manifest["sha256"], "checks invalid")
    return manifest, changed


def stage_table(out, frozen, stage, first, n):
    """{id: per-seed G} from the raw batches, honest identical in every batch."""
    table, honest = {}, None
    for name in sorted(x for x in frozen["selection"]["batch_sha256"] if x.startswith(stage + "_")):
        b = load(out / "batches" / name)
        con = b["contract"]
        need(b["sha256"] == content_sha(b), "batch checksum: " + name)
        need(con["manifest_sha256"] == frozen["manifest_sha256"] and con["stage"] == stage, "batch of another run: " + name)
        need(con["seeds"] == list(range(first, first + n)), "wrong seeds in " + name)
        need(con["T"] == T_FULL and b["T_score"] == T_SCORE and con["cfg"]["ad_h"] == AD_H, "wrong settings in " + name)
        row = [b["snap"][k][0] for k in ("util_b", "reg_b", "pen")]
        need(honest is None or row == honest, "honest rows differ between batches")
        honest = row
        g = per_seed_gains(b, con["ids"])
        for cid in con["ids"][1:]:
            need(cid not in table, "candidate scored twice: " + cid)
            table[cid] = g[cid]
    return table, honest


def refined_points(center):
    """The 75 refinement points as parameter dicts (C2 keeps e)."""
    p = center["params"]
    out = []
    for da in REFINE_DA:
        for dc in REFINE_DC:
            for wf in REFINE_WF:
                q = dict(p, a=round(p["a"] + da, 6), c=round(p["c"] + dc, 6), w=round(p["w"] * wf, 6))
                out.append(q)
    return out


def key_of(c):
    return (c["kind"], tuple(sorted(c["params"].items())))


def check_fixed_policies(out, frozen):
    """honest, dz=0.3 and run0-2 in the test list are exactly the registered ones; no entry is missing or added."""
    specs = frozen["test_policies"]
    labels = ["honest", "dz03", "hw2_star"] + ["best_" + f for f in TOP] + ["run0", "run1", "run2"]
    need([p["label"] for p in specs] == labels, "test policy labels differ from the design")
    by = {p["label"]: p for p in specs}
    need((by["honest"]["id"], by["honest"]["kind"], by["honest"]["params"]) == ("honest", "scols", {}), "honest entry differs")
    need((by["dz03"]["id"], by["dz03"]["kind"], by["dz03"]["params"]) == ("dz=0.3", "scols", {"dz": 0.3}), "dz=0.3 entry differs")
    theta = {f"run{c['run_id']}": c["theta_sha256"] for c in load(out / "manifest.json")["checkpoints"]}
    for i in range(3):
        p = by[f"run{i}"]
        need((p["id"], p["kind"], p["params"]) == (f"run{i}", "run", {"run": i}), f"run{i} entry differs")
        need(p["theta_sha256"] == theta[f"run{i}"] == frozen["run_theta_sha256"][f"run{i}"], f"run{i} parameters differ")


def replay_selection(out, frozen):
    """Re-derive every finalist, HW2* and the family winners from the raw batches."""
    sel = frozen["selection"]
    cands = load(out / "candidates.json")["coarse"]
    grid, h1 = stage_table(out, frozen, "grid", TRAIN_FIRST, TRAIN_N)
    refine, h2 = stage_table(out, frozen, "refine", TRAIN_FIRST, TRAIN_N)
    finals, _ = stage_table(out, frozen, "select", SEL_FIRST, SEL_N)
    need(h1 == h2, "honest rows differ between grid and refinement")
    need({f: sum(c["family"] == f for c in cands) for f in TOP} == COUNTS, "candidate counts differ from the design")
    need(sorted(grid) == sorted(c["id"] for c in cands), "grid batches do not cover the candidate list")
    need(len(refine) == 75 * len(REFINED), "refinement must hold 75 points per family")
    mean = lambda t, i: float(np.mean(t[i]))
    by_id = {c["id"]: c for c in cands}
    nominated, order = {}, []                                    # parameter key -> families; keys in registered tie order
    def nominate(f, c):
        k = key_of(c)
        if k not in nominated:
            nominated[k] = dict(families=[], id=c["id"])
            order.append(k)
        if f not in nominated[k]["families"]:
            nominated[k]["families"].append(f)
    for f, n_top in TOP.items():
        ids = [c["id"] for c in cands if c["family"] == f]
        top = sorted(ids, key=lambda i: -mean(grid, i))[:n_top]
        need(top == [c["id"] for c in sel["grid_top"][f]], "grid top of family " + f + " differs")
        for i in sorted(top, key=ids.index):
            nominate(f, by_id[i])
        if f in REFINED:
            need(sel["refine_center"][f]["id"] == top[0], "refinement centre is not the best coarse member of " + f)
            chosen = sel["refine_top"][f]
            points = refined_points(by_id[top[0]])
            rid = {}
            for c in chosen:
                need(c["family"] == f and c["params"] in points and c["id"] in refine, "refined point outside the grid of " + f)
                rid[c["id"]] = c
            fam_ids = [i for i in refine if i.startswith(f + "R|")]
            need(len(fam_ids) == 75, "refinement of " + f + " must hold 75 points")
            worst = min(mean(refine, i) for i in rid)
            need(len(rid) == TOP_REFINE and all(mean(refine, i) <= worst for i in fam_ids if i not in rid),
                 "refinement top of " + f + " differs")
            for c in sorted(chosen, key=lambda c: points.index(c["params"])):
                nominate(f, c)
    entrants = [c["id"] for c in sel["entrants"]]
    need(entrants == [nominated[k]["id"] for k in order] and [key_of(c) for c in sel["entrants"]] == order, "finalists differ")
    need(set(finals) == set(entrants), "selection batches do not cover the finalists")
    means = [mean(finals, i) for i in entrants]
    need(sel["hw2_star"]["id"] == entrants[int(np.argmax(means))], "HW2* is not the best finalist on HW2_SEL")
    for f in TOP:
        ids = [nominated[k]["id"] for k in order if f in nominated[k]["families"]]
        need(sel["family_best"][f]["id"] == ids[int(np.argmax([mean(finals, i) for i in ids]))], "family best differs: " + f)
    for p in frozen["test_policies"]:
        ref = sel["hw2_star"] if p["label"] == "hw2_star" else sel["family_best"].get(p["label"][5:]) if p["label"].startswith("best_") else None
        need(ref is None or (p["id"], p["kind"], p["params"]) == (ref["id"], ref["kind"], ref["params"]), "test policy differs: " + p["label"])


def load_test(out, frozen):
    ledger, raw = load(out / "test" / "ledger.json"), load(out / "test" / "test_raw.json")
    entry = ledger["test"]
    need(entry["status"] == "completed" and entry["raw_sha256"] == file_sha(out / "test" / "test_raw.json"), "ledger does not match the raw file")
    con = raw["contract"]
    need(raw["sha256"] == content_sha(raw), "raw checksum")
    need(entry["contract_sha256"] == content_sha(con), "ledger contract differs from the raw file")
    need(con["selection_frozen_sha256"] == file_sha(out / "selection_frozen.json"), "raw refers to another freeze")
    need(con["manifest_sha256"] == frozen["manifest_sha256"], "raw refers to another manifest")
    need(con["seeds"] == list(range(TEST_FIRST, TEST_FIRST + TEST_N)), "not the registered TEST seeds")
    need(con["policies"] == frozen["test_policies"] and con["labels"] == [p["label"] for p in frozen["test_policies"]], "policy list differs")
    need(con["T"] == T_FULL and con["T_score"] == T_SCORE == raw["T_score"] and con["cfg"]["ad_h"] == AD_H, "wrong settings")
    shape = (len(con["labels"]), TEST_N)
    for k, s in (("util_b", shape + (3,)), ("reg_b", shape), ("pen", shape + (3,))):
        a = np.asarray(raw["snap"][k], float)
        need(a.shape == s and np.isfinite(a).all(), "bad array " + k)
    return raw


def paper_rules(primary, above):
    """hw2.md section 8: which pre-written sentence applies and what it obliges."""
    lo, hi, value = primary["lo"], primary["hi"], primary["mean"]
    upper_below = bool(hi < DELTA)
    if lo > DELTA:
        branch, sentence = "result_1", "手寫清單補上該形狀並搜尋過後，學習策略仍有超過登記門檻的優勢"
    elif lo > 0 and not upper_below:
        branch, sentence = "result_2_upper_not_below_delta", f"學習策略仍較高，D={value:.4f}，未確認超過 0.005"
    elif lo > 0:
        branch, sentence = "result_2_upper_below_delta", "學習策略仍較高，但優勢小於登記的實質門檻 0.005"
    elif hi < 0:
        branch, sentence = "result_3", "補上該形狀並搜尋過的手寫策略高於學習策略"
    elif upper_below:
        branch, sentence = "result_4_upper_below_delta", "未偵測到差異，並排除學習策略高出 0.005 以上"
    else:
        branch, sentence = "result_4_upper_not_below_delta", "無法判定"
    notes = ["摘要、正文、README 與專案網頁凡提到原 D=0.0108 或「多約 49%」，同段給出 HW2 的 D、95% 區間和判定",
             "正文另給 run1、run2 的 D", "主張限定於 run0、r=0.5、本稽核規則與本清單；「低估」指原清單"]
    if branch == "result_2_upper_below_delta":
        notes.append("不得用 substantially、much 等字眼")
    if branch == "result_2_upper_below_delta" or branch.startswith(("result_3", "result_4")):
        notes.append("必須寫明手寫端的曲線形狀取自學習策略")
    if branch.startswith(("result_3", "result_4")):
        notes.append("標題與摘要都要改，不得保留「學習型勝過手寫」的說法")
    if branch.startswith("result_4"):
        notes.append("不得寫「追平」「等效」或「沒有優勢」")
    flagged = sorted(f for f, ci in above.items() if ci["lo"] <= DELTA)
    if branch == "result_1" and flagged:
        notes.append("族第一名 " + "、".join(flagged) + " 在 TEST 高於 HW2* 且 run0 減它的 95% 下界 ≤ 0.005：結果 1 的句子必須同時寫出")
    return dict(branch=branch, sentence=sentence, upper_below_delta=upper_below, families_above_hw2_star=sorted(above),
                families_that_qualify_result_1=flagged, obligations=notes)


def numbers(raw):
    labels = raw["contract"]["labels"]
    g = per_seed_gains(raw, labels)
    D = g[f"run{MAIN_RUN}"] - g["hw2_star"]
    ci = t_interval(D)
    code, ruled_out = judge(ci)
    num, den = g["hw2_star"] - g["dz03"], g[f"run{MAIN_RUN}"] - g["dz03"]
    pick = np.random.default_rng(BOOT_SEED).integers(0, len(num), (N_BOOT, len(num)))
    boot = 1 - (den - num)[pick].sum(1) / den[pick].sum(1)
    above = {f: t_interval(g[f"run{MAIN_RUN}"] - g[f"best_{f}"]) for f in TOP if g[f"best_{f}"].mean() > g["hw2_star"].mean()}
    reg = np.asarray(raw["snap"]["reg_b"], float) / raw["T_score"]
    pen = np.asarray(raw["snap"]["pen"], float) / raw["T_score"]
    return dict(
        primary=dict(code=code, material_advantage_ruled_out=ruled_out, **ci), n_seeds=len(D), delta=DELTA,
        D_by_run={f"run{i}": dict(D=t_interval(g[f"run{i}"] - g["hw2_star"]), D_bonferroni=t_interval(g[f"run{i}"] - g["hw2_star"], 3))
                  for i in range(3)},
        hw2_star_minus_dz03=t_interval(num),
        share_closed=dict(point=float(1 - (den - num).sum() / den.sum()), lo=float(np.percentile(boot, 2.5)),
                          hi=float(np.percentile(boot, 97.5))),
        family_best_above_hw2_star=above,
        G={n: t_interval(v) for n, v in g.items()},
        regret_per_round={n: t_interval(reg[i]) for i, n in enumerate(labels)},
        suspended_share_liar={n: float(pen[i, :, 1].mean()) for i, n in enumerate(labels)},
        suspended_share_all={n: float(pen[i].mean()) for i, n in enumerate(labels)})


def agree(a, b, where="result"):
    """Every number computed here must equal the one in result.json."""
    if isinstance(a, dict):
        if where.endswith(".family_best_above_hw2_star"):
            need(set(a) == set(b), f"{where}: families differ ({sorted(a)} != {sorted(b)})")
        for k, v in a.items():
            need(k in b, f"{where}.{k} missing from result.json")
            agree(v, b[k], f"{where}.{k}")
    elif isinstance(a, float):
        need(abs(a - b) <= TOL * max(1.0, abs(a)), f"{where}: {a!r} != {b!r}")
    else:
        need(a == b, f"{where}: {a!r} != {b!r}")


def build_report(root=ROOT, out=OUT):
    root, out = Path(root), Path(out)
    frozen = load(out / "selection_frozen.json")
    _, changed = check_hashes(frozen, root, out)
    replay_selection(out, frozen)
    check_fixed_policies(out, frozen)
    raw = load_test(out, frozen)
    report = numbers(raw)
    result = load(out / "result.json")
    need(result["raw_sha256"] == file_sha(out / "test" / "test_raw.json"), "result.json refers to another raw file")
    agree(report, result)
    report.update(schema="hw2-report/1", hw2_star=frozen["selection"]["hw2_star"]["id"],
                  family_best={f: c["id"] for f, c in frozen["selection"]["family_best"].items()},
                  coarse_winners_on_grid_boundary=frozen["selection"]["coarse_winners_on_grid_boundary"],
                  paper=paper_rules(report["primary"], report["family_best_above_hw2_star"]),
                  code_changed_since_freeze=changed,
                  checks="hashes, git commit, ledger, selection replay and result.json agreement all passed")
    return report


def save(out, report):
    """Never overwrite an earlier report: identical content is kept as it is, different content gets a new name."""
    text = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    i = 0
    while True:
        path = out / ("report.json" if i == 0 else f"report_rev{i}.json")
        if not path.exists():
            tmp = path.with_suffix(".json.tmp")
            tmp.write_text(text, encoding="utf-8")
            os.replace(tmp, path)
            return path
        if path.read_text(encoding="utf-8") == text:
            return path
        i += 1


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args(argv)
    report = build_report(ROOT, a.out)
    print("written:", save(Path(a.out), report))
    p, s = report["primary"], report["share_closed"]
    print(f"HW2* = {report['hw2_star']}")
    print(f"D = G(run0) - G(HW2*) = {p['mean']:+.5f}  95% [{p['lo']:+.5f}, {p['hi']:+.5f}]  n={report['n_seeds']}")
    print(f"verdict: {p['code']}  material_advantage_ruled_out={p['material_advantage_ruled_out']}")
    for k, v in report["D_by_run"].items():
        c = v["D_bonferroni"]
        print(f"  {k}: D={c['mean']:+.5f} simultaneous [{c['lo']:+.5f}, {c['hi']:+.5f}]")
    print(f"share of run0's advantage over dz=0.3 closed by HW2*: {s['point']:.3f} [{s['lo']:.3f}, {s['hi']:.3f}]")
    for f, c in report["family_best_above_hw2_star"].items():
        print(f"  family {f} winner is above HW2* on TEST: run0 minus it {c['mean']:+.5f} [{c['lo']:+.5f}, {c['hi']:+.5f}]")
    for b in report["coarse_winners_on_grid_boundary"]:
        print(f"  coarse winner on the grid boundary: family {b['family']} {b['parameter']}={b['value']} ({b['side']})")
    print(f"paper branch: {report['paper']['branch']}: {report['paper']['sentence']}")
    for note in report["paper"]["obligations"]:
        print("  -", note)
    if report["code_changed_since_freeze"]:
        print("WARNING: changed since the freeze, disclose the difference:", report["code_changed_since_freeze"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
