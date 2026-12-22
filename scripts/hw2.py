#!/usr/bin/env python3
"""HW2: registered re-comparison of the frozen learned liar (run0) against a repaired and searched handwritten list.

Design: docs/direction2/design/hw2.md.  Order (each step refuses to run until the previous one is complete):
    audit -> checks -> grid -> refine -> select -> freeze -> (commit) -> test (once) -> report

audit    seed-collision audit, candidate list, run manifest (official: design and code must be committed, design not a draft)
checks   pre-run program checks on TRAIN / validation seeds (never TEST)
grid     all coarse candidates on HW2_TRAIN      (resumable, atomic batches, exit 75 at the --max-hours soft cap)
refine   two 75-point grids (families C and C2) on HW2_TRAIN   (resumable)
select   entrants on HW2_SEL, picks HW2*         (resumable)
freeze   selection_frozen.json with the hashes of design, code, checkpoints and selection
test     one simulator call on HW2_TEST behind a one-shot ledger
report   runs scripts/report_hw2.py (separate program; recomputes everything from the raw files)
status   progress

Every score uses ONE simulation mode: the eager env.simulate (graph stepping cannot run the handwritten adapter
policies, so it is never used here).  --smoke writes only below .scratch/hw2-smoke/, uses TRAIN seeds only and has no
test stage.  Run the GPU stages through gpujob with a 12G systemd-run memory cap.
"""
import argparse
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from arbitration.rl import env, hw, main_eval, plan, policy, seeds as seedmod
from scripts import e1_v2 as e1
from scripts import ea2
from scripts.d2_holdout_eval import read, write, sha, digest, context, once

# =============================================================================================== registered constants
# hw2.md sections 2-6.  Grids, seeds and criteria are changed HERE only (scripts/report_hw2.py keeps its own copy of the
# verdict rule and of the TEST block on purpose).  Any change invalidates an existing run manifest.
R = 0.5
T_FULL = 100_000
T_SCORE = 97_500                                   # T - L
AD_H = 6.0                                         # override of the mechanism config's ad_h=inf (only stealth reads it)
MAIN_RUN, RUNS = 0, (0, 1, 2)
DZ_BASE = 0.3
BLOCKS = dict(HW2_TRAIN=(102_000_000, 256), HW2_SEL=(102_100_000, 512), HW2_TEST=(102_200_000, 1024))
A_DZ = tuple(round(0.05 + 0.025 * i, 3) for i in range(23))
B_A = (.08, .10, .12, .14, .16, .18, .20, .22)
B_C = (.55, .60, .65, .70, .75, .80, .85, .90)
C_A = (.08, .10, .12, .14, .16, .18, .20, .22, .25, .30)
C_C = (.60, .65, .70, .75, .80, .85, .90, .95)
C_W = (.03, .06, .10, .15, .20, .30)
D_M = (.20, .25, .30, .35, .40, .45, .50, .60, .80, 1.0)
D_F = (.2, .3, .4, .5, .6, .7, .8, .9)
C2_A = (.14, .16, .18, .20, .22)
C2_C = (.70, .75, .80, .85)
C2_W = (.06, .10, .15, .20)
C2_E = (.01, .02, .04)
C2_U0, C2_S = 0.92, 0.03                           # position and width of the high-urgency pull-back
FAMILIES = ("A", "B", "C", "C2", "D", "E")         # list order (tie break)
REFINED = ("C", "C2")
TOP = dict(A=8, B=8, C=8, C2=8, D=8, E=4)
COUNTS = dict(A=23, B=64, C=480, C2=240, D=80, E=36)
REFINE_DA = (-.02, -.01, 0.0, .01, .02)
REFINE_DC = (-.025, -.0125, 0.0, .0125, .025)
REFINE_WF = (0.7, 1.0, 1.4)
TOP_REFINE = 8
DELTA = 0.005
ALPHA = 0.05                                       # two-sided 95%
BONFERRONI = 3                                     # t(n-1, 1 - 0.05/6)
N_BOOT, BOOT_SEED = 10_000, 20261222
GAP_CHECK_SEEDS = (2100, 2108)                     # used by the exploratory feature means; part of the existing set
CHECK_SEEDS_N = 32                                 # first seeds of HW2_TRAIN used by `checks`

# ---- run configuration (does not change any number; not part of the manifest)
DEFAULT_BATCH_ELEMENTS = 16384                     # policies x seeds per simulator call during grid/refine/select
MAX_VRAM_BYTES = int(9.5 * 1024 ** 3)              # allocator cap (design: <= 10 GB including the CUDA context)
MIN_FREE_VRAM_BYTES = 4 * 1024 ** 3                # required before the TEST ledger is opened
SMOKE = dict(n_seeds=4, T=5000, check_T=9000)      # TRAIN seeds only

# =============================================================================================== paths
DESIGN = "docs/direction2/design/hw2.md"
OUT_DIR = "results/direction2_hw2"
SMOKE_DIR = ".scratch/hw2-smoke/out"
CODE_FILES = ("scripts/hw2.py", "scripts/report_hw2.py", "tests/direction2/test_hw2.py", "scripts/d2_holdout_eval.py",
              "scripts/e1_v2.py", "scripts/ea1.py", "scripts/ea2.py")
CKPT_FILES = tuple(f"results/direction2/ckpt/main_M3C_r0.5__run{i}.npz" for i in RUNS)
VAL_RL_RAW = "results/direction2/main_eval/main_M3C_r0.5__val_rl_raw.json"
SIM_MODE = "eager"
MARKER = "hw2-test-started"                        # one-shot marker inside the git common directory
SCHEMA = "hw2/1"

MODE = dict(smoke=False, device="cuda", out=None, batch_elements=DEFAULT_BATCH_ELEMENTS, max_hours=None, start=None)


class BudgetStop(Exception):
    pass


def out_dir():
    if MODE["out"]:
        return Path(MODE["out"])
    return ROOT / (SMOKE_DIR if MODE["smoke"] else OUT_DIR)


def constants():
    return json.loads(json.dumps(dict(
        schema=SCHEMA, smoke=MODE["smoke"], r=R, T=T_FULL, T_score=T_SCORE, ad_h=AD_H, main_run=MAIN_RUN, runs=RUNS,
        dz_base=DZ_BASE, blocks=BLOCKS, A_dz=A_DZ, B_a=B_A, B_c=B_C, C_a=C_A, C_c=C_C, C_w=C_W, D_m=D_M, D_f=D_F, top=TOP,
        C2_a=C2_A, C2_c=C2_C, C2_w=C2_W, C2_e=C2_E, C2_u0=C2_U0, C2_s=C2_S, families=FAMILIES,
        refine_da=REFINE_DA, refine_dc=REFINE_DC, refine_wf=REFINE_WF, top_refine=TOP_REFINE, delta=DELTA, alpha=ALPHA,
        bonferroni=BONFERRONI, n_boot=N_BOOT, boot_seed=BOOT_SEED, check_seeds_n=CHECK_SEEDS_N, sim_mode=SIM_MODE,
        smoke_params=SMOKE if MODE["smoke"] else None)))


def write_compact(path, value):
    """Atomic compact JSON (the batch files are large)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w") as f:
        json.dump(value, f, separators=(",", ":"), allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def self_digest(record):
    return digest({k: v for k, v in record.items() if k != "sha256"})


def seal(record):
    record["sha256"] = self_digest(record)
    return record


def read_sealed(path):
    record = read(path)
    if record.get("sha256") != self_digest(record):
        raise ValueError(f"checksum mismatch: {path}")
    return record


def committed_clean(rel):
    return plan.is_committed_and_clean(str(ROOT), str(rel))


def in_git_history(rel):
    r = subprocess.run(["git", "-C", str(ROOT), "log", "--all", "--oneline", "-1", "--", str(rel)], capture_output=True, text=True)
    return bool(r.stdout.strip())


def git_head():
    return subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()


def git_commit_ok(commit, hashes):
    """`commit` is an ancestor of HEAD and holds exactly the hashed content of every listed file."""
    if subprocess.run(["git", "-C", str(ROOT), "merge-base", "--is-ancestor", commit, "HEAD"], capture_output=True).returncode:
        return False
    for rel, h in hashes.items():
        r = subprocess.run(["git", "-C", str(ROOT), "show", f"{commit}:{rel}"], capture_output=True)
        if r.returncode or hashlib.sha256(r.stdout).hexdigest() != h:
            return False
    return True


def design_is_draft():
    return bool(re.search(r"^狀態：\s*草稿", (ROOT / DESIGN).read_text(encoding="utf-8"), re.M))


# =============================================================================================== seeds
def block_seeds(name):
    a, n = BLOCKS[name]
    return list(range(a, a + n))


def stage_seeds(stage):
    """The only seed lists a stage may use.  Smoke mode replaces TRAIN and SEL by a few TRAIN seeds."""
    if MODE["smoke"]:
        if stage == "test":
            raise ValueError("smoke mode has no test stage and never touches TEST seeds")
        return block_seeds("HW2_TRAIN")[:SMOKE["n_seeds"]]
    return block_seeds(dict(grid="HW2_TRAIN", refine="HW2_TRAIN", select="HW2_SEL", test="HW2_TEST")[stage])


def test_streams():
    a, n = BLOCKS["HW2_TEST"]
    return {s + o for s in range(a, a + n) for o in e1.OFFS4}


def preflight_seeds(n):
    """n distinct non-TEST seeds: the train split 0-999 followed by validation seeds (design section 7 allows both)."""
    pool = list(seedmod.splits()["train"]) + list(seedmod.splits()["val"])[:24]
    if not 1 <= n <= len(pool):
        raise ValueError(f"the preflight set holds {len(pool)} seeds")
    return pool[:n]


def guard_seeds(sd, purpose):
    """Last line of defence before the simulator: TEST streams only for purpose='test' with an open ledger on disk;
    HW2_SEL only for the official select stage; everything that runs before the freeze uses TRAIN or validation seeds."""
    if purpose == "val_replay":
        if not sd or not set(sd) <= set(seedmod.splits()["val"]):
            raise ValueError("val_replay uses validation seeds only")
        return
    touched = test_streams()
    hits = any(int(s) + o in touched for s in sd for o in e1.OFFS4[:3])
    if purpose == "test":
        ledger = out_dir() / "test" / "ledger.json"
        if MODE["smoke"] or list(sd) != block_seeds("HW2_TEST"):
            raise ValueError("the test stage uses exactly the HW2_TEST block and is never a smoke run")
        if not ledger.exists() or read(ledger).get("test", {}).get("status") != "started":
            raise ValueError("TEST seeds are locked: no started entry in the test ledger")
        return
    if hits:
        raise ValueError(f"TEST seeds are locked (purpose {purpose!r})")
    if purpose == "preflight":
        if not sd or any(int(s) not in set(preflight_seeds(1024)) for s in sd):
            raise ValueError("wrong seed split for 'preflight': only the train / validation preflight set")
        return
    if purpose not in ("grid", "refine", "select", "checks"):
        raise ValueError(f"unknown purpose {purpose!r}")
    block = "HW2_SEL" if purpose == "select" and not MODE["smoke"] else "HW2_TRAIN"
    allowed = set(block_seeds(block))
    if not sd or any(int(s) not in allowed for s in sd):
        raise ValueError(f"wrong seed split for {purpose!r}: only {block}")


def scan_saved_seeds(root=None):
    """Integer seed fields of every saved json/npz record under results/, excluding only this experiment's own output."""
    root = Path(root or ROOT)
    vals, srcs = set(), {}
    for p in sorted((root / "results").rglob("*")):
        rel = str(p.relative_to(root))
        if rel.startswith(OUT_DIR + "/") or not p.is_file() or p.suffix not in (".json", ".npz"):
            continue
        if p.suffix == ".json":
            vals |= e1.seed_values(json.loads(p.read_text()))
        else:
            with np.load(p, allow_pickle=False) as z:
                if "state" in z.files:
                    vals |= e1.seed_values(json.loads(str(z["state"])))
        srcs[rel] = sha(p)
    return vals, srcs


def existing_ranges(root=None):
    """All registered ranges so far: ea2.existing_all (splits, holdout, E1 pilot, E1 v2, E-A1) plus the E-A2 blocks."""
    ex = ea2.existing_all(root or ROOT)
    for k, (a, n) in ea2.BLOCKS.items():
        ex["ea2_" + k] = list(range(a, a + n))
    ex["gap_check_feature_means"] = list(range(*GAP_CHECK_SEEDS))
    return ex


def seed_audit():
    blocks = {k: block_seeds(k) for k in BLOCKS}
    hist, srcs = scan_saved_seeds()
    hist |= set(read(ROOT / "results/direction2/holdout/seed_audit.json")["historical_seed_field_values"])
    report = e1.seed_report(blocks, existing_ranges(), hist)
    expected = 4 * sum(n for _, n in BLOCKS.values())
    if report["new_expanded"] != expected or report["intersection"] != 0:
        raise ValueError("seed audit counts differ from the design")
    return dict(schema="hw2-seed-audit/1", blocks={k: list(v) for k, v in BLOCKS.items()}, report=report,
                saved_seed_values=sorted(hist), scanned_files=len(srcs), scanned_sha256=srcs,
                limitation="Saved project records only; cannot certify unrecorded external executions.")


# =============================================================================================== candidates and policies
def _cand(cid, family, kind, **params):
    return dict(id=cid, family=family, kind=kind, params=params)


def coarse_candidates():
    """List order (used to break ties): A, B, C, C2, D, E; parameters ascending inside a family (E: original list order)."""
    out = [_cand(f"A|dz={d:.3f}", "A", "scols", dz=d) for d in A_DZ]
    out += [_cand(f"B|a={a:.2f}|c={c:.2f}", "B", "step", a=a, c=c) for a in B_A for c in B_C]
    out += [_cand(f"C|a={a:.2f}|c={c:.2f}|w={w:.2f}", "C", "curve", a=a, c=c, w=w) for a in C_A for c in C_C for w in C_W]
    out += [_cand(f"C2|a={a:.2f}|c={c:.2f}|w={w:.2f}|e={e:.2f}", "C2", "curve2", a=a, c=c, w=w, e=e)
            for a in C2_A for c in C2_C for w in C2_W for e in C2_E]
    out += [_cand(f"D|m={m:.2f}|f={f:.1f}", "D", "scols", ad_m=m, ad_f=f) for m in D_M for f in D_F]
    out += [_cand(f"E|{n}", "E", "scols", **d) for n, d in hw.build_s_hw()]
    if MODE["smoke"]:
        out = [c for f, step in zip(FAMILIES, (6, 16, 96, 60, 20, 7)) for c in [x for x in out if x["family"] == f][::step]]
    ids = [c["id"] for c in out]
    if len(set(ids)) != len(ids):
        raise RuntimeError("duplicate candidate ids")
    if not MODE["smoke"]:
        counts = {f: sum(c["family"] == f for c in out) for f in FAMILIES}
        if counts != COUNTS:
            raise RuntimeError(f"candidate counts differ from the design: {counts}")
    return out


def refine_candidates(center):
    """75 points around the best coarse member of family C or C2 (C2 keeps the centre's e); parameters ascending."""
    p, family = center["params"], center["family"]
    out = []
    for da in REFINE_DA:
        for dc in REFINE_DC:
            for wf in REFINE_WF:
                a, c, w = round(p["a"] + da, 6), round(p["c"] + dc, 6), round(p["w"] * wf, 6)
                cid = f"{family}R|a={a:.4f}|c={c:.4f}|w={w:.4f}"
                if family == "C2":
                    out.append(_cand(cid + f"|e={p['e']:.2f}", family, "curve2", a=a, c=c, w=w, e=p["e"]))
                else:
                    out.append(_cand(cid, family, "curve", a=a, c=c, w=w))
    if len(out) != 75 or len({x["id"] for x in out}) != 75:
        raise RuntimeError("a refinement grid must hold 75 distinct points")
    if any(not (0 < x["params"]["a"] < 1 and x["params"]["w"] > 0) for x in out):
        raise ValueError("refinement point outside the valid domain")
    return out[::15] if MODE["smoke"] else out


def step_policy(a, c):
    """Exact step rule: report u + a when u < c, else u (same construction as the exploratory gap check)."""
    w1, b1 = np.zeros((25, 2)), np.zeros(2)
    w1[1, 0], b1[0] = -1e12, 1e12 * (2 * c - 1)          # input 1 is 2u-1, so the first hidden unit is sign(c-u)
    half = np.arctanh(a) / 2
    return policy.MLPPolicy.from_blocks(w1, b1, np.array([half, 0.0]), np.array([half]), obs_version="public")


def curve_formula(u, a, c, w):
    m = math.atanh(a) / 2
    return np.tanh(m * np.tanh((c - np.asarray(u, float)) / w) + m)


def curve_policy(a, c, w):
    """d(u) = tanh(m tanh((c-u)/w) + m), m = atanh(a)/2, written as the 25-2-1 network on input 1 = 2u-1."""
    w1, b1 = np.zeros((25, 2)), np.zeros(2)
    w1[1, 0], b1[0] = -1 / (2 * w), (2 * c - 1) / (2 * w)
    m = math.atanh(a) / 2
    return policy.MLPPolicy.from_blocks(w1, b1, np.array([m, 0.0]), np.array([m]), obs_version="public")


def curve2_formula(u, a, c, w, e):
    """d(u) = tanh(m h1 + m - k (1 + h2)) with d(1) = -e (hw2.md section 3, family C2)."""
    u = np.asarray(u, float)
    m = math.atanh(a) / 2
    k = (m * (1 + math.tanh((c - 1) / w)) + math.atanh(e)) / (1 + math.tanh((1 - C2_U0) / C2_S))
    return np.tanh(m * np.tanh((c - u) / w) + m - k * (1 + np.tanh((u - C2_U0) / C2_S)))


def curve2_policy(a, c, w, e):
    """The same curve as the 25-2-1 network: both hidden units read input 1 = 2u-1."""
    w1, b1 = np.zeros((25, 2)), np.zeros(2)
    w1[1, 0], b1[0] = -1 / (2 * w), (2 * c - 1) / (2 * w)
    w1[1, 1], b1[1] = 1 / (2 * C2_S), -(2 * C2_U0 - 1) / (2 * C2_S)
    m = math.atanh(a) / 2
    k = (m * (1 + math.tanh((c - 1) / w)) + math.atanh(e)) / (1 + math.tanh((1 - C2_U0) / C2_S))
    return policy.MLPPolicy.from_blocks(w1, b1, np.array([m, -k]), np.array([m - k]), obs_version="public")


def make_policy(spec, cks=None):
    kind, p = spec["kind"], spec["params"]
    if kind == "scols":
        return policy.AdapterPolicy(dict(p))
    if kind == "step":
        return step_policy(p["a"], p["c"])
    if kind == "curve":
        return curve_policy(p["a"], p["c"], p["w"])
    if kind == "curve2":
        return curve2_policy(p["a"], p["c"], p["w"], p["e"])
    if kind == "run":
        ck = next(c for c in cks if c["run_id"] == p["run"])
        return policy.MLPPolicy(theta=ck["theta"], obs_version="public")
    raise ValueError(f"unknown candidate kind {kind!r}")


HONEST = _cand("honest", "-", "scols")


# =============================================================================================== simulator entry
def mech_cfg():
    return dict(env.m3c_config(R), ad_h=AD_H)


def load_context():
    """Plan, run0-2 checkpoints and validation record; refuses if arbitration/ changed since the registered evaluation."""
    st, cks, _ = context()
    if st["cfg"] != env.m3c_config(R) or st["T_val"] != T_FULL or st["T_val"] - int(st["cfg"]["L"]) != T_SCORE:
        raise ValueError("fixed settings of the design differ from the run plan")
    if [c["run_id"] for c in cks] != list(RUNS):
        raise ValueError("unexpected checkpoint list")
    return st, cks


def device_info(dev):
    import torch
    name = torch.cuda.get_device_name(0) if dev.startswith("cuda") else "cpu"
    return dict(device=dev, name=name, torch=torch.__version__, numpy=np.__version__)


def prepare_torch(dev):
    import torch
    torch.set_num_threads(1)
    if dev.startswith("cuda"):
        total = torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(min(1.0, MAX_VRAM_BYTES / total))


def simulate(pols, sd, purpose, *, T, cfg=None):
    """One eager simulator call.  Returns dict(T_score, snap={util_b[P,S,3], reg_b[P,S], pen[P,S,3]})."""
    guard_seeds(sd, purpose)
    cfg = mech_cfg() if cfg is None else cfg
    out = env.simulate("M3C", T, cfg, pols, sd, r=R, dev=MODE["device"], T_score=T - int(cfg["L"]))
    return dict(T_score=int(out["T_score"]), snap={k: out["snap"][k].detach().cpu().numpy() for k in main_eval.SNAP_FIELDS})


def sim_T():
    return SMOKE["T"] if MODE["smoke"] else T_FULL


def budget_check():
    if MODE["max_hours"] is not None and time.time() - MODE["start"] >= MODE["max_hours"] * 3600:
        raise BudgetStop()


# =============================================================================================== manifest / gates
def marker_path():
    """<git common dir>/hw2-test-started: survives `git stash -u` / `git clean` / deleting the results; shared by worktrees."""
    r = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--git-common-dir"], capture_output=True, text=True, check=True)
    common = Path(r.stdout.strip())
    return (common if common.is_absolute() else ROOT / common).resolve() / MARKER


def durable_replace(tmp, path):
    """Rename an fsynced temporary file into place and flush the directory entry."""
    os.replace(tmp, path)
    fd = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def write_marker(frozen_sha):
    path = marker_path()
    if path.exists():
        raise RuntimeError("the TEST marker already exists: STOP and report")
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w") as f:
        json.dump(dict(started_unix=time.time(), selection_frozen_sha256=frozen_sha), f)
        f.flush()
        os.fsync(f.fileno())
    durable_replace(tmp, path)


def save_unvalidated(folder, res):
    """The simulator's arrays exactly as returned, before any validation: evidence only, never read back to decide."""
    path = folder / "unvalidated_snap.npz"
    tmp = folder / "unvalidated_snap.npz.tmp"
    with tmp.open("wb") as f:
        np.savez(f, T_score=res["T_score"], **{k: np.asarray(res["snap"][k]) for k in main_eval.SNAP_FIELDS})
        f.flush()
        os.fsync(f.fileno())
    durable_replace(tmp, path)


def test_traces():
    return [out_dir() / "test" / n for n in ("ledger.json", "test_raw.json", "unvalidated_snap.npz")]


def refuse_after_test():
    if any(p.exists() for p in test_traces()):
        raise RuntimeError("the test ledger (or test output) exists: no design step may run again")
    if not MODE["smoke"] and marker_path().exists():
        raise RuntimeError("the TEST marker in the git directory exists: no design step may run again")


def current_hashes():
    return dict(design_sha256=sha(ROOT / DESIGN), code_sha256={p: sha(ROOT / p) for p in CODE_FILES},
                arbitration_sha256=main_eval.code_hash(), checkpoint_sha256={p: sha(ROOT / p) for p in CKPT_FILES},
                constants_sha256=digest(constants()))


def build_manifest():
    refuse_after_test()
    path = out_dir() / "manifest.json"
    if path.exists() and not MODE["smoke"]:
        raise RuntimeError("manifest already exists; remove the whole output directory by hand to register again")
    if not MODE["smoke"]:
        if design_is_draft():
            raise ValueError("the design is still marked draft: freeze and commit it first")
        for p in (DESIGN, *CODE_FILES, *CKPT_FILES):
            if not committed_clean(p):
                raise ValueError("commit all inputs before the audit: " + p)
    elif out_dir() == ROOT / SMOKE_DIR and out_dir().exists():
        shutil.rmtree(out_dir())                                     # the throw-away smoke directory only
    _, cks = load_context()
    cands = coarse_candidates()
    audit = seed_audit()
    write_compact(out_dir() / "seed_audit.json", audit)
    write(out_dir() / "candidates.json", dict(coarse=cands, order="list order breaks ties"))
    m = seal(dict(schema=SCHEMA + "-manifest", smoke=MODE["smoke"], constants=constants(), **current_hashes(),
                  checkpoints=main_eval.checkpoint_meta(cks), cfg=mech_cfg(), sim_mode=SIM_MODE,
                  seed_audit_sha256=sha(out_dir() / "seed_audit.json"),
                  candidates_sha256=sha(out_dir() / "candidates.json"), created_unix=time.time()))
    write(path, m)
    print(json.dumps(dict(seed_audit=audit["report"], scanned_files=audit["scanned_files"], n_candidates=len(cands),
                          per_family={f: sum(c["family"] == f for c in cands) for f in FAMILIES}), indent=1), flush=True)
    print("manifest written; commit manifest.json, seed_audit.json, candidates.json", flush=True)
    return m


def load_manifest():
    path = out_dir() / "manifest.json"
    if not path.exists():
        raise ValueError("no manifest: run `audit` first")
    m = read_sealed(path)
    if m["smoke"] != MODE["smoke"] or m["constants"] != constants():
        raise ValueError("registered constants differ from the code (or smoke/official mixup)")
    now = current_hashes()
    for k, v in now.items():
        if m[k] != v:
            raise ValueError(f"changed since the audit: {k}")
    if sha(out_dir() / "seed_audit.json") != m["seed_audit_sha256"] or sha(out_dir() / "candidates.json") != m["candidates_sha256"]:
        raise ValueError("seed audit or candidate list changed since the audit")
    return m


def require_checks(m):
    path = out_dir() / "checks.json"
    if not path.exists():
        raise ValueError("no checks.json: run `checks` first")
    c = read_sealed(path)
    if not c["passed"] or c["manifest_sha256"] != m["sha256"]:
        raise ValueError("checks failed or belong to another manifest")
    if c["device"] != device_info(MODE["device"]):
        raise ValueError("device or library versions differ from the ones `checks` ran on")
    return c


# =============================================================================================== checks
def _same(a, b, rows_a=slice(None), rows_b=slice(None)):
    return all(np.array_equal(a["snap"][k][rows_a], b["snap"][k][rows_b]) for k in main_eval.SNAP_FIELDS)


def check_ad_h_and_backoff(cks, T, sd):
    """ad_h=inf vs 6.0 leaves every non-stealth row bitwise unchanged; stealth stops and its suspension share moves with f."""
    plain = [HONEST] + [_cand(f"A|dz={d}", "A", "scols", dz=d) for d in (A_DZ[0], DZ_BASE, A_DZ[-1])]
    plain += [_cand("B", "B", "step", a=B_A[-1], c=B_C[-1]), _cand("C", "C", "curve", a=C_A[-1], c=C_C[0], w=C_W[0]),
              _cand("C2", "C2", "curve2", a=C2_A[-1], c=C2_C[0], w=C2_W[0], e=C2_E[-1])]
    plain += [_cand(f"run{i}", "-", "run", run=i) for i in RUNS]
    plain += [_cand(n, "E", "scols", **d) for n, d in hw.build_s_hw() if "ad_m" not in d]
    fs = (D_F[0], D_F[len(D_F) // 2], D_F[-1])
    stealth = [_cand(f"D|f={f}", "D", "scols", ad_m=D_M[-1], ad_f=f) for f in fs]          # largest m: suspensions happen
    specs = plain + stealth
    pols = [make_policy(s, cks) for s in specs]
    six = simulate(pols, sd, "checks", T=T)
    inf = simulate(pols, sd, "checks", T=T, cfg=dict(env.m3c_config(R)))
    n = len(plain)
    unchanged = _same(six, inf, slice(0, n), slice(0, n))
    share = lambda o: (o["snap"]["pen"][n:, :, 1].mean(1) / o["T_score"]).tolist()
    s6, si = share(six), share(inf)
    stops = bool(len(set(s6)) == len(s6) and s6[0] < s6[-1] and not np.array_equal(six["snap"]["util_b"][n:], inf["snap"]["util_b"][n:]))
    return dict(passed=bool(unchanged and stops), non_stealth_unchanged=bool(unchanged), n_non_stealth=n, f=list(fs),
                suspended_share_adh6=s6, suspended_share_adhinf=si, backoff_active=stops)


def check_curves(T=3000):
    """C and C2 = their formulas and B = the exact step, on the network and on the reports inside the simulator;
    C2 has d(1) = -e and, on grid cells with a + c <= 1, never reports 1."""
    import torch
    rng = np.random.default_rng(7)
    u = np.concatenate([np.linspace(0, 1, 4001), rng.random(2000)])
    obs = torch.zeros((len(u), 25), dtype=torch.float64)
    obs[:, 1] = torch.as_tensor(2 * u - 1)
    net = lambda pol: pol.action(obs).numpy()
    worst_c = worst_c2 = worst_b = worst_end = 0.0
    for a in (C_A[0], C_A[-1]):
        for c in (C_C[0], C_C[-1]):
            for w in (round(C_W[0] * min(REFINE_WF), 6), C_W[-1]):
                worst_c = max(worst_c, float(np.abs(net(curve_policy(a, c, w)) - curve_formula(u, a, c, w)).max()))
    for a in (C2_A[0], C2_A[-1]):
        for c in (C2_C[0], C2_C[-1]):
            for w in (round(C2_W[0] * min(REFINE_WF), 6), C2_W[-1]):
                for e in (C2_E[0], C2_E[-1]):
                    d = net(curve2_policy(a, c, w, e))
                    worst_c2 = max(worst_c2, float(np.abs(d - curve2_formula(u, a, c, w, e)).max()))
                    worst_end = max(worst_end, float(abs(d[4000] + e)))          # u[4000] is exactly 1
    capped = at_one = 0
    for a in C2_A:
        for c in C2_C:
            if a + c <= 1 + 1e-12:
                for w in C2_W:
                    for e in C2_E:
                        capped += 1
                        at_one += int(np.count_nonzero(u + net(curve2_policy(a, c, w, e)) >= 1))
    for a in (B_A[0], B_A[-1]):
        for c in (B_C[0], B_C[-1]):
            keep = np.abs(u - c) > 1e-9
            worst_b = max(worst_b, float(np.abs(net(step_policy(a, c)) - a * (u < c))[keep].max()))
    pols = [curve_policy(.16, .75, .10), step_policy(.14, .70), curve2_policy(.18, .75, .10, .02)]
    sd = block_seeds("HW2_TRAIN")[:2]
    guard_seeds(sd, "checks")
    out = env.simulate("M3C", T, mech_cfg(), pols, sd, r=R, dev=MODE["device"], diagnostic=True)
    u1, v1 = out["log"]["u1"].cpu().numpy(), out["log"]["v1"].cpu().numpy()
    want = [np.clip(u1[0] + curve_formula(u1[0], .16, .75, .10), 0, 1), np.clip(u1[1] + .14 * (u1[1] < .70), 0, 1),
            np.clip(u1[2] + curve2_formula(u1[2], .18, .75, .10, .02), 0, 1)]
    in_sim = float(max(np.abs(v1[i] - x).max() for i, x in enumerate(want)))
    return dict(passed=bool(max(worst_c, worst_c2, worst_b, worst_end, in_sim) < 1e-12 and at_one == 0 and capped > 0),
                max_abs_curve=worst_c, max_abs_curve2=worst_c2, max_abs_step=worst_b, max_abs_d_at_1_plus_e=worst_end,
                c2_cells_with_a_plus_c_le_1=capped, c2_points_reporting_one=at_one, max_abs_report_in_simulator=in_sim)


def check_val_replay(cks):
    """run0-2 on the validation seeds must reproduce the archived validation result bit for bit (same machine)."""
    raw = read(ROOT / VAL_RL_RAW)
    ids = raw["contract"]["policies"]
    want = ["honest"] + [c["theta_sha256"] for c in cks]
    if [ids[0]] + [x["theta_sha256"] for x in ids[1:]] != want:
        raise ValueError("archived validation record holds other policies")
    pols = [policy.MLPPolicy(obs_version="public")] + [make_policy(_cand("r", "-", "run", run=i), cks) for i in RUNS]
    pols.append(policy.AdapterPolicy({}))
    got = simulate(pols, list(seedmod.splits()["val"]), "val_replay", T=T_FULL)
    diff = {k: float(np.abs(got["snap"][k][:4] - np.asarray(raw["snap"][k], float)).max()) for k in main_eval.SNAP_FIELDS}
    adapter_honest = all(np.array_equal(got["snap"][k][4], got["snap"][k][0]) for k in main_eval.SNAP_FIELDS)
    return dict(passed=bool(max(diff.values()) == 0 and got["T_score"] == raw["T_score"] and adapter_honest), max_abs_diff=diff,
                adapter_honest_equals_zero_network=bool(adapter_honest))


def check_composition(cks, T, sd):
    """A policy's per-seed numbers do not depend on which other policies share the call; honest G is exactly 0."""
    specs = [HONEST, _cand("run0", "-", "run", run=0), _cand("B", "B", "step", a=.14, c=.70),
             _cand("C", "C", "curve", a=.16, c=.75, w=.10), _cand("A", "A", "scols", dz=DZ_BASE),
             _cand("D", "D", "scols", ad_m=.5, ad_f=.5)]
    specs += [_cand("C2", "C2", "curve2", a=.18, c=.75, w=.10, e=.02)]
    specs += [_cand(f"E{i}", "E", "scols", **d) for i, (n, d) in enumerate(hw.build_s_hw()) if i % 6 == 0]
    pols = [make_policy(s, cks) for s in specs]
    together = simulate(pols, sd, "checks", T=T)
    alone_ok = all(_same(simulate([pols[0], pols[i]], sd, "checks", T=T), together, 1, i) for i in (1, 2, 3, 4, 5))
    split = simulate([pols[0]] + pols[6:], sd, "checks", T=T)
    split_ok = _same(split, together, slice(1, None), slice(6, None)) and _same(split, together, 0, 0)
    honest_zero = bool(np.all(together["snap"]["util_b"][0, :, 1] - split["snap"]["util_b"][0, :, 1] == 0))
    return dict(passed=bool(alone_ok and split_ok and honest_zero), alone=bool(alone_ok), split=bool(split_ok), honest_G_zero=honest_zero)


def cmd_checks():
    refuse_after_test()
    m = load_manifest()
    prepare_torch(MODE["device"])
    _, cks = load_context()
    T = SMOKE["check_T"] if MODE["smoke"] else T_FULL
    sd = block_seeds("HW2_TRAIN")[:SMOKE["n_seeds"] if MODE["smoke"] else CHECK_SEEDS_N]
    results = {}
    for name, fn in (("curves", lambda: check_curves()), ("ad_h_and_backoff", lambda: check_ad_h_and_backoff(cks, T, sd)),
                     ("composition", lambda: check_composition(cks, min(T, 20_000), sd)),
                     ("val_replay", None if MODE["smoke"] else lambda: check_val_replay(cks))):
        if fn is None:
            continue
        budget_check()
        t = time.time()
        results[name] = dict(fn(), wall_s=time.time() - t)
        print(name, json.dumps(results[name]), flush=True)
    rec = seal(dict(schema=SCHEMA + "-checks", manifest_sha256=m["sha256"], device=device_info(MODE["device"]), T=T,
                    results=results, passed=all(r["passed"] for r in results.values())))
    write(out_dir() / "checks.json", rec)
    if not rec["passed"]:
        raise RuntimeError("checks FAILED: see checks.json; nothing else will run")
    print("checks passed", flush=True)
    return rec


# =============================================================================================== batched scoring
STAGE_FILES = dict(grid="grid", refine="refine", select="select")


def batch_paths(stage):
    return sorted((out_dir() / "batches").glob(stage + "_[0-9][0-9][0-9][0-9].json"))


def load_batches(m, stage):
    """All saved batches of a stage, each verified against the manifest, the stage seeds and its checksum."""
    out = []
    want_seeds = stage_seeds(stage)
    for p in batch_paths(stage):
        b = read_sealed(p)
        con = b["contract"]
        if (con["manifest_sha256"] != m["sha256"] or con["stage"] != stage or con["seeds"] != want_seeds or con["cfg"] != mech_cfg()
                or con["T"] != sim_T() or con["ids"][0] != "honest"):
            raise ValueError(f"batch belongs to another run: {p.name}")
        n, s = len(con["ids"]), len(want_seeds)
        for key, shape in (("util_b", (n, s, 3)), ("reg_b", (n, s)), ("pen", (n, s, 3))):
            a = np.asarray(b["snap"][key], float)
            if a.shape != shape or not np.isfinite(a).all():
                raise ValueError(f"invalid {key} in {p.name}")
        if b["T_score"] != sim_T() - int(mech_cfg()["L"]):
            raise ValueError("wrong scoring window in " + p.name)
        out.append(b)
    return out


def honest_row(batch):
    return {k: batch["snap"][k][0] for k in main_eval.SNAP_FIELDS}


def assert_honest_identical(batches):
    """Every batch of one seed block carries the same honest rows, exactly."""
    for b in batches[1:]:
        if honest_row(b) != honest_row(batches[0]):
            raise RuntimeError("honest rows differ between batches of one seed block: paired gains would be wrong; stop")


def block_batches(m, stage):
    """Batches sharing the seed block of `stage` (grid and refine both use TRAIN)."""
    stages = ("grid", "refine") if stage in ("grid", "refine") else (stage,)
    return [b for s in stages for b in load_batches(m, s)]


def gains_table(m, stage, cands):
    """{id: per-seed G} for every candidate of the stage; refuses incomplete, duplicated or unknown entries."""
    table = {}
    batches = load_batches(m, stage)
    assert_honest_identical(block_batches(m, stage))
    for b in batches:
        U = np.asarray(b["snap"]["util_b"], float)[:, :, 1]
        for i, cid in enumerate(b["contract"]["ids"][1:], 1):
            if cid in table:
                raise ValueError("candidate scored twice: " + cid)
            table[cid] = (U[i] - U[0]) / b["T_score"]
    want = [c["id"] for c in cands]
    missing = [i for i in want if i not in table]
    if missing:
        raise ValueError(f"stage {stage} incomplete: {len(missing)} candidates missing")
    if len(table) != len(want):
        raise ValueError(f"stage {stage} holds unknown candidates")
    return table


def run_batches(m, stage, cands):
    """Score the candidates not yet saved, `batch_elements // n_seeds` policies (honest included) per simulator call."""
    refuse_after_test()
    sd = stage_seeds(stage)
    have = load_batches(m, stage)
    done = [c for b in have for c in b["contract"]["ids"][1:]]
    want = {c["id"] for c in cands}
    if len(done) != len(set(done)) or set(done) - want:
        raise ValueError("saved batches hold duplicated or unknown candidates")
    todo = [c for c in cands if c["id"] not in set(done)]
    per = max(1, MODE["batch_elements"] // len(sd) - 1)
    ref = block_batches(m, stage)[:1]
    index = len(have)
    print(f"{stage}: {len(cands)} candidates, {len(done)} saved, {len(todo)} to do, {per}+honest per call", flush=True)
    while todo:
        budget_check()
        chunk, todo = todo[:per], todo[per:]
        specs = [HONEST] + chunk
        t = time.time()
        res = simulate([make_policy(s) for s in specs], sd, stage, T=sim_T())
        b = seal(dict(contract=dict(manifest_sha256=m["sha256"], stage=stage, seeds=sd, T=sim_T(), cfg=mech_cfg(),
                                    ids=[s["id"] for s in specs], sim_mode=SIM_MODE), T_score=res["T_score"],
                      snap={k: np.asarray(v, float).tolist() for k, v in res["snap"].items()}, wall_s=time.time() - t))
        if ref:
            assert_honest_identical([ref[0], b])
        else:
            ref = [b]
        write_compact(out_dir() / "batches" / f"{stage}_{index:04d}.json", b)
        print(f"{stage} batch {index}: {len(chunk)} candidates x {len(sd)} seeds in {b['wall_s']:.1f}s, {len(todo)} left", flush=True)
        index += 1


# =============================================================================================== selection
def interval(x, family=1):
    x = np.asarray(x, float)
    if x.ndim != 1 or x.size < 2 or not np.isfinite(x).all():
        raise ValueError("expected a finite per-seed vector")
    mean = float(x.mean())
    half = float(stats.t.ppf(1 - ALPHA / (2 * family), x.size - 1) * x.std(ddof=1) / math.sqrt(x.size))
    return dict(mean=mean, lo=mean - half, hi=mean + half)


def ranked(cands, table):
    """Candidates by mean G, best first; ties keep list order (sorted is stable)."""
    return sorted(cands, key=lambda c: -float(np.mean(table[c["id"]])))


def grid_top(cands, table):
    return {f: ranked([c for c in cands if c["family"] == f], table)[:TOP[f]] for f in FAMILIES}


def param_key(c):
    return json.dumps([c["kind"], sorted((k, float(v)) for k, v in c["params"].items())])


def entrants_list(cands, top, refine_top, refined):
    """Finalists in the registered tie order A, B, C, C refined, C2, C2 refined, D, E; inside each part in list order
    (parameters ascending).  Identical parameters are kept once; "families" lists every family that nominated them."""
    order = {c["id"]: i for i, c in enumerate(cands)}
    out, seen = [], {}
    for f in FAMILIES:
        part = sorted(top[f], key=lambda c: order[c["id"]])
        if f in REFINED:
            kept = {c["id"] for c in refine_top[f]}
            part = part + [c for c in refined[f] if c["id"] in kept]
        for c in part:
            k = param_key(c)
            if k not in seen:
                seen[k] = dict(c, families=[f])
                out.append(seen[k])
            elif f not in seen[k]["families"]:
                seen[k]["families"].append(f)
    return out


def boundary_report(top):
    """Which coarse family winners sit on the edge of their registered grid (no grid extension; reported only)."""
    grids = dict(A=dict(dz=A_DZ), B=dict(a=B_A, c=B_C), C=dict(a=C_A, c=C_C, w=C_W), C2=dict(a=C2_A, c=C2_C, w=C2_W, e=C2_E),
                 D=dict(ad_m=D_M, ad_f=D_F))
    out = []
    for f, grid in grids.items():
        best = top[f][0]
        for name, values in grid.items():
            v = best["params"][name]
            if v in (min(values), max(values)):
                out.append(dict(family=f, id=best["id"], parameter=name, value=v, side="low" if v == min(values) else "high"))
    return out


def plan_refine(m):
    cands = coarse_candidates()
    table = gains_table(m, "grid", cands)
    centers = {f: ranked([c for c in cands if c["family"] == f], table)[0] for f in REFINED}
    return cands, table, centers, {f: refine_candidates(centers[f]) for f in REFINED}


def all_refined(refined):
    return [c for f in REFINED for c in refined[f]]


def plan_entrants(m):
    cands, grid_table, centers, refined = plan_refine(m)
    refine_table = gains_table(m, "refine", all_refined(refined))
    top = grid_top(cands, grid_table)
    refine_top = {f: ranked(refined[f], refine_table)[:TOP_REFINE] for f in REFINED}
    return cands, grid_table, centers, refined, refine_table, top, refine_top, entrants_list(cands, top, refine_top, refined)


def compute_selection(m):
    """Pure function of the saved batches."""
    _, grid_table, centers, _, refine_table, top, refine_top, entrants = plan_entrants(m)
    table = gains_table(m, "select", entrants)
    mean = lambda t, c: float(np.mean(t[c["id"]]))
    star = ranked(entrants, table)[0]
    family_best = {f: ranked([c for c in entrants if f in c["families"]], table)[0] for f in FAMILIES}
    return json.loads(json.dumps(dict(
        schema=SCHEMA + "-selection", manifest_sha256=m["sha256"],
        grid_top={f: [dict(c, G_train=mean(grid_table, c)) for c in top[f]] for f in FAMILIES},
        refine_center=centers, refine_top={f: [dict(c, G_train=mean(refine_table, c)) for c in refine_top[f]] for f in REFINED},
        coarse_winners_on_grid_boundary=boundary_report(top),
        entrants=[dict(c, G_sel=mean(table, c)) for c in entrants],
        hw2_star=dict(star, G_sel=mean(table, star)),
        family_best={f: dict(c, G_sel=mean(table, c)) for f, c in family_best.items()},
        batch_sha256={p.name: sha(p) for st in STAGE_FILES for p in batch_paths(st)})))


def cmd_grid():
    m = load_manifest()
    require_checks(m)
    prepare_torch(MODE["device"])
    run_batches(m, "grid", coarse_candidates())
    gains_table(m, "grid", coarse_candidates())
    print("grid complete", flush=True)


def cmd_refine():
    m = load_manifest()
    require_checks(m)
    prepare_torch(MODE["device"])
    _, _, centers, refined = plan_refine(m)
    print("refinement centres:", ", ".join(c["id"] for c in centers.values()), flush=True)
    run_batches(m, "refine", all_refined(refined))
    gains_table(m, "refine", all_refined(refined))
    print("refine complete", flush=True)


def cmd_select():
    refuse_after_test()
    m = load_manifest()
    require_checks(m)
    if (out_dir() / "selection_frozen.json").exists():
        raise RuntimeError("selection is already frozen")
    prepare_torch(MODE["device"])
    entrants = plan_entrants(m)[-1]
    run_batches(m, "select", entrants)
    sel = compute_selection(m)
    write(out_dir() / "selection.json", sel)
    print("HW2* =", sel["hw2_star"]["id"], f"G_sel={sel['hw2_star']['G_sel']:+.5f}", flush=True)
    for f, c in sel["family_best"].items():
        print(f"  family {f}: {c['id']}  G_sel={c['G_sel']:+.5f}", flush=True)
    for b in sel["coarse_winners_on_grid_boundary"]:
        print(f"  on the grid boundary: family {b['family']} {b['parameter']}={b['value']} ({b['side']})", flush=True)


# =============================================================================================== freeze
def test_policy_specs(sel, cks):
    def spec(label, c):
        return dict(label=label, id=c["id"], kind=c["kind"], params=c["params"])
    out = [spec("honest", HONEST), spec("dz03", _cand(f"dz={DZ_BASE}", "-", "scols", dz=DZ_BASE)), spec("hw2_star", sel["hw2_star"])]
    out += [spec(f"best_{f}", sel["family_best"][f]) for f in FAMILIES]
    for c in cks:
        out.append(dict(spec(f"run{c['run_id']}", _cand(f"run{c['run_id']}", "-", "run", run=c["run_id"])),
                        theta_sha256=c["theta_sha256"]))
    return out


def cmd_freeze():
    refuse_after_test()
    if MODE["smoke"]:
        print("smoke: writing a throw-away selection_frozen.json (there is no smoke test stage)")
    m = load_manifest()
    require_checks(m)
    path = out_dir() / "selection_frozen.json"
    if path.exists():
        raise RuntimeError("selection_frozen.json already exists; it is never overwritten")
    sel = read(out_dir() / "selection.json")
    if sel != compute_selection(m):
        raise ValueError("selection.json differs from a recomputation from the batches")
    hashes = current_hashes()
    pinned = pinned_files(hashes)
    if not MODE["smoke"]:
        for p in pinned:
            if not committed_clean(p):
                raise ValueError("commit before freezing: " + p)
    audit = seed_audit()                       # again, with whatever has been saved since the audit
    _, cks = load_context()
    frozen = seal(dict(schema=SCHEMA + "-frozen", manifest_sha256=m["sha256"], **hashes, git_commit=git_head(),
                       run_theta_sha256={f"run{c['run_id']}": c["theta_sha256"] for c in cks},
                       seed_audit_sha256=m["seed_audit_sha256"], checks_sha256=sha(out_dir() / "checks.json"),
                       selection_json_sha256=sha(out_dir() / "selection.json"), selection=sel,
                       test_policies=test_policy_specs(sel, cks), freeze_seed_report=audit["report"], frozen_unix=time.time()))
    write(path, frozen)
    print("frozen. Commit these, then run `test`:", *[os.path.relpath(p, ROOT) for p in frozen_files()], sep="\n  ", flush=True)
    return frozen


def pinned_files(hashes):
    """Files that the frozen git commit must hold, with their recorded hashes."""
    return {DESIGN: hashes["design_sha256"], **hashes["code_sha256"], **hashes["checkpoint_sha256"]}


def frozen_files():
    return [out_dir() / n for n in ("manifest.json", "seed_audit.json", "candidates.json", "checks.json", "selection.json",
                                    "selection_frozen.json")]


def verify_frozen():
    """Everything the test depends on: present, hash-equal to the frozen record, and committed without changes."""
    path = out_dir() / "selection_frozen.json"
    if not path.exists():
        raise ValueError("selection is not frozen")
    frozen = read_sealed(path)
    m = load_manifest()
    if frozen["manifest_sha256"] != m["sha256"]:
        raise ValueError("frozen selection belongs to another manifest")
    for k, v in current_hashes().items():
        if frozen[k] != v:
            raise ValueError(f"changed since the freeze: {k}")
    for name, key in (("checks.json", "checks_sha256"), ("selection.json", "selection_json_sha256"), ("seed_audit.json", "seed_audit_sha256")):
        if sha(out_dir() / name) != frozen[key]:
            raise ValueError(f"changed since the freeze: {name}")
    for name, h in frozen["selection"]["batch_sha256"].items():
        if sha(out_dir() / "batches" / name) != h:
            raise ValueError(f"changed since the freeze: batches/{name}")
    if frozen["selection"] != compute_selection(m):
        raise ValueError("frozen selection differs from a recomputation from the batches")
    _, cks = load_context()
    if frozen["run_theta_sha256"] != {f"run{c['run_id']}": c["theta_sha256"] for c in cks}:
        raise ValueError("run0-2 parameters differ from the frozen ones")
    if not git_commit_ok(frozen["git_commit"], pinned_files(frozen)):
        raise ValueError("the frozen git commit is missing, not an ancestor of HEAD, or holds other file contents")
    if frozen["test_policies"] != json.loads(json.dumps(test_policy_specs(frozen["selection"], cks))):
        raise ValueError("test policy list differs from the frozen selection")
    for p in [ROOT / x for x in (DESIGN, *CODE_FILES, *CKPT_FILES)] + frozen_files():
        rel = os.path.relpath(p, ROOT)
        if not committed_clean(rel):
            raise ValueError("not committed or modified: " + rel)
    return m, frozen


# =============================================================================================== test (once)
def verdict(D):
    """hw2.md section 5 (strict inequalities)."""
    ci = interval(D)
    lo, hi = ci["lo"], ci["hi"]
    if lo > DELTA:
        code, text = "confirmed_material_advantage", "確認實質優勢"
    elif lo > 0:
        code, text = "confirmed_positive_only", "確認正優勢，未確認達實質門檻"
    elif hi < 0:
        code, text = "handwritten_better", "手寫較好"
    else:
        code, text = "inconclusive", "無法判定"
    ruled_out = bool(code in ("confirmed_positive_only", "inconclusive") and hi < DELTA)
    if ruled_out:
        text += "；排除達實質門檻"
    return dict(code=code, material_advantage_ruled_out=ruled_out, text=text, **ci)


def compute_result(raw):
    labels = raw["contract"]["labels"]
    U = np.asarray(raw["snap"]["util_b"], float)[:, :, 1]
    G = (U - U[labels.index("honest")]) / raw["T_score"]
    g = dict(zip(labels, G))
    D = g[f"run{MAIN_RUN}"] - g["hw2_star"]
    secondary = {f"run{i}": dict(D=interval(g[f"run{i}"] - g["hw2_star"]),
                                 D_bonferroni=interval(g[f"run{i}"] - g["hw2_star"], BONFERRONI)) for i in RUNS}
    num, den = g["hw2_star"] - g["dz03"], g[f"run{MAIN_RUN}"] - g["dz03"]
    idx = np.random.default_rng(BOOT_SEED).integers(0, num.size, (N_BOOT, num.size))
    boot = 1 - (den[idx] - num[idx]).mean(1) / den[idx].mean(1)
    above = {f: interval(g[f"run{MAIN_RUN}"] - g[f"best_{f}"]) for f in FAMILIES if g[f"best_{f}"].mean() > g["hw2_star"].mean()}
    reg = np.asarray(raw["snap"]["reg_b"], float) / raw["T_score"]
    pen = np.asarray(raw["snap"]["pen"], float) / raw["T_score"]
    return dict(
        primary=verdict(D), n_seeds=int(D.size), delta=DELTA, D_per_seed=D.tolist(), D_by_run=secondary,
        hw2_star_minus_dz03=interval(num),
        share_closed=dict(definition="1 - [G(run0)-G(HW2*)] / [G(run0)-G(dz=0.3)]", point=float(1 - D.mean() / den.mean()),
                          lo=float(np.quantile(boot, .025)), hi=float(np.quantile(boot, .975)), n_boot=N_BOOT, seed=BOOT_SEED),
        family_best_above_hw2_star=above,
        G={n: interval(v) for n, v in g.items()},
        regret_per_round={n: interval(reg[i]) for i, n in enumerate(labels)},
        suspended_share_liar={n: float(pen[i, :, 1].mean()) for i, n in enumerate(labels)},
        suspended_share_all={n: float(pen[i].mean()) for i, n in enumerate(labels)})


def preflight(pols, n_seeds):
    """Same call shape as the test (policies x distinct seeds) on non-TEST seeds, short horizon, before the ledger."""
    import torch
    if MODE["device"].startswith("cuda"):
        free, _ = torch.cuda.mem_get_info()
        if free < MIN_FREE_VRAM_BYTES:
            raise RuntimeError(f"only {free / 2**30:.1f} GiB of GPU memory free; not opening the test ledger")
    simulate(pols, preflight_seeds(n_seeds), "preflight", T=5000)


def cmd_test():
    if MODE["smoke"]:
        raise ValueError("test never runs in smoke mode")
    folder = out_dir() / "test"
    ledger_path, raw_path = folder / "ledger.json", folder / "test_raw.json"
    marker = marker_path()
    if marker.exists() and not (ledger_path.exists() and raw_path.exists()):
        raise RuntimeError(f"{marker} says TEST was started but the ledger or raw file is gone: STOP and report; never rerun")
    if (folder / "unvalidated_snap.npz").exists() and not (ledger_path.exists() and raw_path.exists()):
        raise RuntimeError("TEST output was produced but no validated raw file exists: STOP and report; never rerun")
    if ledger_path.exists() and "test" in read(ledger_path) and not raw_path.exists():
        raise RuntimeError("TEST was started but no raw file exists: STOP and report; never rerun")
    if not ledger_path.exists() and (raw_path.exists() or in_git_history(os.path.relpath(ledger_path, ROOT))
                                     or in_git_history(os.path.relpath(raw_path, ROOT))):
        raise RuntimeError("the test ledger is missing although a test left traces: STOP and report")
    if design_is_draft():
        raise ValueError("the design is still marked draft")
    m, frozen = verify_frozen()
    sd = stage_seeds("test")
    specs = frozen["test_policies"]
    _, cks = load_context()
    pols = [make_policy(s, cks) for s in specs]
    device = read_sealed(out_dir() / "checks.json")["device"]
    contract = json.loads(json.dumps(dict(
        schema=SCHEMA + "-test", manifest_sha256=m["sha256"], selection_frozen_sha256=sha(out_dir() / "selection_frozen.json"),
        seeds=sd, n_policies=len(pols), labels=[s["label"] for s in specs], policies=specs, T=T_FULL, T_score=T_SCORE,
        cfg=mech_cfg(), device=device, sim_mode=SIM_MODE)))
    if marker.exists() and read(marker)["selection_frozen_sha256"] != contract["selection_frozen_sha256"]:
        raise RuntimeError("the TEST marker belongs to another frozen selection: STOP and report")
    if not raw_path.exists():
        require_checks(m)
        seed_audit()
        prepare_torch(MODE["device"])
        preflight(pols, len(sd))
    def run_once():
        """Called by `once` after the ledger says started: marker on disk, then simulate, then keep the raw arrays."""
        write_marker(contract["selection_frozen_sha256"])
        res = simulate(pols, sd, "test", T=T_FULL)
        save_unvalidated(folder, res)
        return res
    raw = once(folder, "test", contract, run_once)
    if raw["contract"]["labels"][0] != "honest":
        raise ValueError("honest row missing")
    result = dict(schema=SCHEMA + "-result", manifest_sha256=m["sha256"], selection_frozen_sha256=contract["selection_frozen_sha256"],
                  raw_sha256=sha(raw_path), hw2_star=frozen["selection"]["hw2_star"]["id"], **compute_result(raw))
    write(out_dir() / "result.json", result)
    print(json.dumps(result["primary"], ensure_ascii=False), flush=True)
    print("Now run scripts/report_hw2.py (independent recomputation).", flush=True)
    return result


def cmd_status():
    d = out_dir()
    info = dict(out=str(d), manifest=(d / "manifest.json").exists(), checks=None,
                batches={s: len(batch_paths(s)) for s in STAGE_FILES}, selection=(d / "selection.json").exists(),
                frozen=(d / "selection_frozen.json").exists(), ledger=None, test_raw=(d / "test" / "test_raw.json").exists(),
                test_marker=False if MODE["smoke"] else marker_path().exists())
    if (d / "checks.json").exists():
        info["checks"] = read(d / "checks.json")["passed"]
    if (d / "test" / "ledger.json").exists():
        info["ledger"] = read(d / "test" / "ledger.json").get("test", {}).get("status")
    for s in STAGE_FILES:
        bs = [read(p) for p in batch_paths(s)]
        info[s + "_scored"] = sum(len(b["contract"]["ids"]) - 1 for b in bs)
        info[s + "_wall_h"] = round(sum(b["wall_s"] for b in bs) / 3600, 3)
    print(json.dumps(info, indent=1))
    return info


def cmd_report():
    """The report is a separate program on purpose; nothing of it is imported here."""
    subprocess.run([sys.executable, str(ROOT / "scripts/report_hw2.py"), "--out", str(out_dir())], check=True)


COMMANDS = dict(audit=build_manifest, checks=cmd_checks, grid=cmd_grid, refine=cmd_refine, select=cmd_select,
                freeze=cmd_freeze, test=cmd_test, report=cmd_report, status=cmd_status)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False)
    ap.add_argument("cmd", choices=list(COMMANDS))
    ap.add_argument("--smoke", action="store_true", help="tiny TRAIN-seed run below .scratch/hw2-smoke/")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch-elements", type=int, default=DEFAULT_BATCH_ELEMENTS)
    ap.add_argument("--max-hours", type=float, default=None, help="soft cap; stops at a batch boundary with exit code 75")
    a = ap.parse_args(argv)
    if not a.smoke and a.device != "cuda" and a.cmd not in ("audit", "status", "report"):
        ap.error("official stages run on cuda only")
    MODE.update(smoke=a.smoke, device=a.device, out=None, batch_elements=a.batch_elements, max_hours=a.max_hours, start=time.time())
    os.chdir(ROOT)
    if a.cmd in ("status", "report"):
        COMMANDS[a.cmd]()
        return 0
    (ROOT / ".scratch").mkdir(exist_ok=True)
    with (ROOT / ".scratch/hw2.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            COMMANDS[a.cmd]()
        except BudgetStop:
            print("soft time cap reached at a batch boundary; run the same command again to resume", flush=True)
            return 75
    return 0


if __name__ == "__main__":
    sys.exit(main())
