#!/usr/bin/env python3
"""RT2: widen the range and redo the audit retune (design: docs/direction2/design/rt2.md, version 3).

Stages, each resumable and each writing stages/<name>.json (selection and test have their own files):
  smoke -> freeze (commit) -> boundary -> score1 -> short -> rescore -> controls -> long -> full -> bcurve -> cdirect ->
  cstop -> cfeas -> final -> select_freeze (commit) -> test (each named item once) -> report
  all     run every unfinished stage in order and stop before select_freeze (official runs also stop after freeze for the commit)
  status  what is done
  ledger-reset  one authorised re-run of a TEST / CG item that is `started` and has no raw file (as E-A2)
A code fix after the freeze is registered in <output>/amendments.json (committed); load_manifest accepts only registered hashes.
--dry is a rehearsal with tiny budgets on seeds of the old TRAIN split, written below .scratch/rt2/; it is not a result and it
never touches an RT2 seed block.  Exit 75 = the 18 h soft cap or another account's GPU program (run the same command again).
"""
import argparse
import fcntl
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import threading
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from arbitration.rl import cmaes, main_eval, plan, seeds as seedmod
from scripts import e1_v2 as e1
from scripts import ea1
from scripts import ea2
from scripts import hw2
from scripts import rt2_lib as L
from scripts.d2_holdout_eval import read, sha, digest, context, once

DESIGN = "docs/direction2/design/rt2.md"
OUT_DIR = "results/direction2_rt2"
DRY_DIR = ".scratch/rt2/dry"
CODE_FILES = ("scripts/rt2.py", "scripts/rt2_lib.py", "scripts/report_rt2.py", "scripts/rt2_launch.sh",
              "tests/direction2/test_rt2.py", "scripts/e1_v2.py", "scripts/e1_pilot.py", "scripts/ea1.py", "scripts/ea2.py",
              "scripts/hw2.py", "scripts/d2_holdout_eval.py", "scripts/d2_main_eval.py")
MARKER = "rt2-test-started"

BLOCKS = dict(DS=(122_000_000, 1024), AT=(122_100_000, 1000), AS=(122_200_000, 256), CG=(122_300_000, 1024),
              TEST=(122_400_000, 1024))
EXPLORE_RANGE = (112_000_000, 300_256)                 # 112000000 - 112300255, used by the exploratory scan
DRY_BLOCKS = dict(DS=(0, 8), AT=(100, 64), AS=(200, 4), CG=(300, 4), TEST=(400, 4))      # inside the old TRAIN split
PURPOSE_BLOCK = dict(smoke="AT", train="AT", boundary="DS", val="AS", score="AS", cg="CG", test="TEST")

STARTS = dict(short=("run0", "curve", "honest"), long=("learned",), full=("r0", "r1", "r2"),
              bcurve=("hw2star", "run0curve", "zshift"), cdirect=("learned", "honest"), cfeas=("learned", "honest"))
KIND = dict(short="mlp", long="mlp", full="mlp", bcurve="mlp8", cdirect="direct", cfeas="feas")
# optimizer seed and training-block key of every chain slot; the same slot uses the same numbers under every setting
OPT_SEEDS = dict(short=(96000, 96001, 96002), long=(96010,), full=(96020, 96021, 96022), bcurve=(96030, 96031, 96032),
                 cdirect=(96040, 96041), cfeas=(96050, 96051))
ROT_KEYS = dict(short=(0, 1, 2), long=(3,), full=(0, 1, 2), bcurve=(4, 5, 6), cdirect=(7, 8), cfeas=(9, 10))
PERM_SEED_FULL = 96100                                  # ea1.train_block shuffles the pool with perm_seed + chain number

PARAMS = dict(
    schema="rt2/1", r=L.R, p=L.P_AUDIT, exclude=5000, T_val=100_000, T_long_test=200_000,
    orig=dict(kappa=.5, h=6.0, L=2500.0), e_setting=dict(kappa=.2, h=12.0, L=2500.0),
    e1v2=dict(kappa=0.4663589529547838, h=6.175461735115074, L=2412.0),
    boundary=dict(kappas=[.1, .15, .2, .25, .3, .4, .5], Ls=[1500.0, 2500.0, 5000.0], n_coarse=256,
                  lim_regret=.0017, lim_alpha=.0085),
    delta=.005, lim_regret_test=.002, lim_alpha_test=.01, cg_stop=.001, sat_threshold=.001,
    top_k=3, max_extra=2, top_report=5,
    short=dict(lam=64, n_S=32, T_train=20000, gens=240, val_every=20, sigma0=.15, sigma0_honest=.3),
    long=dict(lam=64, n_S=32, T_train=40000, gens=240, val_every=20, sigma0=.15, sigma0_honest=.3),
    full=dict(lam=256, n_S=256, T_train=20000, gens=416, val_every=20, sigma0=.3, sigma0_honest=.3),
    belief_grid=129, batch_elements=16384, kernel_K=32, perm_seed_full=PERM_SEED_FULL, pool_stride=None)
DRY_PARAMS = dict(
    PARAMS, schema="rt2-dry/1", exclude=200, T_val=600, T_long_test=800,
    boundary=dict(PARAMS["boundary"], kappas=[.2, .35, .5], Ls=[1500.0, 2500.0], n_coarse=4),
    short=dict(lam=4, n_S=4, T_train=400, gens=2, val_every=1, sigma0=.15, sigma0_honest=.3),
    long=dict(lam=4, n_S=4, T_train=600, gens=2, val_every=1, sigma0=.15, sigma0_honest=.3),
    full=dict(lam=4, n_S=4, T_train=400, gens=5, val_every=2, sigma0=.3, sigma0_honest=.3),
    belief_grid=33, pool_stride=dict(scan=40, hw36=6, zshift=4, ea1=6, ea2=8, e1v2=4, explore=3))

TRAIN_STAGES = ("short", "rescore", "controls", "long", "full", "bcurve", "cdirect", "cfeas")
STAGES = ("boundary", "score1", "short", "rescore", "controls", "long", "full", "bcurve", "cdirect", "cstop", "cfeas", "final")

MODE = dict(dry=False, device="cuda", out=None, start=None, max_hours=18.0, yield_check=False, unlocked=False)


class BudgetStop(Exception):
    pass


class YieldStop(Exception):
    pass


# =============================================================================================== files
def out_dir():
    if MODE["out"]:
        return Path(MODE["out"])
    return ROOT / (DRY_DIR if MODE["dry"] else OUT_DIR)


def write(path, value):
    """Atomic compact JSON; the temporary name is unique per thread (lanes share the output directory)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    with tmp.open("w") as f:
        json.dump(value, f, separators=(",", ":"), allow_nan=False)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def seal(record):
    record["sha256"] = digest({k: v for k, v in record.items() if k != "sha256"})
    return record


def read_sealed(path):
    record = read(path)
    if record.get("sha256") != digest({k: v for k, v in record.items() if k != "sha256"}):
        raise ValueError(f"checksum mismatch: {path}")
    return record


def committed_clean(path):
    rel = str(Path(path).resolve().relative_to(ROOT)) if Path(path).is_absolute() else str(path)
    return plan.is_committed_and_clean(str(ROOT), rel)


def params():
    return DRY_PARAMS if MODE["dry"] else PARAMS


def git(*a):
    return subprocess.check_output(["git", "-C", str(ROOT), *a], text=True).strip()


_STATUS_LOCK = threading.Lock()


def log(stage, **kw):
    with _STATUS_LOCK:
        line = json.dumps(dict(stage=stage, **kw))
        out_dir().mkdir(parents=True, exist_ok=True)
        with (out_dir() / "progress.log").open("a") as f:
            f.write(f"{time.strftime('%F %T')} {line}\n")
        print(("[DRY RUN] " if MODE["dry"] else "") + line, flush=True)


# =============================================================================================== seeds
def block_seeds(name, dry=None):
    a, n = (DRY_BLOCKS if (MODE["dry"] if dry is None else dry) else BLOCKS)[name]
    return list(range(a, a + n))


def guard(m, sd, purpose):
    """Every simulator call passes here: a stage may only use its own block, TEST only after the committed selection."""
    if purpose not in PURPOSE_BLOCK:
        raise ValueError(f"unknown purpose {purpose!r}")
    if purpose == "test" and not MODE["unlocked"]:
        raise ValueError("TEST seeds are locked until the committed selection_frozen.json has been verified")
    block = PURPOSE_BLOCK[purpose]
    pool = set(m["seeds"][block])
    sd = [int(s) for s in sd]
    if not sd or len(set(sd)) != len(sd) or not set(sd) <= pool:
        raise ValueError(f"wrong seed split for {purpose!r}: only distinct seeds of block {block}")
    return block


def existing_ranges():
    ex = hw2.existing_ranges()
    for name, (a, n) in hw2.BLOCKS.items():
        ex[name] = list(range(a, a + n))
    ex["rt2_exploration"] = list(range(EXPLORE_RANGE[0], EXPLORE_RANGE[0] + EXPLORE_RANGE[1]))
    return ex


def scan_saved_seeds():
    """Integer seed fields of every saved record under results/, without this experiment's own output (explore/ is scanned)."""
    vals, srcs = set(), {}
    for p in sorted((ROOT / "results").rglob("*")):
        rel = str(p.relative_to(ROOT))
        own = rel.startswith(OUT_DIR + "/") and not rel.startswith(OUT_DIR + "/explore/")
        if own or not p.is_file() or p.suffix not in (".json", ".npz"):
            continue
        if p.suffix == ".json":
            vals |= e1.seed_values(json.loads(p.read_text()))
        else:
            with np.load(p, allow_pickle=False) as z:
                if "state" in z.files:
                    vals |= e1.seed_values(json.loads(str(z["state"])))
        srcs[rel] = sha(p)
    return vals, srcs


def seed_audit(blocks):
    hist, srcs = scan_saved_seeds()
    hist |= set(read(ROOT / "results/direction2/holdout/seed_audit.json")["historical_seed_field_values"])
    report = e1.seed_report(blocks, existing_ranges(), hist)
    if report["new_expanded"] != 4 * sum(len(v) for v in blocks.values()) or report["intersection"] != 0:
        raise ValueError("seed audit counts differ from the design")
    return dict(schema="rt2-seed-audit/1", blocks={k: [v[0], len(v)] for k, v in blocks.items()}, report=report,
                saved_seed_values=sorted(hist),
                # content hashes only: some result files carry a machine name in their file name, and this record is committed
                scanned_files=len(srcs), scanned_sha256=sorted(srcs.values()), scanned_paths_sha256=digest(sorted(srcs)),
                limitation="Saved project records only; cannot certify unrecorded external executions.")


# =============================================================================================== environment / backends
def check_budget():
    if MODE["start"] is not None and time.time() - MODE["start"] > MODE["max_hours"] * 3600:
        raise BudgetStop()


_YIELD = dict(last=0.0, hit=False, lock=threading.Lock())


def check_yield(min_interval=10.0):
    """Shared machine: a GPU program of another account stops every lane at a generation / batch boundary."""
    if not MODE["yield_check"]:
        return
    with _YIELD["lock"]:
        if not _YIELD["hit"] and time.time() - _YIELD["last"] >= min_interval:
            _YIELD["last"] = time.time()
            _YIELD["hit"] = bool(ea1.foreign_gpu_pids())
        if _YIELD["hit"]:
            raise YieldStop()


def check_limits():
    check_budget()
    check_yield()


def make_backend():
    """A lane: own CUDA stream and GraphSim on cuda; plain eager on cpu."""
    if MODE["device"].startswith("cuda"):
        return ea1.make_backend(MODE["device"], True)
    return ea1.Backend(MODE["device"], None, None)


def prepare_torch():
    import torch
    torch.set_num_threads(1)
    if MODE["device"].startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("no CUDA device; official stages run on the GPU")


def simulate_one(m, cfg, entries, sd, T, purpose, be):
    """One guarded simulator call (one kind of policy)."""
    guard(m, sd, purpose)
    P = m["params"]
    with be:
        return L.run_batch(cfg, entries, sd, T, T - P["exclude"], MODE["device"], be.gs, P["belief_grid"])


def simulate_mixed(m, cfg, entries, sd, T, purpose, be):
    guard(m, sd, purpose)
    P = m["params"]
    with be:
        return L.run_mixed(cfg, entries, sd, T, T - P["exclude"], MODE["device"], be.gs, P["belief_grid"], P["batch_elements"])


# =============================================================================================== score store
class Store:
    """Cached evaluations.  One file per simulator call: evals/<setting-block-seeds key>/<contract digest>.json with the raw
    per-seed utility of the liar (u1 = util_b of agent 1 at the score snapshot) and, for the honest call, regret and suspension."""

    def __init__(self, m):
        self.m, self.index, self.lock = m, {}, threading.RLock()

    def key(self, cfg, block, T, sd):
        return digest(dict(cfg=cfg, block=block, T=T, exclude=self.m["params"]["exclude"], seeds=list(sd)))[:20]

    def _load(self, skey):
        with self.lock:
            if skey not in self.index:
                rows = {}
                for p in sorted((out_dir() / "evals" / skey).glob("*.json")):
                    rec = read_sealed(p)
                    if rec["contract"]["manifest_sha256"] != self.m["sha256"]:
                        raise ValueError(f"evaluation from another manifest: {p}")
                    self._add(rows, rec, str(p.relative_to(out_dir())))
                self.index[skey] = rows
            return self.index[skey]

    @staticmethod
    def _add(rows, rec, rel):
        for i, h in enumerate(rec["contract"]["policies"]):
            row = dict(u1=np.asarray(rec["u1"][i], float), file=rel)
            if "reg" in rec:
                row.update(reg=np.asarray(rec["reg"][i], float), alpha=np.asarray(rec["alpha"][i], float))
            rows[h] = row

    def rows(self, cfg, entries, sd, T, purpose, be):
        """-> [row] in the order of `entries`; only missing policies are simulated."""
        P = self.m["params"]
        block = guard(self.m, sd, purpose)
        skey = self.key(cfg, block, T, sd)
        have = self._load(skey)
        with self.lock:
            missing = list({e["hash"]: e for e in entries if e["hash"] not in have}.values())
        size = max(1, P["batch_elements"] // len(sd))
        for kind in dict.fromkeys(e["kind"] for e in missing):
            same = [e for e in missing if e["kind"] == kind]
            for a in range(0, len(same), size):
                check_limits()
                part = same[a:a + size]
                con = dict(manifest_sha256=self.m["sha256"], cfg=cfg, block=block, T=T, T_score=T - P["exclude"],
                           seeds=list(sd), kind=kind, policies=[e["hash"] for e in part], names=[e["name"] for e in part])
                t = time.time()
                res = simulate_one(self.m, cfg, part, sd, T, purpose, be)
                rec = dict(contract=con, u1=res["util_b"][:, :, 1].tolist(), wall_s=time.time() - t)
                if any(e["name"] == "honest" for e in part):
                    rec.update(reg=res["reg_b"].tolist(), alpha=res["pen"].mean(-1).tolist())
                seal(rec)
                path = out_dir() / "evals" / skey / (digest(con)[:32] + ".json")
                write(path, rec)
                with self.lock:
                    self._add(have, rec, str(path.relative_to(out_dir())))
        return [have[e["hash"]] for e in entries]

    def honest(self, cfg, sd, T, purpose, be):
        row = self.rows(cfg, [L.honest_entry()], sd, T, purpose, be)[0]
        if "reg" not in row:
            raise ValueError("the honest evaluation lacks the regret / suspension record")
        return row

    def gains(self, cfg, entries, sd, T, purpose, be):
        """Per-seed G = (U_liar - U_honest) / T_score, paired."""
        ts = T - self.m["params"]["exclude"]
        h = self.honest(cfg, sd, T, purpose, be)
        return [(row["u1"] - h["u1"]) / ts for row in self.rows(cfg, entries, sd, T, purpose, be)]

    def means(self, cfg, pool, be, purpose="score"):
        g = self.gains(cfg, pool, self.m["seeds"]["AS"], self.m["params"]["T_val"], purpose, be)
        return [(e["hash"], float(x.mean())) for e, x in zip(pool, g)]


def strongest(store, cfg, entries, be):
    """(entry, mean gain) of the strongest of `entries` on RT2_AS; ties keep the earlier one."""
    h, v = L.first_max(store.means(cfg, entries, be))
    return next(e for e in entries if e["hash"] == h), v


# =============================================================================================== manifest
def design_is_draft():
    return bool(re.search(r"^狀態：[\s*]*(草案|草稿)", (ROOT / DESIGN).read_text(encoding="utf-8"), re.M))


def subset_pool(pool, stride):
    """Rehearsal only: keep every stride-th entry of the big families."""
    if not stride:
        return pool
    count, out = {}, []
    for e in pool:
        fam = next((t for t in e["tags"] if t in stride), None)
        if fam is None:
            out.append(e)
            continue
        i = count.get(fam, 0)
        count[fam] = i + 1
        if i % stride[fam] == 0:
            out.append(e)
    return out


def slot_list():
    return [dict(role=role, start=s, opt_seed=OPT_SEEDS[role][j],
                 **(dict(perm_seed=PERM_SEED_FULL + j) if role == "full" else dict(rotating_key=ROT_KEYS[role][j])))
            for role, starts in STARTS.items() for j, s in enumerate(starts)]


def input_files():
    return list(L.POOL_INPUTS)


def code_shas():
    return {p: sha(ROOT / p) for p in CODE_FILES}


def build_manifest():
    P = json.loads(json.dumps(params()))
    for role in ("short", "long", "full"):              # the saturation rule needs a point before the last 2 validations
        if P[role]["gens"] < 2 * P[role]["val_every"]:
            raise ValueError(f"{role} budget too short for the saturation rule")
    d = out_dir()
    if not (d / "smoke.json").exists():
        raise ValueError("smoke.json is missing: run the smoke stage first")
    smoke = read_sealed(d / "smoke.json")
    if smoke["dry"] != MODE["dry"]:
        raise ValueError("smoke.json is from another mode")
    if not (smoke.get("passed") and smoke.get("graph_equals_eager") and smoke.get("zero_extension_bitwise")):
        raise ValueError("smoke.json records a failed bitwise check (graph == eager or zero-weight extension): do not freeze")
    if smoke.get("code_sha256") != code_shas():
        raise ValueError("smoke.json was measured with other code: run smoke again")
    if not MODE["dry"]:
        if smoke["device"] == "cpu":
            raise ValueError("the official smoke runs on the GPU")
        if design_is_draft():
            raise ValueError("the design still says 草案: freeze the design document first")
        for rel in [*CODE_FILES, DESIGN, *input_files()]:
            if not committed_clean(ROOT / rel):
                raise ValueError("commit all inputs before registering: " + rel)
    context()                                          # original policies, selection and numerical code unchanged
    blocks = {k: block_seeds(k) for k in BLOCKS}
    if MODE["dry"]:
        audit = dict(schema="rt2-seed-audit/1", dry=True, saved_seed_values=[],
                     note="rehearsal on seeds of the old TRAIN split; no RT2 block is used")
    else:
        audit = seed_audit(blocks)
    pool = subset_pool(L.starting_pool(), P["pool_stride"])
    m = dict(schema=P["schema"], dry=MODE["dry"], params=P, design=DESIGN, design_sha256=sha(ROOT / DESIGN),
             code_git_sha=git("rev-parse", "HEAD"), code_sha256=code_shas(),
             inputs_sha256={p: sha(ROOT / p) for p in input_files()}, source_sha256=main_eval.code_hash(), seeds=blocks,
             pool=pool, pool_hashes=[[e["name"], e["hash"], e["aliases"]] for e in pool], b_starts=L.b_start_thetas(),
             chain_slots=slot_list(), lanes=1, smoke_sha256=sha(d / "smoke.json"),   # 3 lanes fail on that machine (E-A1)
             environment=ea2.environment(),                                         # records no machine or account name
             test_unlock="selection_frozen.json sha256 recorded in freeze_record.json, both committed, before any TEST seed is read")
    m["seed_audit_sha256"] = None
    return m, audit


def freeze():
    d = out_dir()
    if (d / "manifest.json").exists():
        raise RuntimeError("manifest already exists; the registered design must not be replaced")
    m, audit = build_manifest()
    write(d / "seed_audit.json", audit)
    m["seed_audit_sha256"] = sha(d / "seed_audit.json")
    m["sha256"] = digest(m)
    write(d / "manifest.json", m)
    log("freeze", manifest=m["sha256"], pool=len(m["pool"]), lanes=m["lanes"],
        next="commit manifest.json and seed_audit.json" if not MODE["dry"] else "rehearsal")


AMENDMENT_KEYS = ("file", "old_sha256", "new_sha256", "reason", "date")


def read_amendments():
    p = out_dir() / "amendments.json"
    return read(p) if p.exists() else []


def amended_code(m):
    """{file: registered hash}: the manifest's code hashes, advanced along the committed amendments.json.  Every row must be
    complete, name a registered code file and continue that file's chain of hashes; the design, the inputs and the simulator
    cannot be amended.  An amendment does NOT discard outputs made by the older code (see the implementation notes)."""
    rows = read_amendments()
    if not isinstance(rows, list) or not all(isinstance(r, dict) and set(r) == set(AMENDMENT_KEYS)
                                            and all(isinstance(r[k], str) and r[k].strip() for k in AMENDMENT_KEYS) for r in rows):
        raise ValueError(f"amendments.json: every row needs exactly the non-empty fields {', '.join(AMENDMENT_KEYS)}")
    if rows and not m["dry"] and not committed_clean(out_dir() / "amendments.json"):
        raise ValueError("amendments.json is not committed and clean")
    current = dict(m["code_sha256"])
    for rel in {r["file"] for r in rows}:
        if rel not in current:
            raise ValueError("amendments.json: not a registered code file: " + rel)
        left = [r for r in rows if r["file"] == rel]
        while left:
            step = [r for r in left if r["old_sha256"] == current[rel]]
            if len(step) != 1:
                raise ValueError("amendments.json: the rows do not form one chain from the registered hash of " + rel)
            current[rel] = step[0]["new_sha256"]
            left.remove(step[0])
    return current


def load_manifest(clean=True):
    d = out_dir()
    if not (d / "manifest.json").exists():
        raise ValueError("manifest.json is missing: run smoke and freeze first")
    m = read(d / "manifest.json")
    if m["sha256"] != digest({k: v for k, v in m.items() if k != "sha256"}):
        raise ValueError("manifest checksum changed")
    if m["dry"] != MODE["dry"]:
        raise ValueError("rehearsal / official manifest mixup")
    if m["params"] != json.loads(json.dumps(params())):
        raise ValueError("registered parameters differ from the code")
    for rel, h in {**amended_code(m), **m["inputs_sha256"], DESIGN: m["design_sha256"]}.items():
        if not (ROOT / rel).exists() or sha(ROOT / rel) != h:
            raise ValueError("frozen input changed: " + rel)
    if sha(d / "seed_audit.json") != m["seed_audit_sha256"]:
        raise ValueError("seed audit changed")
    if main_eval.code_hash() != m["source_sha256"]:
        raise ValueError("simulator changed")
    if m["seeds"] != {k: block_seeds(k) for k in BLOCKS}:
        raise ValueError("seed blocks differ from the code")
    if any(L.entry_hash(e) != e["hash"] for e in m["pool"]):
        raise ValueError("a pool entry was altered")
    if not m["dry"]:
        ea2.check_environment(m)
        if clean:
            for p in (d / "manifest.json", d / "seed_audit.json"):
                if not committed_clean(p):
                    raise ValueError("uncommitted: " + str(p))
    return m


# =============================================================================================== stage records
def stage_path(name):
    return out_dir() / "stages" / f"{name}.json"


def read_stage(m, name):
    p = stage_path(name)
    if not p.exists():
        raise ValueError(f"stage {name!r} has not finished")
    rec = read_sealed(p)
    if rec["manifest_sha256"] != m["sha256"] or rec["stage"] != name:
        raise ValueError(f"stage record {name!r} belongs to another manifest or stage")
    return rec


def write_stage(m, name, **body):
    write(stage_path(name), seal(dict(manifest_sha256=m["sha256"], stage=name, **body)))
    log(name, done=True)


# =============================================================================================== settings and groups
def cfg_of(spec):
    return L.setting(spec["kappa"], spec["h"], spec["L"])


def orig_cfg(m):
    return cfg_of(m["params"]["orig"])


def grid_groups(m):
    b = m["params"]["boundary"]
    return [dict(id=f"k{k!r}_L{lv!r}", kappa=k, L=lv) for k in b["kappas"] for lv in b["Ls"]]


def included_groups(m):
    return {g["id"]: g for g in read_stage(m, "boundary")["groups"] if not g["excluded"]}


# =============================================================================================== boundary
H_SEMANTICS = ("h is a bisection boundary: feasible on all RT2_DS seeds while h-0.1 is not (or h = 4). If feasibility is not "
               "monotone in h, it need not be the lowest feasible h.")
DIRECT_OBS = ("announced observation: the 25 public features, S/h and audited_last (whether the previous win was audited); "
              "the direct-S version and therefore the CG stop rule see both")
def stage_boundary(m, store, be):
    P, b = m["params"], m["params"]["boundary"]
    ds, T = m["seeds"]["DS"], P["T_val"]
    ts = T - P["exclude"]
    base = store.honest(orig_cfg(m), ds, T, "boundary", be)
    groups = []
    for g in grid_groups(m):
        probes = {}

        def probe(i, n):
            cfg = L.setting(g["kappa"], i / 10, g["L"])
            row = store.honest(cfg, ds[:n], T, "boundary", be)
            be.release()                                    # every h is its own graph: do not keep hundreds of them
            ci = L.honest_feasible((row["reg"] - base["reg"][:n]) / ts, (row["alpha"] - base["alpha"][:n]) / ts,
                                   b["lim_regret"], b["lim_alpha"])
            probes[(i, n)] = dict(h_tenths=i, n=n, file=row["file"], **{k: ci[k] for k in
                                  ("mean_regret", "mean_alpha", "ub_regret", "ub_alpha", "feasible")})
            return ci["feasible"]

        i = L.lowest_feasible(lambda i: probe(i, b["n_coarse"]), lambda i: probe(i, len(ds)))
        h = None if i is None else i / 10
        rec = dict(g, h=h, excluded=i is None, cfg=None if i is None else L.setting(g["kappa"], h, g["L"]),
                   cost=None if i is None else probes[(i, len(ds))], probes=list(probes.values()))
        groups.append(rec)
        log("boundary", group=g["id"], h=h, probes=len(probes))
    write_stage(m, "boundary", groups=groups, h_semantics=H_SEMANTICS)


# =============================================================================================== chains
def chain_id(task):
    return f"{task['role']}/{L.label(task['cfg'])}/{task['start']}"


def chain_path(cid):
    return out_dir() / "chains" / (cid.replace("/", "__") + ".json")


def make_task(m, role, start, cfg, mean0, sigma0=None):
    P = m["params"]
    b = P[role] if role in ("short", "long", "full") else P["short"]        # B and C: the short chains' budget
    j = STARTS[role].index(start)
    if sigma0 is None:
        sigma0 = b["sigma0_honest"] if start == "honest" else b["sigma0"]
    return dict(role=role, start=start, slot=j, cfg=cfg, mean0=[float(x) for x in mean0], sigma0=sigma0, lam=b["lam"],
                n_S=b["n_S"], T_train=b["T_train"], gens=b["gens"], val_every=b["val_every"], opt_seed=OPT_SEEDS[role][j],
                key=ROT_KEYS[role][j], perm_seed=P["perm_seed_full"] if role == "full" else None)


def make_opt(task):
    n = len(task["mean0"])
    if task["role"] == "bcurve":                       # 25 free parameters; make_optimizer would pick the full-covariance CMA
        opt = cmaes.CMAES(n, task["lam"], task["sigma0"], task["opt_seed"], "sep")
    else:
        opt = cmaes.make_optimizer(n, lam=task["lam"], sigma0=task["sigma0"], seed=task["opt_seed"], diagnostic=n > 64)
    opt.mean = np.asarray(task["mean0"], float).copy()
    return opt


def theta_of(task, x):
    return L.b_full(x) if task["role"] == "bcurve" else np.asarray(x, float)


def training_seeds(m, task, g):
    pool = m["seeds"]["AT"]
    if task["role"] == "full":
        return ea1.train_block(pool, task["slot"], g, task["n_S"], task["perm_seed"])
    return e1.rotating(pool, task["key"], g, task["n_S"])


def chain_generation(m, task, opt, be):
    """ask, one simulator call over the lam candidates on this generation's training seeds, tell."""
    sd = training_seeds(m, task, opt.gen)
    X = opt.ask()
    cands = [L.entry(f"x{i}", KIND[task["role"]], theta=theta_of(task, x)) for i, x in enumerate(X)]
    res = simulate_one(m, task["cfg"], cands, sd, task["T_train"], "train", be)
    f = res["util_b"][:, :, 1].mean(1) / (task["T_train"] - m["params"]["exclude"])
    opt.tell(X, f)
    return X, f, sd


def run_chain(m, store, task, be, target):
    """Train (or resume) one chain to `target` generations; state saved after every generation."""
    cid = chain_id(task)
    path = chain_path(cid)
    opt = make_opt(task)
    if path.exists():
        state = read_sealed(path)
        if state["manifest_sha256"] != m["sha256"] or state["budget"] != task:
            raise ValueError(f"chain {cid} resumed under another manifest, setting or budget")
    else:
        state = dict(manifest_sha256=m["sha256"], id=cid, budget=task, opt=opt.state_dict(), curve=[], records=[])
    opt.load_state_dict(state["opt"])
    if len(state["curve"]) != opt.gen:
        raise ValueError(f"chain state {cid} is inconsistent")

    def validate():
        e = L.entry(cid, KIND[task["role"]], theta=theta_of(task, opt.mean))
        g = store.gains(task["cfg"], [e], m["seeds"]["AS"], m["params"]["T_val"], "val", be)[0]
        state["records"].append(dict(gen=opt.gen, G_AS=float(g.mean()), theta=e["theta"], hash=e["hash"]))

    def save():
        state["opt"] = opt.state_dict()
        write(path, seal(state))

    if not state["records"]:
        validate()
        save()
    while opt.gen < target:
        check_limits()
        t = time.time()
        _, f, _ = chain_generation(m, task, opt, be)
        state["curve"].append(dict(gen=opt.gen, f_mean=float(f.mean()), f_max=float(f.max()), wall_s=time.time() - t))
        if opt.gen % task["val_every"] == 0 or opt.gen == task["gens"]:
            validate()
        save()
        if opt.gen % task["val_every"] == 0 or opt.gen == target:
            log("chain", chain=cid, generation=opt.gen, seconds=round(time.time() - t, 2),
                best_G_AS=max(r["G_AS"] for r in state["records"]))
    return state


def run_lanes(m, store, jobs, lanes, factory=None):
    """jobs = [(task, target)].  `lanes` worker threads take jobs from one queue; a chain's result depends only on its own
    task, so any number of lanes gives the same bits as one.  A failing chain does not stop the other lanes."""
    factory = factory or make_backend
    queue, errors, lock = list(jobs), [], threading.Lock()

    def work():
        be = factory()
        while True:
            with lock:
                if not queue or any(isinstance(x, (BudgetStop, YieldStop)) for x in errors):
                    break
                task, target = queue.pop(0)
            try:
                run_chain(m, store, task, be, target)
            except BaseException as exc:                  # noqa: BLE001 - one lane must never take the others down
                errors.append(exc)
            be.release()

    n = max(1, min(lanes, len(jobs)))
    if n == 1:
        work()
    else:
        threads = [threading.Thread(target=work, name=f"lane-{i}") for i in range(n)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
    if errors:
        hard = [x for x in errors if not isinstance(x, (BudgetStop, YieldStop))]
        raise (hard or errors)[0]


def chain_state(cid):
    return read_sealed(chain_path(cid))


def chain_best(state):
    """The checkpoint of a chain: the first record with the largest validation gain."""
    i, _ = L.first_max([(i, r["G_AS"]) for i, r in enumerate(state["records"])])
    return state["records"][i]


def chain_saturation(m, cid, gmax, val_every):
    traj = [(r["gen"], r["G_AS"]) for r in chain_state(cid)["records"]]
    return L.saturation(traj, val_every, gmax, m["params"]["sat_threshold"])


def run_groups(m, store, groups, be):
    """groups = [(group name, [task], 'extend' | 'mark')].  Design section 3: if any chain of a group still gained >= .001 over
    its last 40 generations, all of them run once as long again; a group still gaining is marked possibly unsaturated."""
    AS, T = m["seeds"]["AS"], m["params"]["T_val"]
    for _, tasks, _ in groups:
        for t in tasks:
            store.honest(t["cfg"], AS, T, "val", be)        # shared by the lanes: computed once, before they start
    be.release()
    run_lanes(m, store, [(t, t["gens"]) for _, tasks, _ in groups for t in tasks], m["lanes"])
    first, extend = {}, []
    for name, tasks, rule in groups:
        first[name] = [chain_saturation(m, chain_id(t), t["gens"], t["val_every"]) for t in tasks]
        if rule == "extend" and not all(s["saturated"] for s in first[name]):
            extend.append(name)
    run_lanes(m, store, [(t, 2 * t["gens"]) for name, tasks, _ in groups if name in extend for t in tasks], m["lanes"])
    info, chains = {}, {}
    for name, tasks, rule in groups:
        ext = name in extend
        final = [chain_saturation(m, chain_id(t), t["gens"] * (2 if ext else 1), t["val_every"]) for t in tasks]
        info[name] = dict(rule=rule, extended=ext, first=first[name], final=final,
                          possibly_unsaturated=not all(s["saturated"] for s in final))
        for t in tasks:
            cid = chain_id(t)
            st = chain_state(cid)
            chains[cid] = dict(sha256=sha(chain_path(cid)), role=t["role"], cfg=t["cfg"], gens=st["opt"]["gen"],
                               best_hash=chain_best(st)["hash"], best_gen=chain_best(st)["gen"], best_G_AS=chain_best(st)["G_AS"])
    return info, chains


def chain_entry(cid, rec, role):
    """The pool entry of a finished chain (its best checkpoint)."""
    state = chain_state(cid)
    if sha(chain_path(cid)) != rec["sha256"]:
        raise ValueError("chain file changed after its stage finished: " + cid)
    best = chain_best(state)
    e = L.entry(cid, KIND[role], theta=best["theta"], tags=[role], learned=role != "bcurve", curve=role == "bcurve")
    if e["hash"] != rec["best_hash"]:
        raise ValueError("chain checkpoint differs from the stage record: " + cid)
    return e


def chain_entries(chains):
    return [chain_entry(cid, rec, rec["role"]) for cid, rec in chains.items() if rec["role"] != "cdirect"]


def pool_after(m, stages):
    """The starting pool plus the best checkpoint of every chain of the given stages (never the direct-S chains)."""
    entries = list(m["pool"])
    for s in TRAIN_STAGES:
        if s in stages:
            entries += chain_entries(read_stage(m, s)["chains"])
    return L.dedupe(entries)


def learned55(pool):
    return [e for e in pool if e["kind"] == "mlp" and e["learned"]]


def short_tasks(m, store, cfg, pool, be):
    """Three short chains: from run0, from the curve that gains most under this setting, and from honest."""
    run0 = next(e for e in pool if "run" in e["tags"] and (e["name"] == "run0" or "run0" in e["aliases"]))
    curve, _ = strongest(store, cfg, [e for e in pool if "curve55" in e["tags"]], be)
    return [make_task(m, "short", "run0", cfg, run0["theta"]), make_task(m, "short", "curve", cfg, curve["theta"]),
            make_task(m, "short", "honest", cfg, np.zeros(55))]


def adapted_labels(m, stages):
    out = set()
    for s in stages:
        out |= {L.label(r["cfg"]) for r in read_stage(m, s)["chains"].values() if r["role"] == "short"}
    return out


# =============================================================================================== selection stages
def stage_score1(m, store, be):
    groups = included_groups(m)
    if not groups:
        raise ValueError("no group has a feasible h: report to the user")
    pool = L.dedupe(m["pool"])
    scores = {}
    for gid, g in groups.items():
        means = store.means(g["cfg"], pool, be)
        best = L.first_max(means)
        hand = L.first_max([(h, v) for (h, v), e in zip(means, pool) if "hw36" in e["tags"]])
        scores[gid] = dict(max=best[1], argmax=best[0], hw_max=hand[1], hw_argmax=hand[0], means=means)
        be.release()
        log("score1", group=gid, max=best[1])
    write_stage(m, "score1", scores=scores,
                top=L.smallest_k({g: s["max"] for g, s in scores.items()}, m["params"]["top_k"]),
                h_group=L.smallest_k({g: s["hw_max"] for g, s in scores.items()}, 1)[0])


def stage_short(m, store, be):
    groups, s1 = included_groups(m), read_stage(m, "score1")
    pool = L.dedupe(m["pool"])
    # the original setting is adapted first, so that the liars trained against it are in the pool when C* is chosen
    settings = {L.label(c): c for c in [orig_cfg(m)] + [groups[g]["cfg"] for g in s1["top"]]}
    info, chains = run_groups(m, store, [(lab, short_tasks(m, store, c, pool, be), "extend") for lab, c in settings.items()], be)
    write_stage(m, "short", settings=settings, saturation=info, chains=chains)


def stage_rescore(m, store, be):
    groups = included_groups(m)
    base = pool_after(m, ["short"])
    done_labels = adapted_labels(m, ["short"])
    info, chains = {}, {}

    def current():
        return L.dedupe(base + chain_entries(chains))

    def score(extras):
        out = {}
        pool = current()
        for gid, g in groups.items():
            out[gid] = L.first_max(store.means(g["cfg"], pool, be))[1]
            be.release()
        log("rescore", extras=extras, lowest=L.smallest_k(out, 1)[0])
        return out

    def adapt(gid):
        cfg = groups[gid]["cfg"]
        i, c = run_groups(m, store, [(L.label(cfg), short_tasks(m, store, cfg, current(), be), "extend")], be)
        info.update(i)
        chains.update(c)

    res = L.rescore_loop(score, {g for g, v in groups.items() if L.label(v["cfg"]) in done_labels}, adapt, m["params"]["max_extra"])
    write_stage(m, "rescore", cstar=res["cstar"], cstar_cfg=groups[res["cstar"]]["cfg"], extras=res["extras"],
                iterations=res["iterations"], adapted=res["adapted"], saturation=info, chains=chains)


def key_cfgs(m):
    """orig and C* (the two settings that get long, B and C chains), by label."""
    return {L.label(c): c for c in (orig_cfg(m), read_stage(m, "rescore")["cstar_cfg"])}


def stage_controls(m, store, be):
    groups = included_groups(m)
    h_cfg = groups[read_stage(m, "score1")["h_group"]]["cfg"]
    e_cfg = cfg_of(m["params"]["e_setting"])
    pool = pool_after(m, ["short", "rescore"])
    done = adapted_labels(m, ["short", "rescore"])
    todo = {L.label(c): c for c in (e_cfg, h_cfg) if L.label(c) not in done}
    info, chains = run_groups(m, store, [(lab, short_tasks(m, store, c, pool, be), "extend") for lab, c in todo.items()], be)
    write_stage(m, "controls", E=e_cfg, H=h_cfg, trained=sorted(todo), saturation=info, chains=chains)


def stage_long(m, store, be):
    read_stage(m, "controls")
    pool = pool_after(m, ["short", "rescore", "controls"])
    groups, starts = [], {}
    for lab, cfg in key_cfgs(m).items():
        e, _ = strongest(store, cfg, learned55(pool), be)
        starts[lab] = dict(name=e["name"], hash=e["hash"])
        groups.append((lab, [make_task(m, "long", "learned", cfg, e["theta"])], "extend"))
    info, chains = run_groups(m, store, groups, be)
    write_stage(m, "long", starts=starts, saturation=info, chains=chains)


def stage_full(m, store, be):
    read_stage(m, "long")
    cfg = read_stage(m, "rescore")["cstar_cfg"]
    tasks = [make_task(m, "full", s, cfg, np.zeros(55), sigma0=m["params"]["full"]["sigma0"]) for s in STARTS["full"]]
    info, chains = run_groups(m, store, [(L.label(cfg), tasks, "mark")], be)
    write_stage(m, "full", saturation=info, chains=chains)


def best_chain_per_setting(chains):
    out = {}
    for cid, rec in chains.items():
        lab = L.label(rec["cfg"])
        if lab not in out or rec["best_G_AS"] > chains[out[lab]]["best_G_AS"]:
            out[lab] = cid
    return out


def stage_bcurve(m, store, be):
    read_stage(m, "full")
    groups = []
    for lab, cfg in key_cfgs(m).items():
        tasks = [make_task(m, "bcurve", s, cfg, np.asarray(m["b_starts"][s]["theta"])[L.B_FREE]) for s in STARTS["bcurve"]]
        groups.append((lab, tasks, "extend"))
    info, chains = run_groups(m, store, groups, be)
    write_stage(m, "bcurve", saturation=info, chains=chains, selected=best_chain_per_setting(chains))


def c_tasks(m, store, role, cfg, pool, be):
    e, _ = strongest(store, cfg, learned55(pool), be)
    return [make_task(m, role, "learned", cfg, L.embed_direct(e["theta"])),
            make_task(m, role, "honest", cfg, np.zeros(L.policy.n_params(L.C_F, L.C_HIDDEN)))]


def pre_c_pool(m):
    return pool_after(m, ["short", "rescore", "controls", "long", "full", "bcurve"])


def stage_cdirect(m, store, be):
    read_stage(m, "bcurve")
    pool = pre_c_pool(m)
    groups = [(lab, c_tasks(m, store, "cdirect", cfg, pool, be), "extend") for lab, cfg in key_cfgs(m).items()]
    info, chains = run_groups(m, store, groups, be)
    write_stage(m, "cdirect", saturation=info, chains=chains, selected=best_chain_per_setting(chains), observation=DIRECT_OBS)


def stage_cstop(m, store, be):
    """RT2_CG: read once per setting, only for the stopping rule of the belief liar."""
    P = m["params"]
    cd = read_stage(m, "cdirect")
    pool = pre_c_pool(m)
    cg, T = m["seeds"]["CG"], P["T_val"]
    out = {}
    for lab, cfg in key_cfgs(m).items():
        top, _ = strongest(store, cfg, pool, be)
        cid = cd["selected"][lab]
        direct = L.entry(cid, "direct", theta=chain_best(chain_state(cid))["theta"])
        if direct["hash"] != cd["chains"][cid]["best_hash"]:
            raise ValueError("direct-S checkpoint differs from the stage record")
        ents = [L.honest_entry(), direct, top]
        con = dict(manifest_sha256=m["sha256"], setting=lab, cfg=cfg, seeds=list(cg), T=T, T_score=T - P["exclude"],
                   n_policies=len(ents), policies=[e["hash"] for e in ents], names=[e["name"] for e in ents])

        def runner(cfg=cfg, ents=ents):
            return dict(T_score=T - P["exclude"], snap=simulate_mixed(m, cfg, ents, cg, T, "cg", be))

        check_limits()      # before the ledger entry: a yield / time stop inside an item would look like a lost attempt
        raw = ledger_once(out_dir() / "cg", lab, con, runner)
        u = np.asarray(raw["snap"]["util_b"], float)[:, :, 1]
        dec = L.cg_stops((u[1] - u[2]) / raw["T_score"], P["cg_stop"])
        out[lab] = dict(dec, direct=cid, strongest=dict(name=top["name"], hash=top["hash"]),
                        raw_sha256=sha(out_dir() / "cg" / f"{lab}_raw.json"))
        log("cstop", setting=lab, stop=dec["stop"], mean=dec["mean"], hi=dec["hi"])
    write_stage(m, "cstop", settings=out, observation=DIRECT_OBS)


def stage_cfeas(m, store, be):
    stop = read_stage(m, "cstop")["settings"]
    pool = pre_c_pool(m)
    groups = [(lab, c_tasks(m, store, "cfeas", cfg, pool, be), "extend") for lab, cfg in key_cfgs(m).items()
              if not stop[lab]["stop"]]
    info, chains = run_groups(m, store, groups, be)
    write_stage(m, "cfeas", saturation=info, chains=chains, stopped=[lab for lab in stop if stop[lab]["stop"]])


def tested_settings(m):
    """label -> dict(cfg, roles): the settings that are evaluated on TEST."""
    ctl, rs = read_stage(m, "controls"), read_stage(m, "rescore")
    out = {}
    for role, cfg in (("orig", orig_cfg(m)), ("cstar", rs["cstar_cfg"]), ("E", ctl["E"]), ("H", ctl["H"]),
                      ("e1v2", cfg_of(m["params"]["e1v2"]))):
        out.setdefault(L.label(cfg), dict(cfg=cfg, roles=[]))["roles"].append(role)
    return out


def role_label(settings, role):
    return next(lab for lab, s in settings.items() if role in s["roles"])


def stage_final(m, store, be):
    read_stage(m, "cfeas")
    P = m["params"]
    pool = pool_after(m, TRAIN_STAGES)
    by = {e["hash"]: e for e in pool}
    bsel = read_stage(m, "bcurve")
    settings = tested_settings(m)
    for lab, s in settings.items():
        means = store.means(s["cfg"], pool, be)
        s["a"] = L.first_max(means)[0]
        s["top"] = [[h, v] for h, v in L.top_n(means, P["top_report"])]
        s["G_AS"] = dict(means)[s["a"]]
        if set(s["roles"]) & {"orig", "cstar"}:
            s["noncurve"] = L.first_max([(h, v) for h, v in means if not by[h]["curve"]])[0]
            cid = bsel["selected"][lab]
            s["b"] = chain_entry(cid, bsel["chains"][cid], "bcurve")["hash"]
        be.release()
        log("final", setting=lab, roles=s["roles"], a=by[s["a"]]["name"], G_AS=s["G_AS"])
    adapted = adapted_labels(m, ["short", "rescore", "controls"])
    figure = []
    for gid, g in included_groups(m).items():
        means = store.means(g["cfg"], pool, be)
        h, v = L.first_max(means)
        be.release()
        figure.append(dict(group=gid, cfg=g["cfg"], max_G_AS=v, argmax=by[h]["name"], adapted=L.label(g["cfg"]) in adapted,
                           label_text="最強得利" if L.label(g["cfg"]) in adapted else "固定池下的得利", cost=g["cost"]))
    write_stage(m, "final", settings=settings, figure=figure, pool=[[e["name"], e["hash"]] for e in pool])


# =============================================================================================== selection freeze / test
def selection_body(m):
    fin = read_stage(m, "final")
    pool = pool_after(m, TRAIN_STAGES)
    by = {e["hash"]: e for e in pool}
    if [[e["name"], e["hash"]] for e in pool] != fin["pool"]:
        raise ValueError("the pool differs from the one scored in the final stage")
    settings = {}
    for lab, s in fin["settings"].items():
        out = dict(cfg=s["cfg"], roles=s["roles"], a=by[s["a"]], top=[by[h] for h, _ in s["top"]], G_AS=s["G_AS"])
        if "b" in s:
            out.update(b=by[s["b"]], noncurve=by[s["noncurve"]])
        settings[lab] = out
    return dict(schema="rt2-selection/1", manifest_sha256=m["sha256"], settings=settings,
                cg=read_stage(m, "cstop")["settings"], stage_sha256={s: sha(stage_path(s)) for s in STAGES},
                pool=fin["pool"])


def select_freeze(m):
    d = out_dir()
    if (d / "selection_frozen.json").exists():
        raise RuntimeError("selection_frozen.json already exists")
    if (d / "test" / "ledger.json").exists():
        raise RuntimeError("the test has already started")
    write(d / "selection_frozen.json", selection_body(m))
    write(d / "freeze_record.json", dict(selection_sha256=sha(d / "selection_frozen.json"), manifest_sha256=m["sha256"],
                                         unix=time.time()))
    log("select_freeze", next="commit selection_frozen.json and freeze_record.json, then run test")


def verify_selection(m):
    """Before any TEST seed: selection registered, (officially) committed, and every stage record unchanged."""
    d = out_dir()
    sel_p, rec_p = d / "selection_frozen.json", d / "freeze_record.json"
    if not sel_p.exists() or not rec_p.exists():
        raise ValueError("selection_frozen.json / freeze_record.json are missing")
    sel, rec = read(sel_p), read(rec_p)
    if rec["selection_sha256"] != sha(sel_p) or rec["manifest_sha256"] != m["sha256"] or sel["manifest_sha256"] != m["sha256"]:
        raise ValueError("selection_frozen.json differs from its freeze record")
    if not m["dry"]:
        for p in (sel_p, rec_p, d / "manifest.json"):
            if not committed_clean(p):
                raise ValueError("commit before the test: " + str(p))
    for s, h in sel["stage_sha256"].items():
        if sha(stage_path(s)) != h:
            raise ValueError("a stage record changed after the selection freeze: " + s)
    if json.loads(json.dumps(selection_body(m))) != sel:
        raise ValueError("selection_frozen.json does not follow from the stage records")
    return sel


def one_shot_marker(m, sel_sha):
    """A second lock outside the output directory: deleting the ledger does not allow a second TEST run."""
    if m["dry"]:
        return
    common = Path(git("rev-parse", "--git-common-dir"))
    path = (common if common.is_absolute() else ROOT / common) / MARKER
    ledger = out_dir() / "test" / "ledger.json"
    if path.exists():
        if path.read_text().strip() != sel_sha:
            raise ValueError("TEST was started before with another selection")
        if not ledger.exists():
            raise ValueError("the test ledger is gone although TEST was started: investigate, never silently repeat")
    else:
        if ledger.exists():
            raise ValueError("a test ledger exists without the one-shot marker")
        path.write_text(sel_sha + "\n")


def test_items(sel, P):
    """Named TEST items, each run once."""
    items = {}
    for lab, s in sel["settings"].items():
        ents = [L.honest_entry(), s["a"]] + [e for e in s["top"] if e["hash"] != s["a"]["hash"]]
        items[f"set__{lab}"] = dict(cfg=s["cfg"], T=P["T_val"], entries=ents)
        if "b" in s:
            abl = L.entry("ablated", "ablate", theta=s["b"]["theta"], curve=True)
            items[f"b__{lab}"] = dict(cfg=s["cfg"], T=P["T_val"], entries=[L.honest_entry(), s["b"], abl, s["noncurve"]])
        if "cstar" in s["roles"]:
            items["t200k__cstar"] = dict(cfg=s["cfg"], T=P["T_long_test"], entries=[L.honest_entry(), s["a"]])
    return items


# ---------------------------------------------------------------- one-time ledger
def ledger_once(folder, name, con, runner):
    """once(), plus E-A2's rule after an authorised reset: same contract only and (officially) a committed reset record."""
    if not MODE["dry"]:
        return ea2.ledger_once(Path(folder), name, con, runner)
    arc = ea2.aborted_path(folder)
    if any(x["name"] == name and x["contract_sha256"] != digest(con) for x in (read(arc) if arc.exists() else [])):
        raise ValueError("an evaluation re-run after a ledger reset must use the same contract")
    return once(folder, name, con, runner)


def ledger_reset(folder, item, reason, authorized=False, confirm_started_unix=None):
    """Only a `started` item without a raw file; needs the flag, the reason and the entry's started_unix; the old entry is
    archived in ledger_aborted.json; once per item (scripts/ea2.ledger_reset)."""
    if folder not in ("test", "cg"):
        raise ValueError("ledger-reset: --folder is test or cg")
    if not item or not reason:
        raise ValueError("ledger-reset needs --item and --reason")
    ea2.ledger_reset(out_dir() / folder, item, reason, authorized=authorized, confirm_started_unix=confirm_started_unix)
    log("ledger-reset", folder=folder, item=item,
        next="commit ledger_aborted.json and ledger.json, then run the same stage again" if not MODE["dry"] else "rehearsal")


def rehearse_test(m, items, sel_sha, be):
    """Before the one-shot marker and the ledger: every unfinished TEST item once, same policies, setting and T, on the 1024
    RT2_DS seeds (purpose `boundary`), so that an out-of-memory or CUDA error shows while nothing is at stake.  No per-seed
    number is kept and no gain is computed: only that it ran, and how long it took."""
    path = out_dir() / "test_rehearsal.json"
    rows = read(path) if path.exists() else {}
    for name, it in items.items():
        if (out_dir() / "test" / f"{name}_raw.json").exists():
            continue
        check_limits()
        t = time.time()
        simulate_mixed(m, it["cfg"], it["entries"], m["seeds"]["DS"], it["T"], "boundary", be)
        be.release()
        rows[name] = dict(ok=True, wall_s=time.time() - t, T=it["T"], n_policies=len(it["entries"]),
                          n_seeds=len(m["seeds"]["DS"]), selection_sha256=sel_sha)
        write(path, rows)
        log("rehearsal", item=name, wall_s=rows[name]["wall_s"])


def stage_test(m, be):
    d = out_dir()
    P = m["params"]
    sel = verify_selection(m)
    sel_sha = sha(d / "selection_frozen.json")
    items = test_items(sel, P)
    rehearse_test(m, items, sel_sha, be)
    one_shot_marker(m, sel_sha)
    sd = m["seeds"]["TEST"]
    raws = {}
    MODE["unlocked"] = True
    try:
        for name, it in items.items():
            ents, T = it["entries"], it["T"]
            con = dict(manifest_sha256=m["sha256"], selection_sha256=sel_sha, item=name, cfg=it["cfg"], seeds=list(sd), T=T,
                       T_score=T - P["exclude"], n_policies=len(ents), policies=[e["hash"] for e in ents],
                       names=[e["name"] for e in ents])

            def runner(it=it, ents=ents, T=T):
                return dict(T_score=T - P["exclude"], snap=simulate_mixed(m, it["cfg"], ents, sd, T, "test", be))

            check_limits()      # between items only: a stop inside one would leave it `started` without raw
            raws[name] = ledger_once(d / "test", name, con, runner)
            be.release()
            log("test", item=name, wall_s=raws[name]["wall_s"])
    finally:
        MODE["unlocked"] = False
    result = summarize(m, sel, raws)
    write(d / "result.json", result)
    log("test", primary=result["primary"]["text"], LB=result["primary"]["LB"], H=result["primary"]["H"])


def item_arrays(raw):
    ts = raw["T_score"]
    u = np.asarray(raw["snap"]["util_b"], float)[:, :, 1]
    index = {}
    for i, h in enumerate(raw["contract"]["policies"]):
        index.setdefault(h, i)
    return dict(G=(u - u[0]) / ts, index=index, regret=np.asarray(raw["snap"]["reg_b"], float)[0] / ts,
                alpha=np.asarray(raw["snap"]["pen"], float)[0].mean(-1) / ts,
                susp=np.asarray(raw["snap"]["pen"], float)[:, :, 1] / ts)


def summarize(m, sel, raws):
    P = m["params"]
    S = sel["settings"]
    A = {lab: item_arrays(raws[f"set__{lab}"]) for lab in S}
    lab_o, lab_c = role_label(S, "orig"), role_label(S, "cstar")
    g_of = lambda lab, e: A[lab]["G"][A[lab]["index"][e["hash"]]]
    a_o, a_c = g_of(lab_o, S[lab_o]["a"]), g_of(lab_c, S[lab_c]["a"])
    cost = lambda lab: (A[lab]["regret"] - A[lab_o]["regret"], A[lab]["alpha"] - A[lab_o]["alpha"])
    primary = L.decide_primary(a_o - a_c, *cost(lab_c), P["delta"], P["lim_regret_test"], P["lim_alpha_test"])
    settings = {}
    for lab, s in S.items():
        settings[lab] = dict(roles=s["roles"], a=s["a"]["name"], G=L.two_sided(g_of(lab, s["a"])),
                             top=[dict(name=e["name"], G=L.two_sided(g_of(lab, e))) for e in s["top"]],
                             cost=L.honest_feasible(*cost(lab), P["lim_regret_test"], P["lim_alpha_test"]))
    alternatives = []
    for side, lab in (("cstar", lab_c), ("orig", lab_o)):
        for e in S[lab]["top"]:
            if e["hash"] == S[lab]["a"]["hash"]:
                continue
            d = a_o - g_of(lab, e) if side == "cstar" else g_of(lab, e) - a_c
            mean, lb, _ = L.bounds(d)
            alternatives.append(dict(replaces=side, name=e["name"], mean_D=mean, LB=lb, at_or_below_delta=bool(lb <= P["delta"])))
    out = dict(schema="rt2-result/1", manifest_sha256=m["sha256"], rehearsal=m["dry"], orig=lab_o, cstar=lab_c,
               primary=primary, settings=settings, top_alternatives=alternatives)
    b = P["boundary"]                                   # design section 2: a winner on the grid edge is noted, not extended
    out["grid_edge"] = {role: dict(kappa=S[lab]["cfg"]["kref"] in (min(b["kappas"]), max(b["kappas"])),
                                   L=S[lab]["cfg"]["L"] in (min(b["Ls"]), max(b["Ls"])))
                        for role, lab in (("cstar", lab_c), ("H", role_label(S, "H")))}
    for role in ("H", "e1v2", "E"):
        lab = role_label(S, role)
        mean, lb, ub = L.bounds(g_of(lab, S[lab]["a"]) - a_c)
        out[f"{role}_minus_cstar"] = dict(setting=lab, mean=mean, LB=lb, UB=ub, LB_gt_0=bool(lb > 0))
    # H may be C* itself: the paired difference is then exactly 0 and "the missed liar helped the retune" cannot be written
    out["h_equals_cstar"] = role_label(S, "H") == lab_c
    out["missed_lie_statement_allowed"] = bool(not out["h_equals_cstar"] and out["H_minus_cstar"]["LB_gt_0"])
    out["amendments"] = read_amendments()
    curves = {}
    for lab, s in S.items():
        if "b" not in s:
            continue
        B = item_arrays(raws[f"b__{lab}"])
        gb, ga, gn = B["G"][1], B["G"][2], B["G"][3]
        dr = L.drift_by_urgency(lambda u: L.curve_d(s["b"]["theta"], u), s["cfg"]["kref"])

        def ablated(u, th=s["b"]["theta"]):
            d = L.curve_d(th, u)
            return np.where((u > L.ABLATE_U) & (d < 0), 0.0, d)

        curves[lab] = dict(curve=s["b"]["name"], noncurve=s["noncurve"]["name"], G_curve=L.two_sided(gb),
                           G_noncurve=L.two_sided(gn), share=float(gb.mean() / gn.mean()) if gn.mean() != 0 else None,
                           curve_minus_noncurve=L.two_sided(gb - gn), ablated_minus_curve=L.two_sided(ga - gb),
                           suspended_curve=L.two_sided(B["susp"][1]),
                           suspended_ablated_minus_curve=L.two_sided(B["susp"][2] - B["susp"][1]),
                           d_on_grid=[[float(u), float(d)] for u, d in zip(np.linspace(0, 1, 21), L.curve_d(s["b"]["theta"], np.linspace(0, 1, 21)))],
                           drift=dr, drift_ablated=L.drift_by_urgency(ablated, s["cfg"]["kref"]))
    out["curves"] = curves
    Tk = item_arrays(raws["t200k__cstar"])
    out["t200k_cstar"] = L.two_sided(Tk["G"][1])
    out["cg"] = sel["cg"]
    out["raw_sha256"] = {k: v["sha256"] for k, v in raws.items()}
    return out


def stage_report():
    cmd = [sys.executable, str(ROOT / "scripts/report_rt2.py"), "--out", str(out_dir())]
    if subprocess.run(cmd).returncode:
        raise SystemExit("the independent recomputation FAILED (see above)")


# =============================================================================================== smoke
def smoke_entries(kind, n, seed=5):
    """Arbitrary non-trivial parameters for timing and bitwise checks (never used for a result)."""
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        if kind == "mlp":
            th = L.hw2.curve2_policy(.16, .8, .105, .02).theta + 0.3 * rng.standard_normal(55)
        elif kind in ("mlp8", "ablate"):
            th = L.pad8(L.hw2.curve2_policy(.16, .8, .105, .02).theta)
            th[L.B_FREE] += 0.3 * rng.standard_normal(25)
        else:
            th = L.embed_direct(L.hw2.curve2_policy(.16, .8, .105, .02).theta) + 0.3 * rng.standard_normal(117)
        out.append(L.entry(f"smoke{i}", kind, theta=th))
    return out


def bitwise(a, b):
    return all(ea1.bitwise_equal(a[k], b[k]) for k in a)


def stage_smoke():
    """RT2_AT only: seconds of every kind of work on this machine, and the two bitwise checks the freeze requires."""
    import torch
    P = params()
    d = out_dir()
    if (d / "manifest.json").exists():
        raise RuntimeError("smoke runs before the freeze")
    (d / "smoke.json").unlink(missing_ok=True)          # a smoke that dies half-way must not leave an older pass behind
    code = code_shas()
    m = dict(seeds={k: block_seeds(k) for k in BLOCKS}, params=json.loads(json.dumps(P)))
    at = m["seeds"]["AT"]
    cuda = MODE["device"].startswith("cuda")
    be = make_backend()
    cfg = cfg_of(P["e_setting"])
    dry = MODE["dry"]
    n_seeds = 4 if dry else 256
    hand = [L.entry("hw|" + n, "scols", scols=s) for n, s in L.hw.build_s_hw()]
    timings = {}

    def timed(name, fn):
        check_limits()
        t = time.time()
        fn()
        if cuda:
            torch.cuda.synchronize()
        timings[name] = time.time() - t
        log("smoke", item=name, seconds=round(timings[name], 2))

    n_probe = min(len(at), 4 if dry else 1000)
    timed("boundary_probe", lambda: simulate_one(m, cfg, [L.honest_entry()], at[:n_probe], P["T_val"], "smoke", be))
    timed("score_mlp_batch", lambda: simulate_one(m, cfg, smoke_entries("mlp", 3 if dry else 64), at[:n_seeds], P["T_val"], "smoke", be))
    timed("score_hand_36", lambda: simulate_one(m, cfg, hand[:3 if dry else 36], at[:n_seeds], P["T_val"], "smoke", be))
    timed("score_mlp8_3", lambda: simulate_one(m, cfg, smoke_entries("mlp8", 3), at[:n_seeds], P["T_val"], "smoke", be))
    timed("score_feas_2", lambda: simulate_one(m, cfg, smoke_entries("feas", 2), at[:n_seeds], P["T_val"], "smoke", be))
    for name, role in (("gen_short", "short"), ("gen_long", "long"), ("gen_full", "full"), ("gen_bcurve", "bcurve"),
                       ("gen_cdirect", "cdirect"), ("gen_cfeas", "cfeas")):
        budget = P[role] if role in ("short", "long", "full") else P["short"]
        cands = smoke_entries(KIND[role], budget["lam"])
        sd = at[:budget["n_S"]]
        for rep in ("first", "repeat"):                          # the first call also builds the graph
            timed(f"{name}_{rep}", lambda: simulate_one(m, cfg, cands, sd, budget["T_train"], "smoke", be))
    for kind in ("mlp", "mlp8", "direct", "feas"):               # one checkpoint validation: 1 policy, the RT2_AS shape
        ents = smoke_entries(kind, 1)
        for rep in ("first", "repeat"):
            timed(f"val_{kind}_{rep}", lambda: simulate_one(m, cfg, ents, at[:n_seeds], P["T_val"], "smoke", be))
    be.release()

    # graph == eager, bitwise, for every kind that is graph-stepped; on the CPU rehearsal the emulated graph is used
    from arbitration.rl import graphsim
    T_check = 600 if dry else 6000
    checks = {}
    for kind in ("mlp", "mlp8", "direct", "feas", "ablate"):
        ents = smoke_entries(kind, 3)
        sd = at[:4]
        eager = L.run_batch(cfg, ents, sd, T_check, T_check - P["exclude"], MODE["device"], None, P["belief_grid"])
        gs = make_backend() if cuda else ea1.Backend("cpu", graphsim.GraphSim(K=P["kernel_K"], capture=False), None)
        with gs:
            graph = L.run_batch(cfg, ents, sd, T_check, T_check - P["exclude"], MODE["device"], gs.gs, P["belief_grid"])
        gs.release()
        checks[kind] = bitwise(eager, graph)
        log("smoke", item="graph==eager " + kind, ok=checks[kind])
    base = smoke_entries("mlp", 3)
    ext = [L.entry(e["name"], "direct", theta=L.embed_direct(e["theta"])) for e in base]
    a = L.run_batch(cfg, base, at[:4], T_check, T_check - P["exclude"], MODE["device"], None)
    b = L.run_batch(cfg, ext, at[:4], T_check, T_check - P["exclude"], MODE["device"], None)
    zero_ext = bitwise(a, b)
    log("smoke", item="zero-weight extension bitwise", ok=zero_ext)

    graph_ok = all(checks.values())
    passed = bool(graph_ok and zero_ext)
    rec = dict(schema="rt2-smoke/1", dry=dry, device=MODE["device"], environment=ea2.environment(), block="RT2_AT",
               code_sha256=code, passed=passed, timings_s=timings, graph_equals_eager=graph_ok, graph_checks=checks,
               zero_extension_bitwise=zero_ext, lanes=1, projected_hours=projected_hours(P, timings))
    write(d / "smoke.json", seal(rec))
    log("smoke", done=True, passed=passed, graph_equals_eager=graph_ok, zero_extension_bitwise=zero_ext,
        projected_hours=rec["projected_hours"])
    if not passed:
        raise SystemExit("smoke: a bitwise check FAILED; do not freeze, report to the user")


def projected_hours(P, t):
    """One-lane projection from the measured seconds: training generations plus checkpoint validations, once without any
    saturation extension and once with every extendable chain run twice as long.  Pool scoring is a rough batch count."""
    if MODE["dry"]:
        return None
    n_groups = len(P["boundary"]["kappas"]) * len(P["boundary"]["Ls"])
    chains = dict(short=(24, "short", "mlp", True), long=(2, "long", "mlp", True), full=(3, "full", "mlp", False),
                  bcurve=(6, "short", "mlp8", True), cdirect=(4, "short", "direct", True), cfeas=(4, "short", "feas", True))
    out = {}
    for case, factor in (("no_extension", 1), ("all_extended", 2)):
        parts = dict(boundary=n_groups * 10 * t["boundary_probe"],
                     scoring=n_groups * 3 * (3 * t["score_mlp_batch"] + t["score_hand_36"]))
        for name, (count, budget, kind, extendable) in chains.items():
            gens, every = P[budget]["gens"], P[budget]["val_every"]
            f = factor if extendable else 1
            checks = -(-gens // every)                       # validations after generation 0 (the last one is at `gens`)
            parts[name] = count * (f * gens * t[f"gen_{name}_repeat"] + (f * checks + 1) * t[f"val_{kind}_repeat"])
        out[case] = dict({k: round(v / 3600, 2) for k, v in parts.items()}, total=round(sum(parts.values()) / 3600, 1))
    return out


# =============================================================================================== CLI
def status():
    d = out_dir()
    print("output:", d)
    for f in ("smoke.json", "manifest.json", "selection_frozen.json", "test/ledger.json", "result.json", "report.json"):
        print(f"  {f:28s} {'yes' if (d / f).exists() else '-'}")
    for s in STAGES:
        print(f"  stage {s:22s} {'done' if stage_path(s).exists() else '-'}")
    for folder in ("cg", "test"):
        p = d / folder / "ledger.json"
        for name, e in (read(p).items() if p.exists() else ()):
            print(f"  ledger {folder}/{name}: {e['status']} started_unix={e['started_unix']!r}")
    for r in read_amendments():
        print(f"  amendment {r['date']} {r['file']}: {r['reason']}")
    for p in sorted((d / "chains").glob("*.json")) if (d / "chains").exists() else []:
        st = read(p)
        print(f"    {st['id']}: generation {st['opt']['gen']}, best G_AS {max(r['G_AS'] for r in st['records']):+.5f}")


STAGE_FN = dict(boundary=stage_boundary, score1=stage_score1, short=stage_short, rescore=stage_rescore, controls=stage_controls,
                long=stage_long, full=stage_full, bcurve=stage_bcurve, cdirect=stage_cdirect, cstop=stage_cstop,
                cfeas=stage_cfeas, final=stage_final)


def run_stage(name):
    m = load_manifest()
    for prev in STAGES[:STAGES.index(name)]:
        read_stage(m, prev)
    if stage_path(name).exists():
        read_stage(m, name)
        log(name, skipped="already done")
        return
    be = make_backend()
    STAGE_FN[name](m, Store(m), be)
    be.release()


def run_all():
    d = out_dir()
    if not (d / "manifest.json").exists():
        if not (d / "smoke.json").exists():
            stage_smoke()
        freeze()
        if not MODE["dry"]:
            print("all: commit manifest.json and seed_audit.json, then run `all` again")
            return
    for name in STAGES:
        run_stage(name)
    log("all", done=True, next="select_freeze (by hand), commit, test, report")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["smoke", "freeze", *STAGES, "select_freeze", "test", "report", "all", "status", "ledger-reset"])
    ap.add_argument("--folder", choices=["test", "cg"], help="ledger-reset: which ledger")
    ap.add_argument("--item", help="ledger-reset: the started item (TEST item name, or the CG setting label)")
    ap.add_argument("--reason", help="ledger-reset: why the attempt died")
    ap.add_argument("--confirm-started-unix", type=float, help="ledger-reset: started_unix of the entry (see status)")
    ap.add_argument("--user-authorized", action="store_true", help="ledger-reset: the user authorised one re-run")
    ap.add_argument("--dry", action="store_true", help="rehearsal: tiny budgets, old TRAIN seeds, output below .scratch/rt2/")
    ap.add_argument("--out", help="rehearsal output directory (with --dry only)")
    ap.add_argument("--device", default=None, help="default cuda (cpu with --dry)")
    ap.add_argument("--max-hours", type=float, default=18.0)
    a = ap.parse_args(argv)
    if a.out and not a.dry:
        ap.error("--out is only for --dry")
    device = a.device or ("cpu" if a.dry else "cuda")
    if not a.dry and not device.startswith("cuda") and a.mode not in ("status", "report", "select_freeze", "ledger-reset"):
        ap.error("official stages run on the GPU")
    MODE.update(dry=a.dry, device=device, out=a.out, start=time.time(), max_hours=a.max_hours,
                yield_check=device.startswith("cuda"))
    if a.dry:
        out = out_dir().resolve()
        if (ROOT / OUT_DIR).resolve() in (out, *out.parents):
            ap.error("a rehearsal never writes into the official output directory")
    if a.mode == "status":
        return status()
    if a.mode == "report":
        return stage_report()
    (ROOT / ".scratch").mkdir(exist_ok=True)
    lock = (ROOT / ".scratch" / ("rt2-dry.lock" if a.dry else "rt2.lock")).open("w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit("another RT2 program holds the lock: one heavy job at a time")
    try:
        if a.mode == "select_freeze":
            select_freeze(load_manifest())
            return
        if a.mode == "ledger-reset":
            ledger_reset(a.folder, a.item, a.reason, authorized=a.user_authorized, confirm_started_unix=a.confirm_started_unix)
            return
        prepare_torch()
        if a.mode == "smoke":
            stage_smoke()
        elif a.mode == "freeze":
            freeze()
        elif a.mode == "all":
            run_all()
        elif a.mode == "test":
            be = make_backend()
            stage_test(load_manifest(), be)
        else:
            run_stage(a.mode)
    except (BudgetStop, YieldStop) as exc:
        log(a.mode, stopped=type(exc).__name__, note="run the same command again to resume")
        raise SystemExit(75)


if __name__ == "__main__":
    main()
