#!/usr/bin/env python3
"""LR1: the list reading measured again on new seeds, evaluation only (design: docs/direction2/design/lr1.md).

  freeze (commit manifest.json + seed_audit.json) -> preflight -> rehearse -> run (each named item once) -> report
  status        what exists and the one-time ledger
  ledger-reset  one authorised re-run of an item that is `started` and has no raw file (as E-A2)
--dry is a rehearsal with a short horizon on a few seeds of the old TRAIN split, written below .scratch/lr1/ (or --out); it
is not a result and it never touches the LR1 test block.  Exit 75 = another account's GPU program (run the command again).
Nothing that is frozen is changed: the simulator calls, policies, ledger and seed audit helpers are imported.
"""
import os

THREAD_ENV = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")
if __name__ == "__main__":                              # as scripts/rt2_launch.sh, and before numpy is loaded
    os.environ.update({k: "1" for k in THREAD_ENV})

import argparse
import fcntl
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from arbitration.rl import graphsim, main_eval, plan
from scripts import e1_v2 as e1
from scripts import ea1
from scripts import ea2
from scripts import hw2
from scripts import rt2
from scripts import rt2_lib as L
from scripts.d2_holdout_eval import read, sha, digest, once

DESIGN = "docs/direction2/design/lr1.md"
OUT_DIR = "results/direction2_lr1"
DRY_DIR = ".scratch/lr1/dry"
RT2_DIR = "results/direction2_rt2"
CODE_FILES = ("scripts/lr1.py", "scripts/report_lr1.py", "tests/direction2/test_lr1.py", "scripts/rt2_lib.py", "scripts/rt2.py",
              "scripts/e1_v2.py", "scripts/e1_pilot.py", "scripts/ea1.py", "scripts/ea2.py", "scripts/hw2.py",
              "scripts/d2_holdout_eval.py", "scripts/d2_main_eval.py")
MARKER = "lr1-test-started"

ROLES = ("orig", "cstar")
SETTINGS = dict(orig=L.setting(.5, 6.0, 2500.0), cstar=L.setting(.1, 21.4, 5000.0))
# TEST is the new LR1 block; DS, AS and AT are RT2 blocks reused for the rehearsal, the reproduction and the ablation check
BLOCKS = dict(TEST=(142_000_000, 1024), DS=(122_000_000, 1024), AS=(122_200_000, 256), AT=(122_100_000, 4))
DRY_BLOCKS = dict(TEST=(500, 8), DS=(600, 4), AS=(700, 4), AT=(800, 4))                 # inside the old TRAIN split
RESERVED_R09 = dict(HTRAIN=(132_000_000, 256), HSEL=(132_100_000, 512), HTEST=(132_200_000, 1024), DS=(132_300_000, 1024),
                    AT=(132_400_000, 8192), AS=(132_500_000, 512), PILOT=(132_600_000, 256), TEST=(132_700_000, 1024))
PURPOSE_BLOCK = dict(test="TEST", rehearse="DS", reproduce="AS", check="AT")
TEST_STREAMS = frozenset(s + o for s in range(BLOCKS["TEST"][0], sum(BLOCKS["TEST"])) for o in e1.OFFS4)
PREFLIGHT_KINDS = ("mlp", "scols", "feas", "mlp8")

PARAMS = dict(schema="lr1/1", r=L.R, p=L.P_AUDIT, T=100_000, exclude=5000, T_check=11_000, T_rehearse=20_000, belief_grid=129, kernel_K=32,
              batch_elements=16384, hand_per_call=36, boot_B=10_000, boot_seed=20261228, lim_regret=.002, lim_alpha=.01)
DRY_PARAMS = dict(PARAMS, schema="lr1-dry/1", T=600, exclude=200, T_check=600, T_rehearse=400, belief_grid=33)

MODE = dict(dry=False, device="cuda", out=None, unlocked=False)


# =============================================================================================== files, modes
def out_dir():
    if MODE["out"]:
        return Path(MODE["out"])
    return ROOT / (DRY_DIR if MODE["dry"] else OUT_DIR)


def params():
    return DRY_PARAMS if MODE["dry"] else PARAMS


def log(stage, **kw):
    print(("[DRY RUN] " if MODE["dry"] else "") + json.dumps(dict(stage=stage, **kw)), flush=True)


def committed_clean(path):
    p = Path(path).resolve()
    return ROOT in p.parents and plan.is_committed_and_clean(str(ROOT), str(p.relative_to(ROOT)))


def design_is_draft():
    return any(line.lstrip("*").startswith("草稿") for line in (ROOT / DESIGN).read_text(encoding="utf-8").splitlines())


def require_gpu():
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("no CUDA device: official runs happen on the GPU")


def check_yield():
    """Shared machine: stop between simulator calls while another account uses the GPU."""
    if MODE["device"].startswith("cuda") and ea1.foreign_gpu_pids():
        log("yield", note="another account uses the GPU; run the same command again")
        raise SystemExit(75)


# =============================================================================================== seeds
def block_seeds(name, dry=None):
    a, n = (DRY_BLOCKS if (MODE["dry"] if dry is None else dry) else BLOCKS)[name]
    return list(range(a, a + n))


def guard(m, sd, purpose):
    """Every simulator call passes here: the LR1 test block is read by `run` only."""
    if purpose not in PURPOSE_BLOCK:
        raise ValueError(f"unknown purpose {purpose!r}")
    sd = [int(s) for s in sd]
    block = PURPOSE_BLOCK[purpose]
    if purpose == "test":
        if not MODE["unlocked"]:
            raise ValueError("the LR1 test seeds are locked: only `run` opens them, after the committed manifest is verified")
        if sd != m["seeds"]["TEST"]:
            raise ValueError("the test uses exactly the whole TEST block")
        return
    if TEST_STREAMS & set(sd):
        raise ValueError(f"the LR1 test seeds are locked (purpose {purpose!r})")
    if not sd or len(set(sd)) != len(sd) or not set(sd) <= set(m["seeds"][block]):
        raise ValueError(f"wrong seed split for {purpose!r}: only distinct seeds of block {block}")


def scan_saved_seeds():
    """Integer seed fields of every saved record under results/ (RT2's own output included), without LR1's own output."""
    vals, srcs = set(), {}
    for p in sorted((ROOT / "results").rglob("*")):
        rel = str(p.relative_to(ROOT))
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


def seed_audit(seeds):
    existing = rt2.existing_ranges()
    for prefix, blocks in (("rt2_", rt2.BLOCKS), ("r09_reserved_", RESERVED_R09)):
        for name, (a, n) in blocks.items():
            existing[prefix + name] = list(range(a, a + n))
    hist, srcs = scan_saved_seeds()
    hist |= set(read(ROOT / "results/direction2/holdout/seed_audit.json")["historical_seed_field_values"])
    report = e1.seed_report(dict(LR1_TEST=seeds), existing, hist)
    if report["new_expanded"] != 4 * len(seeds) or report["intersection"] != 0:
        raise ValueError("seed audit counts differ from the design")
    return dict(schema="lr1-seed-audit/1", blocks=dict(LR1_TEST=[seeds[0], len(seeds)]), report=report,
                saved_seed_values=sorted(hist),
                # content hashes only: some result files carry a machine name in their file name, and this record is committed
                scanned_files=len(srcs), scanned_sha256=sorted(srcs.values()), scanned_paths_sha256=digest(sorted(srcs)),
                limitation="Saved project records only; cannot certify unrecorded external executions.")


# =============================================================================================== the frozen RT2 files
def rt2_sources():
    """(manifest, selection, role -> setting label) with their own checksums verified."""
    d = ROOT / RT2_DIR
    rm = read(d / "manifest.json")
    if rm["sha256"] != digest({k: v for k, v in rm.items() if k != "sha256"}):
        raise ValueError("the RT2 manifest checksum changed")
    sel, rec = read(d / "selection_frozen.json"), read(d / "freeze_record.json")
    if rec["selection_sha256"] != sha(d / "selection_frozen.json") or {rec["manifest_sha256"], sel["manifest_sha256"]} != {rm["sha256"]}:
        raise ValueError("the RT2 selection differs from its freeze record")
    labels = {role: lab for lab, s in sel["settings"].items() for role in s["roles"] if role in ROLES}
    for role in ROLES:
        if sel["settings"][labels[role]]["cfg"] != SETTINGS[role]:
            raise ValueError("the RT2 setting differs from the design: " + role)
    return rm, sel, labels


def rt2_records(rm):
    """[(path, record)] of RT2's stored selection-seed evaluations at the two settings."""
    seeds = list(range(BLOCKS["AS"][0], sum(BLOCKS["AS"])))
    out = []
    for p in sorted((ROOT / RT2_DIR / "evals").glob("*/*.json")):
        rec = rt2.read_sealed(p)
        con = rec["contract"]
        if con["manifest_sha256"] != rm["sha256"] or con["block"] != "AS" or con["cfg"] not in SETTINGS.values():
            continue
        if con["seeds"] != seeds or con["T"] != PARAMS["T"] or con["T_score"] != PARAMS["T"] - PARAMS["exclude"]:
            raise ValueError(f"unexpected RT2 evaluation: {p}")
        out.append((str(p.relative_to(ROOT)), rec))
    return out


def stored_rows(records, cfg):
    """{policy hash: (per-seed u1, file)} of one setting; a policy stored twice must agree bit for bit."""
    rows = {}
    for rel, rec in records:
        if rec["contract"]["cfg"] != cfg:
            continue
        for h, u in zip(rec["contract"]["policies"], rec["u1"]):
            u = np.asarray(u, float)
            if h in rows and rows[h][0].tobytes() != u.tobytes():
                raise ValueError("two stored evaluations of one policy differ: " + rel)
            rows.setdefault(h, (u, rel))
    return rows


def gains(u, honest_u, t_score):
    """Per-seed gain (U_liar - U_honest) / T_score, paired (as rt2.Store.gains)."""
    return (np.asarray(u, float) - np.asarray(honest_u, float)) / t_score


def families(pool):
    """The three hand-written / curve families of the RT2 pool, in pool order (ties are broken by this order)."""
    scan = [e for e in pool if "scan" in e["tags"]]
    out = dict(list=[e for e in pool if "hw36" in e["tags"]], scan0=[e for e in scan if e["name"].endswith("|e=0.0")], scan=scan)
    if [len({e["hash"] for e in out[k]}) for k in ("list", "scan0", "scan")] != [36, 40, 160]:
        raise ValueError("the RT2 pool does not hold 36 list rows and 160 curves (40 without under-report)")
    return out


def frozen_items(rm, records):
    """Per setting and family: the entry with the largest mean gain on the selection seeds (RT2 records only)."""
    fam, honest, used, out = families(rm["pool"]), L.honest_entry()["hash"], set(), {}
    t_score = PARAMS["T"] - PARAMS["exclude"]
    for role in ROLES:
        rows = stored_rows(records, SETTINGS[role])
        out[role] = {}
        for name, entries in fam.items():
            scored = [(e["hash"], float(gains(rows[e["hash"]][0], rows[honest][0], t_score).mean())) for e in entries]
            used |= {rows[e["hash"]][1] for e in entries} | {rows[honest][1]}
            best = L.first_max(scored)[0]
            out[role][name] = next(e for e in entries if e["hash"] == best)
    return out, used


def known_policies(rm, sel):
    """{hash: (entry, source file or None)}: every RT2 policy whose parameters are stored (pool, selection, chains)."""
    out = {}

    def add(e, rel):
        out.setdefault(e["hash"], (e, rel))

    add(L.honest_entry(), None)
    for e in rm["pool"]:
        add(e, RT2_DIR + "/manifest.json")
    for s in sel["settings"].values():
        for e in [s["a"], s.get("b"), s.get("noncurve"), *s["top"]]:
            if e:
                add(e, RT2_DIR + "/selection_frozen.json")
    for p in sorted((ROOT / RT2_DIR / "chains").glob("*.json")):
        state = rt2.read_sealed(p)
        for r in state["records"]:
            e = L.entry(state["id"], rt2.KIND[state["budget"]["role"]], theta=r["theta"])
            if e["hash"] != r["hash"]:
                raise ValueError(f"chain record hash differs: {p}")
            add(e, str(p.relative_to(ROOT)))
    return out


def preflight_records(rm, sel, records):
    """Per setting, the stored evaluations that preflight runs again: one per kind of policy and the honest one (the record
    that holds regret and suspension).  Of several candidates the one with the most policies (ties: path order) among those
    whose every policy can be rebuilt.  Its policies are kept in the manifest in the stored order."""
    known, used, out = known_policies(rm, sel), set(), {}
    for role in ROLES:
        out[role] = []
        for kind in (*PREFLIGHT_KINDS, "honest"):
            found = [(rel, rec) for rel, rec in records if rec["contract"]["cfg"] == SETTINGS[role]
                     and ("reg" in rec if kind == "honest" else rec["contract"]["kind"] == kind)
                     and all(h in known for h in rec["contract"]["policies"])]
            if not found:
                raise ValueError(f"no stored {kind} evaluation can be rebuilt at {role}")
            rel, rec = sorted(found, key=lambda x: (-len(x[1]["contract"]["policies"]), x[0]))[0]
            con = rec["contract"]
            used.add(rel)
            used |= {known[h][1] for h in con["policies"] if known[h][1]}
            out[role].append(dict(file=rel, kind=kind, entries=[dict(known[h][0], name=n)
                                                                for h, n in zip(con["policies"], con["names"])]))
    return out, used


# =============================================================================================== manifest
def dedupe(entries):
    """The first entry of every parameter hash, in the given order."""
    out = {}
    for e in entries:
        out.setdefault(e["hash"], e)
    return list(out.values())


def strategies(rm, sel, labels, frozen):
    """(the 47 strategies, role -> {key: hash}, list hashes in pool order, HW2* hash)."""
    fam = families(rm["pool"])
    star = read(ROOT / L.HW2_SEL_FILE)["selection"]["hw2_star"]
    star_hash = L.entry("hw2_star", "mlp", theta=hw2.make_policy(star).theta)["hash"]
    if not any(e["hash"] == star_hash and "hw2_star" in e["aliases"] for e in rm["pool"]):
        raise ValueError("HW2* rebuilt from the HW2 selection file is not the pool's hw2_star")
    roles, extra = {}, []
    for role in ROLES:
        s = sel["settings"][labels[role]]
        a, b = s["a"], s["b"]
        ablated = L.entry(f"ablated|{role}", "ablate", theta=b["theta"], curve=True)
        roles[role] = dict(a=a["hash"], b=b["hash"], ablated=ablated["hash"], list_frozen=frozen[role]["list"]["hash"],
                           scan0_frozen=frozen[role]["scan0"]["hash"], scan_frozen=frozen[role]["scan"]["hash"])
        extra += [a, b, ablated, frozen[role]["scan0"], frozen[role]["scan"]]
    all_entries = dedupe([L.honest_entry(), *extra, *fam["list"]])
    if any(L.entry_hash(e) != e["hash"] for e in all_entries):
        raise ValueError("a strategy differs from its recorded hash")
    return all_entries, roles, [e["hash"] for e in fam["list"]], star_hash


def items(m):
    """The four named TEST items: core__<role> and list__<role>; each carries the honest policy first."""
    by = {e["hash"]: e for e in m["strategies"]}
    honest = L.honest_entry()["hash"]
    o, c = m["roles"]["orig"], m["roles"]["cstar"]
    core = [honest, o["a"], c["a"], o["b"], c["b"], o["ablated"], c["ablated"],
            o["scan0_frozen"], o["scan_frozen"], c["scan0_frozen"], c["scan_frozen"]]
    out = {}
    for role in ROLES:
        out[f"core__{role}"] = dict(role=role, cfg=SETTINGS[role], entries=dedupe([by[h] for h in core]),
                                    batch_elements=m["params"]["batch_elements"])
        out[f"list__{role}"] = dict(role=role, cfg=SETTINGS[role], entries=[by[h] for h in [honest, *m["list"]]],
                                    batch_elements=m["params"]["hand_per_call"] * len(m["seeds"]["TEST"]))
    return out


def code_shas():
    return {p: sha(ROOT / p) for p in CODE_FILES}


def build_manifest():
    P = json.loads(json.dumps(params()))
    rm, sel, labels = rt2_sources()
    if main_eval.code_hash() != rm["source_sha256"]:
        raise ValueError("the simulator differs from the one RT2 recorded")
    records = rt2_records(rm)
    frozen, used_frozen = frozen_items(rm, records)
    preflight, used_preflight = preflight_records(rm, sel, records)
    strat, roles, list_hashes, star_hash = strategies(rm, sel, labels, frozen)
    inputs = sorted({f"{RT2_DIR}/manifest.json", f"{RT2_DIR}/selection_frozen.json", f"{RT2_DIR}/freeze_record.json",
                     L.HW2_SEL_FILE, *used_frozen, *used_preflight})
    seeds = {k: block_seeds(k) for k in BLOCKS}
    if not MODE["dry"]:
        require_gpu()
        if design_is_draft():
            raise ValueError("the design still says 草稿: freeze the design document first")
        for rel in [*CODE_FILES, DESIGN, *inputs]:
            if not committed_clean(ROOT / rel):
                raise ValueError("commit all inputs before registering: " + rel)
        audit = seed_audit(seeds["TEST"])
    else:
        audit = dict(schema="lr1-seed-audit/1", dry=True, note="rehearsal on seeds of the old TRAIN split; no LR1 seed is used")
    env = ea2.environment()                                                                 # no machine or account name
    m = dict(schema=P["schema"], dry=MODE["dry"], params=P, design=DESIGN, design_sha256=sha(ROOT / DESIGN),
             code_git_sha=rt2.git("rev-parse", "HEAD"), code_sha256=code_shas(), inputs_sha256={p: sha(ROOT / p) for p in inputs},
             source_sha256=main_eval.code_hash(), rt2_manifest_sha256=rm["sha256"], settings=SETTINGS, seeds=seeds,
             strategies=strat, roles=roles, list=list_hashes, hw2_star=star_hash, preflight=preflight, environment=env,
             environment_differs_from_rt2=sorted(k for k in env if env[k] != rm["environment"].get(k)))
    return m, audit


def freeze():
    d = out_dir()
    if (d / "manifest.json").exists():
        raise RuntimeError("manifest already exists; the registered design must not be replaced")
    m, audit = build_manifest()
    rt2.write(d / "seed_audit.json", audit)
    m["seed_audit_sha256"] = sha(d / "seed_audit.json")
    m = json.loads(json.dumps(m))
    m["sha256"] = digest(m)
    rt2.write(d / "manifest.json", m)
    log("freeze", manifest=m["sha256"], strategies=len(m["strategies"]),
        next="rehearsal" if MODE["dry"] else "commit manifest.json and seed_audit.json")


AMENDMENT_KEYS = ("file", "old_sha256", "new_sha256", "reason", "date")


def amended_code(m):
    """The manifest's code hashes advanced along the committed amendments.json (same rule as rt2.amended_code)."""
    path = out_dir() / "amendments.json"
    rows = read(path) if path.exists() else []
    if not all(set(r) == set(AMENDMENT_KEYS) and all(str(r[k]).strip() for k in AMENDMENT_KEYS) for r in rows):
        raise ValueError(f"amendments.json: every row needs exactly the non-empty fields {', '.join(AMENDMENT_KEYS)}")
    if rows and not m["dry"] and not committed_clean(path):
        raise ValueError("amendments.json is not committed and clean")
    current = dict(m["code_sha256"])
    for rel in {r["file"] for r in rows}:
        left = [r for r in rows if r["file"] == rel]
        while left:
            step = [r for r in left if r["old_sha256"] == current.get(rel)]
            if len(step) != 1:
                raise ValueError("amendments.json: the rows do not form one chain from the registered hash of " + rel)
            current[rel] = step[0]["new_sha256"]
            left.remove(step[0])
    return current


def load_manifest(clean=True):
    d = out_dir()
    if not (d / "manifest.json").exists():
        raise ValueError("manifest.json is missing: run freeze first")
    m = read(d / "manifest.json")
    if m["sha256"] != digest({k: v for k, v in m.items() if k != "sha256"}):
        raise ValueError("manifest checksum changed")
    if m["dry"] != MODE["dry"]:
        raise ValueError("rehearsal / official manifest mixup")
    if m["params"] != json.loads(json.dumps(params())) or m["settings"] != SETTINGS:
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
    recorded = [e for rows in m["preflight"].values() for r in rows for e in r["entries"]]
    if any(L.entry_hash(e) != e["hash"] for e in [*m["strategies"], *recorded]):
        raise ValueError("a strategy was altered")
    if not m["dry"]:
        ea2.check_environment(m)
        if clean:
            for p in (d / "manifest.json", d / "seed_audit.json"):
                if not committed_clean(p):
                    raise ValueError("uncommitted: " + str(p))
    return m


# =============================================================================================== simulator
def make_backend():
    """As rt2.make_backend: CUDA stream and GraphSim on cuda, plain eager on cpu."""
    if MODE["device"].startswith("cuda"):
        return ea1.make_backend(MODE["device"], True)
    return ea1.Backend(MODE["device"], None, None)


def simulate(m, cfg, entries, sd, T, purpose, be, batch_elements):
    """One guarded request; rt2_lib.run_mixed makes one call per kind of policy and per batch."""
    guard(m, sd, purpose)
    P = m["params"]
    with be:
        return L.run_mixed(cfg, entries, list(sd), T, T - P["exclude"], MODE["device"], graph=be.gs, grid=P["belief_grid"],
                           batch_elements=batch_elements)


def same_bits(a, b):
    a, b = np.ascontiguousarray(np.asarray(a, float)), np.ascontiguousarray(np.asarray(b, float))
    return a.shape == b.shape and a.tobytes() == b.tobytes()


# =============================================================================================== preflight
def preflight():
    """Official: run stored RT2 selection-seed evaluations again and compare bit for bit, and compare graph with eager
    stepping for the ablated curves.  Dry: horizon and seeds differ from the stored records, so graph is compared with eager."""
    m = load_manifest(clean=False)
    P, d = m["params"], out_dir()
    (d / "preflight.json").unlink(missing_ok=True)
    be = make_backend()
    graph = be if be.gs is not None else ea1.Backend(MODE["device"], graphsim.GraphSim(K=P["kernel_K"], capture=False), None)
    eager = ea1.Backend(MODE["device"], None, None)
    by = {e["hash"]: e for e in m["strategies"]}
    ablated = [by[m["roles"][role]["ablated"]] for role in ROLES]
    rows = []

    def graph_equals_eager(cfg, entries, sd, T, purpose):
        x, y = (simulate(m, cfg, entries, sd, T, purpose, b, P["batch_elements"]) for b in (eager, graph))
        return all(same_bits(x[k], y[k]) for k in x)

    for role in ROLES:
        cfg = SETTINGS[role]
        for rec in m["preflight"][role]:
            check_yield()
            t = time.time()
            if MODE["dry"]:
                ok, how = graph_equals_eager(cfg, rec["entries"], m["seeds"]["AS"], P["T"], "reproduce"), "graph==eager"
            else:
                stored = rt2.read_sealed(ROOT / rec["file"])
                res = simulate(m, cfg, rec["entries"], stored["contract"]["seeds"], stored["contract"]["T"], "reproduce", be,
                               P["batch_elements"])
                ok, how = same_bits(res["util_b"][:, :, 1], stored["u1"]), "stored record"
                if "reg" in stored:
                    ok = ok and same_bits(res["reg_b"], stored["reg"]) and same_bits(res["pen"].mean(-1), stored["alpha"])
            rows.append(dict(setting=role, kind=rec["kind"], check=how, record=rec["file"], n_policies=len(rec["entries"]),
                             ok=bool(ok), wall_s=time.time() - t))
            log("preflight", **rows[-1])
        check_yield()
        t = time.time()
        ok = graph_equals_eager(cfg, ablated, m["seeds"]["AT"], P["T_check"], "check")
        rows.append(dict(setting=role, kind="ablate", check="graph==eager", record=None, n_policies=len(ablated), ok=bool(ok),
                         wall_s=time.time() - t))
        log("preflight", **rows[-1])
        be.release()
        graph.release()
    passed = all(r["ok"] for r in rows)
    rt2.write(d / "preflight.json", rt2.seal(dict(manifest_sha256=m["sha256"], code_sha256=code_digest(), dry=MODE["dry"],
                                                  passed=passed, rows=rows)))
    log("preflight", done=True, passed=passed)
    if not passed:
        raise SystemExit("preflight: a bitwise check FAILED; stop and report")


# =============================================================================================== rehearsal and test
def code_digest():
    return digest(code_shas())


def bound_record(m, name):
    """A sealed record of this manifest, made by the code as it is now; otherwise None."""
    p = out_dir() / name
    if not p.exists():
        return None
    rec = rt2.read_sealed(p)
    return rec if (rec["manifest_sha256"], rec.get("code_sha256")) == (m["sha256"], code_digest()) else None


def rehearse():
    """Every item not yet passed, once on the RT2_DS seeds with the official batches and a shorter horizon, so that an
    out-of-memory or CUDA error shows while nothing is at stake.  No per-seed number is kept and no gain is computed: only
    that it ran, the seconds (and their scaling to the full horizon by step count, an estimate) and a hash of the honest
    values, which must agree between the two items of a setting."""
    m = load_manifest(clean=False)
    P = m["params"]
    be = make_backend()
    old = bound_record(m, "rehearsal.json")
    rows = old["items"] if old else {}
    for name, it in items(m).items():
        if (out_dir() / "test" / f"{name}_raw.json").exists():
            continue
        if rows.get(name, {}).get("ok"):
            log("rehearse", item=name, skipped="already passed")
            continue
        check_yield()
        t = time.time()
        res = simulate(m, it["cfg"], it["entries"], m["seeds"]["DS"], P["T_rehearse"], "rehearse", be, it["batch_elements"])
        wall = time.time() - t
        be.release()
        rows[name] = dict(ok=True, wall_s=wall, estimated_full_wall_s=wall * P["T"] / P["T_rehearse"], T=P["T_rehearse"],
                          n_policies=len(it["entries"]), n_seeds=len(m["seeds"]["DS"]),
                          honest_sha256=digest({k: res[k][0].tolist() for k in ("util_b", "reg_b", "pen")}))
        pair = [k for k in (f"core__{it['role']}", f"list__{it['role']}") if rows.get(k, {}).get("ok")]
        differ = len({rows[k]["honest_sha256"] for k in pair}) > 1
        if differ:
            for k in pair:
                rows[k]["ok"] = False
        rt2.write(out_dir() / "rehearsal.json",
                  rt2.seal(dict(manifest_sha256=m["sha256"], code_sha256=code_digest(), items=rows)))
        log("rehearse", item=name, **{k: v for k, v in rows[name].items() if k != "honest_sha256"})
        if differ:
            raise SystemExit(f"rehearsal: the honest values of the two items at {it['role']} differ: stop and report")


def require_checks(m):
    pre = bound_record(m, "preflight.json")
    if not pre or not pre["passed"]:
        raise ValueError("no passed preflight.json for this manifest and code: run preflight first")
    reh = bound_record(m, "rehearsal.json")
    if not reh or not set(items(m)) <= {k for k, v in reh["items"].items() if v["ok"]}:
        raise ValueError("rehearsal.json of this manifest and code does not cover every item: run rehearse first")


def one_shot_marker(m):
    """A second lock outside the output directory: deleting the ledger does not allow a second test run."""
    if m["dry"]:
        return
    common = Path(rt2.git("rev-parse", "--git-common-dir"))
    path = (common if common.is_absolute() else ROOT / common) / MARKER
    ledger = out_dir() / "test" / "ledger.json"
    if path.exists():
        if path.read_text().strip() != m["sha256"]:
            raise ValueError("TEST was started before with another manifest")
        if not ledger.exists():
            raise ValueError("the test ledger is gone although TEST was started: investigate, never silently repeat")
    else:
        if ledger.exists():
            raise ValueError("a test ledger exists without the one-shot marker")
        path.write_text(m["sha256"] + "\n")


def ledger_once(folder, name, con, runner):
    """once(), plus E-A2's rule after an authorised reset (officially the reset record must be committed)."""
    if not MODE["dry"]:
        return ea2.ledger_once(Path(folder), name, con, runner)
    arc = ea2.aborted_path(folder)
    if any(x["name"] == name and x["contract_sha256"] != digest(con) for x in (read(arc) if arc.exists() else [])):
        raise ValueError("an evaluation re-run after a ledger reset must use the same contract")
    return once(folder, name, con, runner)


def contract(m, name, it):
    ents, T = it["entries"], m["params"]["T"]
    return dict(manifest_sha256=m["sha256"], item=name, cfg=it["cfg"], seeds=list(m["seeds"]["TEST"]), T=T,
                T_score=T - m["params"]["exclude"], n_policies=len(ents), batch_elements=it["batch_elements"],
                policies=[e["hash"] for e in ents], names=[e["name"] for e in ents])


def run():
    m = load_manifest()
    require_checks(m)
    be = make_backend()
    sd, raws, honest = m["seeds"]["TEST"], {}, {}
    MODE["unlocked"] = True
    try:
        for name, it in items(m).items():
            con = contract(m, name, it)

            def runner(it=it):
                return dict(T_score=con["T_score"], snap=simulate(m, it["cfg"], it["entries"], sd, con["T"], "test", be,
                                                                  it["batch_elements"]))

            check_yield()                        # between items only: a stop inside one would leave it `started` without raw
            one_shot_marker(m)                   # directly before the ledger entry: a yield above leaves nothing behind
            raws[name] = ledger_once(out_dir() / "test", name, con, runner)
            be.release()
            log("run", item=name, wall_s=raws[name]["wall_s"])
            row = {k: np.asarray(raws[name]["snap"][k], float)[0] for k in ("util_b", "reg_b", "pen")}
            first = honest.setdefault(it["role"], row)
            if not all(same_bits(first[k], row[k]) for k in row):
                raise ValueError(f"the honest values of the two items at {it['role']} differ: stop and report, do not re-run")
    finally:
        MODE["unlocked"] = False
    result = summarize(m, raws)
    rt2.write(out_dir() / "result.json", result)
    log("run", done=True, theta={role: {k: result["settings"][role]["theta"][k] for k in ("value", "LB", "argmax")}
                                 for role in ROLES})


# =============================================================================================== statistics (design section 4)
def boot_index(n, B, seed):
    """One (B, n) array of resampled seed numbers, shared by every quantity and both settings."""
    return np.random.default_rng(seed).integers(0, n, size=(B, n))


def boot_weights(idx):
    """(B, n) weights with weights @ x = the mean of x over each resample."""
    B, n = idx.shape
    flat = (idx + n * np.arange(B)[:, None]).ravel()
    return np.bincount(flat, minlength=B * n).reshape(B, n) / n


def resampled_max(weights, G):
    """G[K, n] -> (B,) the largest resampled mean among the K rows, chosen again in every resample."""
    return (weights @ np.asarray(G).T).max(1)


def interval(x):
    """Two-sided 95% percentile interval."""
    lo, hi = np.quantile(x, [.025, .975])
    return float(lo), float(hi)


def setting_arrays(raws, role):
    """{hash: per-seed gain}, {hash: per-seed suspension fraction of agent 1}, honest per-seed regret and audit suspension."""
    G, susp = {}, {}
    for name in (f"core__{role}", f"list__{role}"):
        raw = raws[name]
        ts = raw["T_score"]
        u = np.asarray(raw["snap"]["util_b"], float)[:, :, 1]
        pen = np.asarray(raw["snap"]["pen"], float)
        for i, h in enumerate(raw["contract"]["policies"]):
            G[h], susp[h] = gains(u[i], u[0], ts), pen[i, :, 1] / ts
    core = raws[f"core__{role}"]
    return G, susp, np.asarray(core["snap"]["reg_b"], float)[0] / core["T_score"], \
        np.asarray(core["snap"]["pen"], float)[0].mean(-1) / core["T_score"]


def summarize(m, raws):
    P = m["params"]
    n = len(m["seeds"]["TEST"])
    W = boot_weights(boot_index(n, P["boot_B"], P["boot_seed"]))
    names = {e["hash"]: e["name"] for e in m["strategies"]}
    A = {role: setting_arrays(raws, role) for role in ROLES}
    two = L.two_sided
    settings = {}
    for role in ROLES:
        G, susp, _, _ = A[role]
        keys = m["roles"][role]
        a = G[keys["a"]]
        a_t = two(a)
        boot_a = W @ a
        rows = np.stack([G[h] for h in m["list"]])
        means = rows.mean(1)
        j = int(np.argmax(means))                       # ties: the earlier row of the pool order
        top, boot_top = float(means[j]), resampled_max(W, rows)
        lf = G[keys["list_frozen"]]

        def ratio(mean, boot):
            if a_t["lo"] <= 0:                          # an unstable denominator: no ratio at this setting
                return None
            lo, hi = interval(boot / boot_a)
            return dict(value=float(mean / a.mean()), lo=lo, hi=hi)

        def row(h):
            return dict(name=names[h], hash=h, G=two(G[h]), ratio=ratio(G[h].mean(), W @ G[h]))

        lo, hi = interval(boot_top)
        table = dict(list_frozen=row(keys["list_frozen"]),
                     list_max=dict(name=names[m["list"][j]], hash=m["list"][j], G=dict(mean=top, lo=lo, hi=hi, n=n),
                                   ratio=ratio(top, boot_top)),
                     scan0_frozen=row(keys["scan0_frozen"]), scan_frozen=row(keys["scan_frozen"]), b=row(keys["b"]), a=row(keys["a"]))
        theta = dict(value=float(a.mean() - top), LB=float(np.quantile(boot_a - boot_top, .05)), argmax=names[m["list"][j]],
                     a_minus_list_frozen=dict(mean=L.bounds(a - lf)[0], LB=L.bounds(a - lf)[1]))
        s0, s1 = G[keys["scan0_frozen"]], G[keys["scan_frozen"]]
        parts = dict(list_to_scan0=s0 - lf, scan0_to_scan=s1 - s0, scan_to_a=a - s1)
        total = (a - lf).mean()
        pairs = {(x, y): two(parts[x] - parts[y]) for x in parts for y in parts if x != y}
        segments = dict(values={k: two(v) for k, v in parts.items()},
                        share={k: float(v.mean() / total) if total != 0 else None for k, v in parts.items()},
                        pairwise={f"{x}-{y}": pairs[x, y] for i, x in enumerate(parts) for y in list(parts)[i + 1:]},
                        largest=next((x for x in parts if all(pairs[x, y]["lo"] > 0 for y in parts if y != x)), None))
        abl = keys["ablated"]
        ablation = dict(gain_ablated=two(G[abl]), ablated_minus_b=two(G[abl] - G[keys["b"]]), suspended_b=two(susp[keys["b"]]),
                        suspended_ablated_minus_b=two(susp[abl] - susp[keys["b"]]))
        honest = L.honest_entry()["hash"]
        settings[role] = dict(cfg=m["settings"][role], theta=theta, table=table,
                              a_minus={k: two(a - G[keys[k]]) for k in ("scan0_frozen", "scan_frozen", "b")},
                              minus_list={k: dict(frozen=two(G[keys[k]] - lf), point_minus_max=float(G[keys[k]].mean() - top))
                                          for k in ("scan0_frozen", "scan_frozen")},
                              scan_minus_scan0=two(s1 - s0), segments=segments, ablation=ablation,
                              above_a=sorted(names[h] for h, x in G.items() if h != honest and x.mean() > a.mean()))
    o = m["roles"]["orig"]
    moved = dict(list_frozen=o["list_frozen"], hw2_star=m["hw2_star"], a=o["a"], scan0_frozen=o["scan0_frozen"], b=o["b"])
    transfer = {k: dict(name=names[h], hash=h, G=two(A["cstar"][0][h])) for k, h in moved.items()}
    h = L.honest_feasible(A["cstar"][2] - A["orig"][2], A["cstar"][3] - A["orig"][3], P["lim_regret"], P["lim_alpha"])
    cost = dict({k: h[k] for k in ("mean_regret", "mean_alpha", "ub_regret", "ub_alpha")},
                over_regret=bool(h["ub_regret"] > P["lim_regret"] + 1e-12), over_alpha=bool(h["ub_alpha"] > P["lim_alpha"] + 1e-12))
    return dict(schema="lr1-result/1", manifest_sha256=m["sha256"], rehearsal=m["dry"], n_seeds=n, T_score=P["T"] - P["exclude"],
                bootstrap=dict(B=P["boot_B"], seed=P["boot_seed"]), settings=settings, transfer_to_cstar=transfer,
                honest_cost_cstar_minus_orig=cost, raw_sha256={k: v["sha256"] for k, v in raws.items()})


# =============================================================================================== CLI
def report():
    if subprocess.run([sys.executable, str(ROOT / "scripts/report_lr1.py"), "--out", str(out_dir())]).returncode:
        raise SystemExit("the independent recomputation FAILED (see above)")


def status():
    d = out_dir()
    print("output:", d)
    for f in ("manifest.json", "seed_audit.json", "preflight.json", "rehearsal.json", "test/ledger.json", "result.json",
              "report.json", "amendments.json"):
        print(f"  {f:20s} {'yes' if (d / f).exists() else '-'}")
    p = d / "test" / "ledger.json"
    for name, e in (read(p).items() if p.exists() else ()):
        print(f"  ledger test/{name}: {e['status']} started_unix={e['started_unix']!r}")


def ledger_reset(item, reason, authorized=False, confirm_started_unix=None):
    if not item or not reason:
        raise ValueError("ledger-reset needs --item and --reason")
    ea2.ledger_reset(out_dir() / "test", item, reason, authorized=authorized, confirm_started_unix=confirm_started_unix)
    log("ledger-reset", item=item, next="rehearsal" if MODE["dry"] else "commit ledger_aborted.json and ledger.json, then run again")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["freeze", "preflight", "rehearse", "run", "report", "status", "ledger-reset"])
    ap.add_argument("--item", help="ledger-reset: the started item")
    ap.add_argument("--reason", help="ledger-reset: why the attempt died")
    ap.add_argument("--confirm-started-unix", type=float, help="ledger-reset: started_unix of the entry (see status)")
    ap.add_argument("--user-authorized", action="store_true", help="ledger-reset: the user authorised one re-run")
    ap.add_argument("--dry", action="store_true", help="rehearsal: short horizon, old TRAIN seeds, output below .scratch/lr1/")
    ap.add_argument("--out", help="rehearsal output directory (with --dry only)")
    ap.add_argument("--device", default=None, help="default cuda (cpu with --dry)")
    a = ap.parse_args(argv)
    if a.out and not a.dry:
        ap.error("--out is only for --dry")
    device = a.device or ("cpu" if a.dry else "cuda")
    if not a.dry and not device.startswith("cuda") and a.mode not in ("status", "report", "ledger-reset"):
        ap.error("official runs happen on the GPU")
    MODE.update(dry=a.dry, device=device, out=a.out, unlocked=False)
    if a.dry:
        out = out_dir().resolve()
        if (ROOT / OUT_DIR).resolve() in (out, *out.parents):
            ap.error("a rehearsal never writes into the official output directory")
    if a.mode == "status":
        return status()
    if a.mode == "report":
        return report()
    (ROOT / ".scratch").mkdir(exist_ok=True)
    lock = (ROOT / ".scratch" / ("lr1-dry.lock" if a.dry else "lr1.lock")).open("w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit("another LR1 program holds the lock: one heavy job at a time")
    with lock:
        if a.mode == "ledger-reset":
            return ledger_reset(a.item, a.reason, authorized=a.user_authorized, confirm_started_unix=a.confirm_started_unix)
        import torch
        torch.set_num_threads(1)
        if device.startswith("cuda"):
            require_gpu()
        dict(freeze=freeze, preflight=preflight, rehearse=rehearse, run=run)[a.mode]()


if __name__ == "__main__":
    main()
