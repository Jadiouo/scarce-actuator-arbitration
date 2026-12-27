#!/usr/bin/env python3
"""LR1 report: recompute every number of result.json from the raw files with code of its own, and compare item by item.

Reads: <out>/manifest.json, seed_audit.json, test/ledger.json, test/*_raw.json, result.json; and RT2's manifest, selection and
stored selection-seed evaluations (the frozen items are picked again here).  It imports nothing from scripts/lr1.py or
scripts/rt2_lib.py.  Writes report.json; exit status 1 if anything disagrees.
    python scripts/report_lr1.py --out results/direction2_lr1
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
RT2_DIR = "results/direction2_rt2"
ROLES = ("orig", "cstar")
CFG = dict(orig=dict(p=.1, tol=6.0, kref=.5, L=2500.0), cstar=dict(p=.1, tol=21.4, kref=.1, L=5000.0))
ITEMS = tuple(f"{kind}__{role}" for role in ROLES for kind in ("core", "list"))
TEST_SEEDS = (142_000_000, 1024)
# the registered constants of an official run, written here again and compared with the manifest
OFFICIAL = dict(T=100_000, exclude=5000, boot_B=10_000, boot_seed=20261228, lim_regret=.002, lim_alpha=.01)


def canon(x):
    return hashlib.sha256(json.dumps(x, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def file_sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def load(p):
    return json.loads(Path(p).read_text())


def unsealed(x):
    return canon({k: v for k, v in x.items() if k != "sha256"})


def params_hash(e):
    body = dict(kind=e["kind"], scols=e["scols"]) if e["kind"] == "scols" else dict(kind=e["kind"], theta=e["theta"])
    return canon(body)


ZERO = canon(dict(kind="mlp", theta=[0.0] * 55))


class Checks:
    def __init__(self):
        self.failed, self.n = [], 0

    def same(self, what, got, want, tol=1e-12):
        self.n += 1
        if isinstance(got, float) or isinstance(want, float):
            ok = got is not None and want is not None and abs(got - want) <= tol
        else:
            ok = got == want
        if not ok:
            self.failed.append(f"{what}: recomputed {got!r}, recorded {want!r}")

    def tree(self, what, got, want):
        """Item by item through nested dicts and lists."""
        if isinstance(got, dict) and isinstance(want, dict):
            self.same(what + " keys", sorted(got), sorted(want))
            for k in got:
                if k in want:
                    self.tree(f"{what}.{k}", got[k], want[k])
        elif isinstance(got, list) and isinstance(want, list):
            self.same(what + " length", len(got), len(want))
            for i, (g, w) in enumerate(zip(got, want)):
                self.tree(f"{what}[{i}]", g, w)
        else:
            self.same(what, got, want)


def frozen_again(rm):
    """role -> {list_frozen, scan0_frozen, scan_frozen}: the largest mean gain on the selection seeds, earlier pool row on ties."""
    scan = [e for e in rm["pool"] if "scan" in e["tags"]]
    fam = dict(list_frozen=[e for e in rm["pool"] if "hw36" in e["tags"]],
               scan0_frozen=[e for e in scan if e["name"].split("|")[-1] == "e=0.0"], scan_frozen=scan)
    stored = {role: {} for role in ROLES}
    for p in sorted((ROOT / RT2_DIR / "evals").glob("*/*.json")):
        rec = load(p)
        con = rec["contract"]
        for role in ROLES:
            if con["manifest_sha256"] == rm["sha256"] and con["block"] == "AS" and con["cfg"] == CFG[role]:
                for h, u in zip(con["policies"], rec["u1"]):
                    stored[role].setdefault(h, np.asarray(u, float) / con["T_score"])
    out = {}
    for role in ROLES:
        out[role] = {}
        for key, entries in fam.items():
            best, value = None, -math.inf
            for e in entries:
                v = float(np.mean(stored[role][e["hash"]] - stored[role][ZERO]))
                if v > value:
                    best, value = e["hash"], v
            out[role][key] = best
    return out


def t_interval(x, level=0.975):
    n = len(x)
    half = stats.t.ppf(level, n - 1) * np.std(x, ddof=1) / math.sqrt(n)
    return float(np.mean(x)), float(np.mean(x) - half), float(np.mean(x) + half)


def two(x):
    mean, lo, hi = t_interval(x)
    return dict(mean=mean, lo=lo, hi=hi, n=len(x))


def resampled(rows, idx, step=500):
    """rows[K, n], idx[B, n] -> [B, K] means, gathered block by block."""
    out = np.empty((len(idx), len(rows)))
    for a in range(0, len(idx), step):
        out[a:a + step] = rows[:, idx[a:a + step]].mean(2).T
    return out


def pct(x, q):
    return float(np.quantile(x, q))


def arrays(raws, role):
    G, susp = {}, {}
    for kind in ("core", "list"):
        r = raws[f"{kind}__{role}"]
        u = np.asarray(r["snap"]["util_b"], float)[:, :, 1]
        pen = np.asarray(r["snap"]["pen"], float)
        for i, h in enumerate(r["contract"]["policies"]):
            G[h] = (u[i] - u[0]) / r["T_score"]
            susp[h] = pen[i, :, 1] / r["T_score"]
    r = raws[f"core__{role}"]
    reg = np.asarray(r["snap"]["reg_b"], float)[0] / r["T_score"]
    alpha = np.asarray(r["snap"]["pen"], float)[0].mean(-1) / r["T_score"]
    return G, susp, reg, alpha


def result_again(m, raws, P):
    """The whole result (design section 4) from the raw files, with the constants P."""
    n = len(m["seeds"]["TEST"])
    idx = np.random.default_rng(P["boot_seed"]).integers(0, n, size=(P["boot_B"], n))
    names = {e["hash"]: e["name"] for e in m["strategies"]}
    A = {role: arrays(raws, role) for role in ROLES}
    settings = {}
    for role in ROLES:
        G, susp, _, _ = A[role]
        k = m["roles"][role]
        a = G[k["a"]]
        singles = [k[x] for x in ("a", "b", "list_frozen", "scan0_frozen", "scan_frozen")]
        hashes = list(dict.fromkeys(singles + m["list"]))
        boot = dict(zip(hashes, resampled(np.stack([G[h] for h in hashes]), idx).T))
        boot_top = np.max([boot[h] for h in m["list"]], axis=0)
        top, top_hash = -math.inf, None
        for h in m["list"]:
            if float(np.mean(G[h])) > top:
                top, top_hash = float(np.mean(G[h])), h
        positive = t_interval(a)[1] > 0

        def ratio(mean, bm):
            if not positive:
                return None
            x = bm / boot[k["a"]]
            return dict(value=float(mean / np.mean(a)), lo=pct(x, .025), hi=pct(x, .975))

        def row(h):
            return dict(name=names[h], hash=h, G=two(G[h]), ratio=ratio(np.mean(G[h]), boot[h]))

        table = {x: row(k[x]) for x in ("list_frozen", "scan0_frozen", "scan_frozen", "b", "a")}
        table["list_max"] = dict(name=names[top_hash], hash=top_hash,
                                 G=dict(mean=top, lo=pct(boot_top, .025), hi=pct(boot_top, .975), n=n), ratio=ratio(top, boot_top))
        lf, s0, s1 = G[k["list_frozen"]], G[k["scan0_frozen"]], G[k["scan_frozen"]]
        parts = dict(list_to_scan0=s0 - lf, scan0_to_scan=s1 - s0, scan_to_a=a - s1)
        total = float(np.mean(a - lf))
        order = ("list_to_scan0", "scan0_to_scan", "scan_to_a")
        largest = None
        for x in order:
            if all(t_interval(parts[x] - parts[y])[1] > 0 for y in order if y != x):
                largest = x
        low = t_interval(a - lf, 0.95)
        abl = k["ablated"]
        settings[role] = dict(
            cfg=CFG[role], table=table,
            theta=dict(value=float(np.mean(a) - top), LB=pct(boot[k["a"]] - boot_top, .05), argmax=names[top_hash],
                       a_minus_list_frozen=dict(mean=low[0], LB=low[1])),
            a_minus={x: two(a - G[k[x]]) for x in ("scan0_frozen", "scan_frozen", "b")},
            minus_list={x: dict(frozen=two(G[k[x]] - lf), point_minus_max=float(np.mean(G[k[x]]) - top))
                        for x in ("scan0_frozen", "scan_frozen")},
            scan_minus_scan0=two(s1 - s0),
            segments=dict(values={x: two(parts[x]) for x in order},
                          share={x: float(np.mean(parts[x]) / total) if total != 0 else None for x in order},
                          pairwise={f"{x}-{y}": two(parts[x] - parts[y]) for i, x in enumerate(order) for y in order[i + 1:]},
                          largest=largest),
            ablation=dict(gain_ablated=two(G[abl]), ablated_minus_b=two(G[abl] - G[k["b"]]), suspended_b=two(susp[k["b"]]),
                          suspended_ablated_minus_b=two(susp[abl] - susp[k["b"]])),
            above_a=sorted(names[h] for h in G if h != ZERO and np.mean(G[h]) > np.mean(a)))
    o = m["roles"]["orig"]
    moved = dict(list_frozen=o["list_frozen"], hw2_star=m["hw2_star"], a=o["a"], scan0_frozen=o["scan0_frozen"], b=o["b"])
    transfer = {x: dict(name=names[h], hash=h, G=two(A["cstar"][0][h])) for x, h in moved.items()}
    dr, da = A["cstar"][2] - A["orig"][2], A["cstar"][3] - A["orig"][3]
    ur, ua = t_interval(dr, 0.95)[2], t_interval(da, 0.95)[2]
    cost = dict(mean_regret=float(np.mean(dr)), mean_alpha=float(np.mean(da)), ub_regret=ur, ub_alpha=ua,
                over_regret=bool(ur > P["lim_regret"] + 1e-12), over_alpha=bool(ua > P["lim_alpha"] + 1e-12))
    return dict(schema="lr1-result/1", manifest_sha256=m["sha256"], rehearsal=m["dry"], n_seeds=n, T_score=P["T"] - P["exclude"],
                bootstrap=dict(B=P["boot_B"], seed=P["boot_seed"]), settings=settings, transfer_to_cstar=transfer,
                honest_cost_cstar_minus_orig=cost, raw_sha256={x: raws[x]["sha256"] for x in ITEMS})


def recompute(d):
    """-> dict(rehearsal, checks, mismatches, result)."""
    d = Path(d)
    ck = Checks()
    m, result = load(d / "manifest.json"), load(d / "result.json")
    ck.same("manifest checksum", unsealed(m), m["sha256"])
    ck.same("seed audit", file_sha(d / "seed_audit.json"), m["seed_audit_sha256"])
    P = m["params"] if m["dry"] else OFFICIAL
    if not m["dry"]:
        for k, v in OFFICIAL.items():
            ck.same(f"params {k}", m["params"][k], v)
        a, n = TEST_SEEDS
        ck.same("test seeds", m["seeds"]["TEST"], list(range(a, a + n)))

    # ---- strategies and frozen items
    by = {}
    for e in m["strategies"]:
        ck.same(f"strategy {e['name']} hash", params_hash(e), e["hash"])
        by[e["hash"]] = e
    rm, sel = load(ROOT / RT2_DIR / "manifest.json"), load(ROOT / RT2_DIR / "selection_frozen.json")
    ck.same("RT2 manifest checksum", unsealed(rm), rm["sha256"])
    ck.same("RT2 manifest used", rm["sha256"], m["rt2_manifest_sha256"])
    frozen = frozen_again(rm)
    names = {ZERO: "honest"}                                   # every strategy's name, from RT2's own files
    for role in ROLES:
        s = next(v for v in sel["settings"].values() if role in v["roles"])
        names.setdefault(s["a"]["hash"], s["a"]["name"])
        names.setdefault(s["b"]["hash"], s["b"]["name"])
        names.setdefault(canon(dict(kind="ablate", theta=s["b"]["theta"])), f"ablated|{role}")
    for e in rm["pool"]:
        names.setdefault(e["hash"], e["name"])
    for e in m["strategies"]:
        ck.same(f"strategy name {e['hash'][:12]}", e["name"], names.get(e["hash"]))
    for role in ROLES:
        s = next(v for v in sel["settings"].values() if role in v["roles"])
        want = dict(frozen[role], a=s["a"]["hash"], b=s["b"]["hash"], ablated=canon(dict(kind="ablate", theta=s["b"]["theta"])))
        ck.tree(f"roles {role}", want, m["roles"][role])
        ck.same(f"setting {role}", (s["cfg"], m["settings"][role]), (CFG[role], CFG[role]))
    ck.same("list rows", m["list"], [e["hash"] for e in rm["pool"] if "hw36" in e["tags"]])
    ck.same("HW2*", [m["hw2_star"]], [e["hash"] for e in rm["pool"] if "hw2_star" in e["aliases"]])

    # ---- raw files and ledger
    o, c = m["roles"]["orig"], m["roles"]["cstar"]
    core = list(dict.fromkeys([ZERO, o["a"], c["a"], o["b"], c["b"], o["ablated"], c["ablated"],
                               o["scan0_frozen"], o["scan_frozen"], c["scan0_frozen"], c["scan_frozen"]]))
    ledger = load(d / "test" / "ledger.json")
    ck.same("ledger items", sorted(ledger), sorted(ITEMS))
    ck.same("raw files", sorted(p.name for p in (d / "test").glob("*_raw.json")), sorted(f"{x}_raw.json" for x in ITEMS))
    raws = {}
    for name in ITEMS:
        kind, role = name.split("__")
        path = d / "test" / f"{name}_raw.json"
        r = load(path)
        con = r["contract"]
        policies = core if kind == "core" else [ZERO, *m["list"]]
        ck.same(f"{name} checksum", unsealed(r), r["sha256"])
        ck.same(f"{name} ledger", (ledger[name]["status"], ledger[name].get("raw_sha256"), ledger[name]["contract_sha256"]),
                ("completed", file_sha(path), canon(con)))
        ck.same(f"{name} bound to", (con["item"], con["manifest_sha256"]), (name, m["sha256"]))
        ck.same(f"{name} cfg", con["cfg"], CFG[role])
        ck.same(f"{name} seeds", con["seeds"], m["seeds"]["TEST"])
        ck.same(f"{name} window", (con["T"], con["T_score"], r["T_score"]), (P["T"], P["T"] - P["exclude"], P["T"] - P["exclude"]))
        ck.same(f"{name} policies", con["policies"], policies)
        raws[name] = r
    for role in ROLES:
        for key in ("util_b", "reg_b", "pen"):
            ck.same(f"honest {key} of the two items at {role}",
                    raws[f"core__{role}"]["snap"][key][0] == raws[f"list__{role}"]["snap"][key][0], True)

    again = result_again(m, raws, P)
    ck.tree("result", again, result)
    return dict(rehearsal=m["dry"], checks=ck.n, mismatches=ck.failed, result=again)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    out = recompute(a.out)
    (Path(a.out) / "report.json").write_text(json.dumps(out, allow_nan=False) + "\n")
    print(("[DRY RUN] " if out["rehearsal"] else "") + f"report: {out['checks']} checks, {len(out['mismatches'])} mismatches")
    for x in out["mismatches"][:40]:
        print("  MISMATCH", x)
    return 1 if out["mismatches"] else 0


if __name__ == "__main__":
    sys.exit(main())
