#!/usr/bin/env python3
"""RT2 report: recompute the registered numbers from the raw files with code of its own, and compare with the main program.

Reads only: manifest.json, stages/*.json, chains/*.json, evals/*/*.json, cg/*_raw.json, test/*_raw.json, selection_frozen.json,
result.json.  It imports nothing from scripts/rt2.py or scripts/rt2_lib.py: bounds, feasibility, the choice of C*, the strongest
liar, the stopping rule and the four-cell verdict are written again here.  Writes report.json (and groups.png when matplotlib is
present); exit status 1 if anything disagrees.
    python scripts/report_rt2.py --out results/direction2_rt2
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np
from scipy import stats

CELLS = {1: "修補成立", 2: "降幅達標、代價超標", 3: "降幅不足", 4: "兩者都不過"}
CHAIN_STAGES = ("short", "rescore", "controls", "long", "full", "bcurve", "cdirect", "cfeas")


def canon(x):
    return hashlib.sha256(json.dumps(x, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def file_sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def load(p):
    return json.loads(Path(p).read_text())


def sealed(p):
    x = load(p)
    if x.get("sha256") != canon({k: v for k, v in x.items() if k != "sha256"}):
        raise SystemExit(f"checksum mismatch: {p}")
    return x


def name_of(cfg):
    return f"k{float(cfg['kref'])!r}_h{float(cfg['tol'])!r}_L{float(cfg['L'])!r}"


def bound(x, q=0.95):
    x = np.asarray(x, float)
    n = x.size
    half = stats.t.ppf(q, n - 1) * np.std(x, ddof=1) / math.sqrt(n)
    return float(np.mean(x)), float(np.mean(x) - half), float(np.mean(x) + half)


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


def best_record(records):
    best = records[0]
    for r in records[1:]:
        if r["G_AS"] > best["G_AS"]:
            best = r
    return best


def boundary_flags(g, seen, n_full, n_coarse):
    """Probed h below the returned one that were feasible: possible only if feasibility is not monotone in h.  Flag, no change."""
    top = 401 if g["excluded"] else round(g["h"] * 10)
    below = lambda n: sorted(i / 10 for (i, k), ok in seen.items() if k == n and ok and i < top)
    return dict(lower_feasible_full=below(n_full), lower_feasible_coarse=below(n_coarse), flag=bool(below(n_full)))


def missed_lie_statement(h_setting, cstar_setting, lb):
    """Design section 10: "the missed liar helped the retune" needs a one-sided 95% lower bound of H - C* above 0."""
    same = h_setting == cstar_setting
    return dict(h_equals_cstar=same, allowed=bool(not same and lb > 0),
                note="H 設定就是 C*：配對差為 0，「漏掉的謊幫助了調參」不能寫" if same else
                ("可寫「漏掉的謊幫助了調參」" if lb > 0 else "H−C* 下界不大於 0，「漏掉的謊幫助了調參」不能寫"))


def expected_items(sel, P):
    """The TEST items the frozen selection implies: name -> (cfg, T, policy hashes), rebuilt here."""
    zero = canon(dict(kind="mlp", theta=[0.0] * 55))
    out = {}
    for lab, s in sel["settings"].items():
        a = s["a"]["hash"]
        out[f"set__{lab}"] = (s["cfg"], P["T_val"], [zero, a] + [e["hash"] for e in s["top"] if e["hash"] != a])
        if "b" in s:
            ablated = canon(dict(kind="ablate", theta=s["b"]["theta"]))
            out[f"b__{lab}"] = (s["cfg"], P["T_val"], [zero, s["b"]["hash"], ablated, s["noncurve"]["hash"]])
        if "cstar" in s["roles"]:
            out["t200k__cstar"] = (s["cfg"], P["T_long_test"], [zero, a])
    return out


class Raw:
    """Every saved evaluation, keyed by (setting, block, T, number of seeds) and policy hash."""

    def __init__(self, d, manifest_sha):
        self.table, self.files = {}, {}
        for p in sorted((d / "evals").glob("*/*.json")):
            rec = sealed(p)
            c = rec["contract"]
            if c["manifest_sha256"] != manifest_sha:
                raise SystemExit(f"evaluation of another manifest: {p}")
            key = (name_of(c["cfg"]), c["block"], c["T"], len(c["seeds"]))
            rows = self.table.setdefault(key, {})
            for i, h in enumerate(c["policies"]):
                row = dict(u1=np.asarray(rec["u1"][i], float), T_score=c["T_score"])
                if "reg" in rec:
                    row.update(reg=np.asarray(rec["reg"][i], float), alpha=np.asarray(rec["alpha"][i], float))
                rows[h] = row
            self.files[str(p.relative_to(d))] = (key, c["policies"])

    def gain(self, cfg, h, block, T, n, honest):
        rows = self.table[(name_of(cfg), block, T, n)]
        return (rows[h]["u1"] - rows[honest]["u1"]) / rows[h]["T_score"]


def recompute(d):
    d = Path(d)
    ck = Checks()
    m = load(d / "manifest.json")
    ck.same("manifest checksum", canon({k: v for k, v in m.items() if k != "sha256"}), m["sha256"])
    P = m["params"]
    honest = canon(dict(kind="mlp", theta=[0.0] * 55))
    raw = Raw(d, m["sha256"])
    stage = {p.stem: sealed(p) for p in sorted((d / "stages").glob("*.json"))}
    n_as, T_val = len(m["seeds"]["AS"]), P["T_val"]
    ts_val = T_val - P["exclude"]

    # ---- boundary: every probed h again, and the chosen h is the lowest feasible one next to an infeasible one
    b = stage["boundary"]
    n_ds = len(m["seeds"]["DS"])
    orig = dict(p=P["p"], tol=P["orig"]["h"], kref=P["orig"]["kappa"], L=P["orig"]["L"])
    base = raw.table[(name_of(orig), "DS", T_val, n_ds)][honest]
    groups, flags = {}, {}
    for g in b["groups"]:
        seen = {}
        for pr in g["probes"]:
            key, _ = raw.files[pr["file"]]
            row = raw.table[key][honest]
            n = pr["n"]
            dr = (row["reg"] - base["reg"][:n]) / ts_val
            da = (row["alpha"] - base["alpha"][:n]) / ts_val
            ur, ua = bound(dr)[2], bound(da)[2]
            ok = bool(ur <= P["boundary"]["lim_regret"] + 1e-12 and ua <= P["boundary"]["lim_alpha"] + 1e-12)
            ck.same(f"boundary {g['id']} h={pr['h_tenths']} n={n} UB_regret", ur, pr["ub_regret"])
            ck.same(f"boundary {g['id']} h={pr['h_tenths']} n={n} UB_alpha", ua, pr["ub_alpha"])
            ck.same(f"boundary {g['id']} h={pr['h_tenths']} n={n} feasible", ok, pr["feasible"])
            seen[(pr["h_tenths"], n)] = ok
        flags[g["id"]] = boundary_flags(g, seen, n_ds, P["boundary"]["n_coarse"])
        if g["excluded"]:
            ck.same(f"boundary {g['id']} excluded", seen.get((400, n_ds)), False)
        else:
            i = round(g["h"] * 10)
            ck.same(f"boundary {g['id']} chosen h feasible", seen.get((i, n_ds)), True)
            if i > 40:
                ck.same(f"boundary {g['id']} h-0.1 infeasible", seen.get((i - 1, n_ds)), False)
            groups[g["id"]] = g["cfg"]

    # ---- chains: validation gains from raw, best checkpoint, pool per stage
    bests = {}
    for s in CHAIN_STAGES:
        for cid, rec in stage.get(s, {}).get("chains", {}).items():
            path = d / "chains" / (cid.replace("/", "__") + ".json")
            ck.same(f"chain file {cid}", file_sha(path), rec["sha256"])
            state = sealed(path)
            for r in state["records"]:
                g = float(raw.gain(rec["cfg"], r["hash"], "AS", T_val, n_as, honest).mean())
                ck.same(f"chain {cid} gen {r['gen']} G_AS", g, r["G_AS"])
            best = best_record(state["records"])
            ck.same(f"chain {cid} best checkpoint", best["hash"], rec["best_hash"])
            bests[cid] = dict(hash=best["hash"], role=rec["role"], cfg=rec["cfg"], G=best["G_AS"])

    start = [(e["hash"], bool(e["curve"]), e["tags"]) for e in m["pool"]]

    def pool_of(stages, extra_ids=()):
        order, curve = [h for h, _, _ in start], {h: c for h, c, _ in start}
        ids = [cid for s in CHAIN_STAGES if s in stages for cid in stage.get(s, {}).get("chains", {})]
        for cid in [*ids, *extra_ids]:
            x = bests[cid]
            if x["role"] == "cdirect":
                continue
            if x["hash"] not in curve:
                order.append(x["hash"])
                curve[x["hash"]] = x["role"] == "bcurve"
            else:
                curve[x["hash"]] = curve[x["hash"]] or x["role"] == "bcurve"
        return order, curve

    def means(cfg, order):
        return [(h, float(raw.gain(cfg, h, "AS", T_val, n_as, honest).mean())) for h in order]

    def first_best(pairs):
        best = pairs[0]
        for x in pairs[1:]:
            if x[1] > best[1]:
                best = x
        return best

    # ---- score1, rescore, C*
    s1 = stage["score1"]
    order0 = [h for h, _, _ in start]
    hand = [h for h, _, tags in start if "hw36" in tags]
    top, hbest = {}, {}
    for gid, cfg in groups.items():
        top[gid] = first_best(means(cfg, order0))[1]
        hbest[gid] = first_best(means(cfg, hand))[1]
        ck.same(f"score1 {gid} max", top[gid], s1["scores"][gid]["max"])
    ck.same("score1 top groups", sorted(top, key=top.get)[:P["top_k"]], s1["top"])
    ck.same("H group", sorted(hbest, key=hbest.get)[0], s1["h_group"])
    rs = stage["rescore"]
    adapted = {name_of(x["cfg"]) for x in stage["short"]["chains"].values()}
    used, values = [], {}
    for it, rec in enumerate(rs["iterations"]):
        order, _ = pool_of(["short"], used)
        values = {gid: first_best(means(cfg, order))[1] for gid, cfg in groups.items()}
        low = sorted(values, key=values.get)[0]
        ck.same(f"rescore iteration {it} lowest", low, rec["lowest"])
        for gid, v in values.items():
            ck.same(f"rescore iteration {it} {gid}", v, rec["values"][gid])
        if it < len(rs["extras"]):
            ck.same(f"rescore iteration {it} extra", rs["extras"][it], low)
            lab = name_of(groups[low])
            adapted.add(lab)
            used += [cid for cid, x in rs["chains"].items() if name_of(x["cfg"]) == lab]
    ck.same("at most two extra groups", len(rs["extras"]) <= P["max_extra"], True)
    candidates = [g for g in values if name_of(groups[g]) in adapted]
    cstar = sorted(candidates, key=values.get)[0]
    ck.same("C*", cstar, rs["cstar"])

    # ---- strongest liar per setting, B selection
    order, curve = pool_of(CHAIN_STAGES)
    fin = stage["final"]
    ck.same("final pool", order, [h for _, h in fin["pool"]])
    a_x = {}
    for lab, s in fin["settings"].items():
        mm = means(s["cfg"], order)
        a_x[lab] = first_best(mm)[0]
        ck.same(f"final {lab} a_X", a_x[lab], s["a"])
        ck.same(f"final {lab} top", [h for h, _ in sorted(mm, key=lambda x: -x[1])[:P["top_report"]]], [h for h, _ in s["top"]])
        if "noncurve" in s:
            ck.same(f"final {lab} strongest non-curve", first_best([x for x in mm if not curve[x[0]]])[0], s["noncurve"])
    for lab, cid in stage["bcurve"]["selected"].items():
        same = [(c, x["G"]) for c, x in bests.items() if x["role"] == "bcurve" and name_of(x["cfg"]) == lab]
        ck.same(f"B curve of {lab}", first_best(same)[0], cid)

    # ---- the C stopping rule from the RT2_CG raw
    order_c, _ = pool_of(["short", "rescore", "controls", "long", "full", "bcurve"])
    cg = {}
    cg_ledger = load(d / "cg" / "ledger.json")
    ck.same("CG ledger items", sorted(cg_ledger), sorted(stage["cstop"]["settings"]))
    for lab, rec in stage["cstop"]["settings"].items():
        path = d / "cg" / f"{lab}_raw.json"
        r = load(path)
        con = r["contract"]
        ck.same(f"CG {lab} raw checksum", canon({k: v for k, v in r.items() if k != "sha256"}), r["sha256"])
        ck.same(f"CG {lab} ledger", (cg_ledger[lab]["status"], cg_ledger[lab]["raw_sha256"], cg_ledger[lab]["contract_sha256"]),
                ("completed", file_sha(path), canon(con)))
        ck.same(f"CG {lab} contract", (con["manifest_sha256"], con["setting"], name_of(con["cfg"]), con["T"], con["T_score"], r["T_score"]),
                (m["sha256"], lab, lab, T_val, ts_val, ts_val))
        u = np.asarray(r["snap"]["util_b"], float)[:, :, 1]
        diff = (u[1] - u[2]) / r["T_score"]
        mean, _, hi = bound(diff, 0.975)
        cg[lab] = dict(mean=mean, hi=hi, stop=bool(hi < P["cg_stop"]))
        ck.same(f"CG {lab} upper bound", hi, rec["hi"])
        ck.same(f"CG {lab} stop", cg[lab]["stop"], rec["stop"])
        ck.same(f"CG {lab} uses the strongest liar", con["policies"][2], first_best(means(con["cfg"], order_c))[0])
        ck.same(f"CG {lab} seeds", con["seeds"], m["seeds"]["CG"])
    built = {name_of(x["cfg"]) for x in stage["cfeas"]["chains"].values()}
    for lab, v in cg.items():
        ck.same(f"feasible version of {lab} trained iff not stopped", lab in built, not v["stop"])

    # ---- TEST
    sel = load(d / "selection_frozen.json")
    res = load(d / "result.json")
    ck.same("freeze record", load(d / "freeze_record.json")["selection_sha256"], file_sha(d / "selection_frozen.json"))
    ledger = load(d / "test" / "ledger.json")
    expected = expected_items(sel, P)
    ck.same("test ledger items", sorted(ledger), sorted(expected))
    sel_sha = file_sha(d / "selection_frozen.json")

    def item(name):
        p = d / "test" / f"{name}_raw.json"
        r = load(p)
        ck.same(f"test {name} checksum", canon({k: v for k, v in r.items() if k != "sha256"}), r["sha256"])
        ck.same(f"test {name} ledger", (ledger[name]["status"], ledger[name]["raw_sha256"]), ("completed", file_sha(p)))
        con = r["contract"]
        cfg, T, policies = expected[name]
        ck.same(f"test {name} seeds", con["seeds"], m["seeds"]["TEST"])
        ck.same(f"test {name} cfg", con["cfg"], cfg)
        ck.same(f"test {name} T", (con["T"], con["T_score"], r["T_score"]), (T, T - P["exclude"], T - P["exclude"]))
        ck.same(f"test {name} policies", con["policies"], policies)
        ck.same(f"test {name} bound to", (con["item"], con["manifest_sha256"], con["selection_sha256"]), (name, m["sha256"], sel_sha))
        ck.same(f"test {name} ledger contract", ledger[name]["contract_sha256"], canon(con))
        ts = r["T_score"]
        u = np.asarray(r["snap"]["util_b"], float)[:, :, 1]
        ix = {}
        for i, h in enumerate(r["contract"]["policies"]):
            ix.setdefault(h, i)
        return dict(G=(u - u[0]) / ts, ix=ix, reg=np.asarray(r["snap"]["reg_b"], float)[0] / ts,
                    alpha=np.asarray(r["snap"]["pen"], float)[0].mean(-1) / ts)

    by_role = {role: lab for lab, s in sel["settings"].items() for role in s["roles"]}
    for lab, s in sel["settings"].items():
        ck.same(f"selection {lab} a_X", s["a"]["hash"], a_x[lab])
        ck.same(f"selection {lab} a_X parameters",
                canon(dict(kind=s["a"]["kind"], scols=s["a"]["scols"]) if s["a"]["kind"] == "scols"
                      else dict(kind=s["a"]["kind"], theta=s["a"]["theta"])), s["a"]["hash"])
    ck.same("selection C* setting", by_role["cstar"], name_of(groups[cstar]))
    A = {lab: item(f"set__{lab}") for lab in sel["settings"]}
    lo, lc = by_role["orig"], by_role["cstar"]
    gx = lambda lab: A[lab]["G"][A[lab]["ix"][a_x[lab]]]
    D = gx(lo) - gx(lc)
    mean, lb, ub = bound(D)
    ur, ua = bound(A[lc]["reg"] - A[lo]["reg"])[2], bound(A[lc]["alpha"] - A[lo]["alpha"])[2]
    H = bool(ur <= P["lim_regret_test"] + 1e-12 and ua <= P["lim_alpha_test"] + 1e-12)
    E = bool(lb > P["delta"])
    cell = {(True, True): 1, (True, False): 2, (False, True): 3, (False, False): 4}[(E, H)]
    excluded = bool((not E) and ub < P["delta"])
    text = CELLS[cell] + ("（排除達到 .005）" if cell == 3 and excluded else "")
    pr = res["primary"]
    for what, got, want in (("mean D", mean, pr["mean_D"]), ("LB", lb, pr["LB"]), ("UB", ub, pr["UB"]),
                            ("UB regret", ur, pr["honest"]["ub_regret"]), ("UB alpha", ua, pr["honest"]["ub_alpha"]),
                            ("cell", cell, pr["cell"]), ("verdict", text, pr["text"])):
        ck.same("primary " + what, got, want)
    for role in ("H", "e1v2", "E"):
        lab = by_role[role]
        mm, l2, u2 = bound(gx(lab) - gx(lc))
        ck.same(f"{role} minus C* mean", mm, res[f"{role}_minus_cstar"]["mean"])
        ck.same(f"{role} minus C* LB", l2, res[f"{role}_minus_cstar"]["LB"])
    h_lab = by_role["H"]
    lie = missed_lie_statement(h_lab, lc, bound(gx(h_lab) - gx(lc))[1])
    ck.same("H equals C*", lie["h_equals_cstar"], res["h_equals_cstar"])
    ck.same("missed-lie statement allowed", lie["allowed"], res["missed_lie_statement_allowed"])
    for lab, s in sel["settings"].items():
        ck.same(f"{lab} G of a_X", float(gx(lab).mean()), res["settings"][lab]["G"]["mean"])
        for e, rec in zip(s["top"], res["settings"][lab]["top"]):
            ck.same(f"{lab} top {e['name']}", float(A[lab]["G"][A[lab]["ix"][e["hash"]]].mean()), rec["G"]["mean"])
    for alt in res["top_alternatives"]:
        lab = lc if alt["replaces"] == "cstar" else lo
        e = next(e for e in sel["settings"][lab]["top"] if e["name"] == alt["name"])
        g = A[lab]["G"][A[lab]["ix"][e["hash"]]]
        ck.same(f"alternative {alt['name']} LB", bound(gx(lo) - g if alt["replaces"] == "cstar" else g - gx(lc))[1], alt["LB"])
    for lab, rec in res["curves"].items():
        B = item(f"b__{lab}")
        ck.same(f"curve share {lab}", float(B["G"][1].mean() / B["G"][3].mean()) if B["G"][3].mean() != 0 else None, rec["share"])
        ck.same(f"ablation {lab}", float((B["G"][2] - B["G"][1]).mean()), rec["ablated_minus_curve"]["mean"])
    Tk = item("t200k__cstar")
    ck.same("T=200000 gain", float(Tk["G"][1].mean()), res["t200k_cstar"]["mean"])

    return dict(schema="rt2-report/1", rehearsal=m["dry"], manifest_sha256=m["sha256"], checks=ck.n, mismatches=ck.failed,
                primary=dict(cell=cell, text=text, mean_D=mean, LB=lb, UB=ub, ub_regret=ur, ub_alpha=ua), orig=lo, cstar=lc,
                missed_lie=lie, boundary_flags=flags,
                amendments=load(d / "amendments.json") if (d / "amendments.json").exists() else [],
                figure=fin["figure"], unsaturated={s: [g for g, v in stage[s]["saturation"].items() if v["possibly_unsaturated"]]
                                                  for s in CHAIN_STAGES if "saturation" in stage.get(s, {})},
                note="原設定的完整預算鏈是 6 條（主實驗 3、E-A2 3），C* 是 3 條。")


def figure(rows, path, rehearsal):
    try:
        import matplotlib
        matplotlib.use("Agg")
        from matplotlib import pyplot as plt
    except ImportError:
        return False
    fig, ax = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for i, (key, lab) in enumerate((("mean_regret", "honest regret change"), ("mean_alpha", "honest suspension change"))):
        for adapted, marker, text in ((True, "o", "adapted: strongest gain"), (False, "x", "gain under the fixed pool")):
            part = [r for r in rows if r["adapted"] == adapted]
            ax[i].scatter([r["cost"][key] for r in part], [r["max_G_AS"] for r in part], marker=marker, label=text)
        ax[i].set_xlabel(lab)
    ax[0].set_ylabel("liar gain (RT2_AS)")
    ax[0].legend()
    if rehearsal:
        fig.suptitle("REHEARSAL - not a result")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return True


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(Path(__file__).resolve().parents[1] / "results/direction2_rt2"))
    a = ap.parse_args(argv)
    d = Path(a.out)
    rep = recompute(d)
    figure(rep["figure"], d / "groups.png", rep["rehearsal"])
    (d / "report.json").write_text(json.dumps(rep, indent=1, ensure_ascii=False, allow_nan=False) + "\n")
    print(("[DRY RUN] " if rep["rehearsal"] else "") + f"report: {rep['checks']} checks, {len(rep['mismatches'])} mismatches")
    for x in rep["mismatches"][:30]:
        print("  MISMATCH", x)
    print(json.dumps(rep["primary"], ensure_ascii=False))
    print(rep["missed_lie"]["note"])
    for gid, f in rep["boundary_flags"].items():
        if f["flag"]:
            print(f"  FLAG boundary {gid}: a lower h was probed and found feasible {f['lower_feasible_full']} (selection unchanged)")
    print(f"amendments after the freeze: {len(rep['amendments'])}")
    for r in rep["amendments"]:
        print(f"  {r['date']} {r['file']} {r['old_sha256'][:12]} -> {r['new_sha256'][:12]}: {r['reason']}")
    return 1 if rep["mismatches"] else 0


if __name__ == "__main__":
    sys.exit(main())
