#!/usr/bin/env python3
"""E-A2 independent recomputation (read-only on results/; writes only results/direction2/ea2/posthoc.json).

Run from the repository root:   python3 scripts/ea2_recheck.py              (all six test evaluations and secondary.json)
                                python3 scripts/ea2_recheck.py --partial    (whatever exists; prints only, writes nothing)

It imports nothing from this repository's scripts/ or arbitration/ packages.  Numbers are derived from the raw files under
results/direction2/{ea2,ea1,e1v2}.  G = (util_b[k,:,1] - util_b[0,:,1]) / T_score (policy 0 is the honest policy).
One-sided 95% bounds: mean -/+ t(0.95,n-1)*sd(ddof=1)/sqrt(n).

Exit status: 0 all compared numbers agree; 1 a mismatch; 2 pending (without --partial, some secondary input is missing).

Sections of posthoc.json
  check       registered numbers (result.json, plus.json, secondary.json, selection files, drift) recomputed and compared
  post_hoc    numbers cited in docs/direction2/results/ea2.md that are NOT in the registered files.  Post hoc,
              uncorrected for multiplicity, never part of the registered decision.
"""
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import scipy
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
D2 = ROOT/'results/direction2'
EA, EA1, E1 = D2/'ea2', D2/'ea1', D2/'e1v2'
OUT = EA/'posthoc.json'
EPS, DELTA = .001, .005
TEST_SEEDS = list(range(92_400_000, 92_402_048))
SEL_SEEDS = list(range(92_100_000, 92_100_128))
EVALS = ('main_orig', 'plus_orig', 'plus_C2', 'aux_C2', 'sec_orig', 'sec_C2')
PENDING_EVALS = ('aux_C2', 'sec_orig', 'sec_C2')
TOL = 1e-12          # floats not bitwise equal (scipy/numpy version differences) must still agree to this
SKIP_LEAVES = ('schema', 'note', 'text', 'scale_note', 'subject', 'raw')   # prose and file references, not recomputed


def rd(p):
    return json.loads(Path(p).read_text())


def fsha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def theta_id(theta):
    x = np.asarray(theta, float).tolist()
    return hashlib.sha256(json.dumps(x, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def gains(raw):
    u = np.asarray(raw['snap']['util_b'], float)[:, :, 1]
    return (u[1:]-u[0])/raw['T_score']


def honest(raw):
    ts = raw['T_score']
    return np.asarray(raw['snap']['reg_b'], float)[0]/ts, np.asarray(raw['snap']['pen'], float)[0].mean(-1)/ts


def iv(x):
    x = np.asarray(x, float)
    n, m = len(x), float(x.mean())
    h = float(stats.t.ppf(.95, n-1))*float(x.std(ddof=1))/math.sqrt(n)
    return dict(mean=m, LB=m-h, UB=m+h, n=n)


def argmax_first(v):
    assert all(math.isfinite(x) for x in v)
    return max(range(len(v)), key=lambda i: (v[i], -i))


def row_main(lb, ub):
    hit = [r for r, c in (('R1', lb > EPS), ('R2', ub < EPS and lb > 0), ('R3', ub < EPS and lb <= 0), ('R4', ub >= EPS and lb <= EPS)) if c]
    assert len(hit) == 1
    return hit[0]


def row_arm(rows, lb, ub):
    """rows = the four row names (LB>eps, small gain, not found stronger, straddles) of the A+ or A++ group."""
    hit = [r for r, c in zip(rows, (lb > EPS, ub < EPS and lb > 0, ub < EPS and lb <= 0, ub >= EPS and lb <= EPS)) if c]
    assert len(hit) == 1
    return hit[0]


def saturation(traj, val_every):
    gmax = traj[-1][0]
    prev = [v for g, v in traj if g <= gmax-2*val_every]
    last = [v for g, v in traj if gmax-2*val_every < g <= gmax]
    gain = round(max(last)-max(prev), 12)
    return dict(gmax=gmax, prev_best=max(prev), last_best=max(last), gain=gain, saturated=bool(gain < .001))


def curve_stats(curve):
    f = np.asarray([c['f_mean'] for c in curve], float)
    blocks = []
    for i in range(0, len(f), 52):
        x = f[i:i+52]
        blocks.append(dict(gens=[i+1, i+len(x)], mean=float(x.mean()), sem=float(x.std(ddof=1)/math.sqrt(len(x))) if len(x) > 1 else None))
    k = min(100, len(f))
    return dict(blocks=blocks, last_slope_per_gen=float(stats.linregress(np.arange(k), f[-k:]).slope), last_n=k)


class Compare:
    """Walk `mine` and compare each leaf with `saved`; remember which saved leaves were never recomputed."""

    def __init__(self):
        self.n = 0
        self.not_bitwise = []
        self.bad = []
        self.max_abs = 0.0
        self.uncovered = []

    def __call__(self, tag, saved, mine):
        if isinstance(mine, dict):
            if not isinstance(saved, dict):
                self.bad.append(tag+': not a dict')
                return
            for k in saved:
                if k not in mine and k not in SKIP_LEAVES:
                    self.uncovered.append(f'{tag}.{k}')
            for k, v in mine.items():
                if k not in saved:
                    self.bad.append(f'{tag}.{k}: missing in saved file')
                else:
                    self(f'{tag}.{k}', saved[k], v)
        elif isinstance(mine, (list, tuple)):
            if not isinstance(saved, list) or len(saved) != len(mine):
                self.bad.append(tag+': list length differs')
                return
            for i, v in enumerate(mine):
                self(f'{tag}[{i}]', saved[i], v)
        else:
            self.n += 1
            if isinstance(mine, float) and isinstance(saved, (int, float)) and not isinstance(saved, bool):
                d = abs(saved-mine)
                self.max_abs = max(self.max_abs, d)
                if saved != mine:
                    self.not_bitwise.append(tag)
                if not d <= TOL:
                    self.bad.append(f'{tag}: saved {saved!r} recomputed {mine!r}')
            elif saved != mine or type(saved) is not type(mine):
                self.bad.append(f'{tag}: saved {saved!r} recomputed {mine!r}')

    def true(self, tag, cond):
        self.n += 1
        if not cond:
            self.bad.append(tag+': failed')


def main(argv):
    if argv not in ([], ['--partial']):
        print('usage: ea2_recheck.py [--partial]')
        return 1
    partial = bool(argv)
    have = [n for n in EVALS if (EA/'test'/f'{n}_raw.json').exists()]
    missing = [f'test/{n}_raw.json' for n in EVALS if n not in have]
    if not (EA/'secondary.json').exists():
        missing.append('secondary.json')
    if missing and not partial:
        print('pending: missing '+', '.join(missing)+' (nothing written; use --partial to check what exists)')
        return 2
    if any(n not in have for n in EVALS if n not in PENDING_EVALS):
        print('pending: missing the primary or re-adaptation raw files')
        return 2

    c = Compare()
    res, plus = rd(EA/'result.json'), rd(EA/'plus.json')
    sel, selp, man = rd(EA/'selection_frozen.json'), rd(EA/'selection_plus_frozen.json'), rd(EA/'manifest.json')
    raw = {n: rd(EA/'test'/f'{n}_raw.json') for n in have}
    led = rd(EA/'test/ledger.json')
    e1res, e1sel = rd(E1/'result.json'), rd(E1/'selection_frozen.json')
    e1o, e1c = rd(E1/'test/orig_main_raw.json'), rd(E1/'test/cand_main_raw.json')

    # ------------------------------------------------------------- integrity
    for grp in ('input_sha256', 'protected_sha256', 'e1v2_refs_sha256', 'ea1_refs_sha256'):
        changed = [q for q, h in man[grp].items() if not (ROOT/q).exists() or fsha(ROOT/q) != h]
        c.true(f'files unchanged since the manifest ({grp}: {changed[:3]})', not changed)
    c.true('design file matches manifest', fsha(ROOT/'docs/direction2/design/e-a2.md') == man['design_sha256'])
    fsel, fplus, ffreeze = fsha(EA/'selection_frozen.json'), fsha(EA/'selection_plus_frozen.json'), fsha(EA/'freeze_record.json')
    c('freeze_record', rd(EA/'freeze_record.json')['selection_frozen_sha256'], fsel)
    star, afo = sel['astar']['theta'], sel['A_fresh_orig']['theta']
    ap, app, e1a = selp['A_plus']['theta'], selp['A_plusplus']['theta'], sel['ea1_A_fresh']['theta']
    pool = [e['theta'] for e in sel['pool']]
    spec = dict(main_orig=('orig', [star, afo]), plus_orig=('orig', [star, afo, ap, app]), plus_C2=('C2', [star, ap, app, e1a]),
                aux_C2=('C2', [star, afo, e1a]), sec_orig=('orig', pool), sec_C2=('C2', pool))
    cfg = dict(orig=man['params']['base_cfg'], C2=man['params']['c2_cfg'])
    for n in have:
        which, th = spec[n]
        con = raw[n]['contract']
        c.true(f'{n}: ledger completed and raw file hash', led[n]['status'] == 'completed' and led[n]['raw_sha256'] == fsha(EA/'test'/f'{n}_raw.json'))
        c.true(f'{n}: contract (manifest, freeze, seeds, setting, T_score, policies)',
               con['manifest_sha256'] == man['sha256'] and con['freeze_record_sha256'] == ffreeze and con['seeds'] == TEST_SEEDS and con['cfg'] == cfg[which]
               and raw[n]['T_score'] == 95000 and con['theta_sha256'] == [theta_id(t) for t in th] and len(raw[n]['snap']['util_b']) == len(th)+1)
        if n.startswith('plus_'):
            c(f'{n}.plus_frozen_sha256', con['plus_frozen_sha256'], fplus)
    g = {n: gains(raw[n]) for n in have}
    other = set(e1o['contract']['seeds']) | set(rd(EA1/'test/main_orig_raw.json')['contract']['seeds'])
    c.true('EA2_TEST disjoint from the E1 v2 and E-A1 test seeds', not other & set(TEST_SEEDS))
    tc = rd(EA/'testcheck.json')
    c.true('testcheck passed for all six policy lists', tc['passed'] and [x['name'] for x in tc['checks']] == list(EVALS) and all(x['identical'] for x in tc['checks']))

    # ------------------------------------------------------------- selection (frozen before test)
    chains = [rd(EA/f'chains/run{r}.json') for r in range(3)]
    pchain = rd(EA/'chains/plus.json')
    best = [x['records'][argmax_first([r['G_SEL'] for r in x['records']])] for x in chains]
    for r, b in enumerate(best):
        c(f'selection.chains[{r}]', sel['chains'][r], dict(run=r, gen=b['gen'], G_SEL_chain=b['G_SEL'], theta=b['theta'], theta_sha256=theta_id(b['theta']), name=f'ea2_fresh_run{r}'))
    ree = rd(EA/sel['reeval_orig']['raw'])
    c.true('re-evaluation raw uses EA2_SEL', ree['contract']['seeds'] == SEL_SEEDS and ree['contract']['cfg'] == cfg['orig'])
    gr = gains(ree)
    G_re = [float(v) for v in gr.mean(1)]
    c('selection.reeval_orig.G', sel['reeval_orig']['G'], G_re)
    k = argmax_first(G_re[1:])
    c.true('A_fresh_orig is the first max of the three re-evaluated chains', sel['A_fresh_orig']['theta'] == best[k]['theta'] and sel['A_fresh_orig']['index'] == k)
    names = [e['name'] for e in sel['pool']]
    c.true('pool: 15 distinct parameter vectors with matching hashes',
           len(names) == 15 and len({theta_id(t) for t in pool}) == 15 and [theta_id(t) for t in pool] == [e['theta_sha256'] for e in sel['pool']])
    astar_name = sel['astar']['name']
    prime = {}
    for label, key in (('orig', 'A_O_prime'), ('C2', 'A_C2_prime')):
        r = rd(EA/sel['descriptive_SEL'][label]['raw'])
        G = [float(v) for v in gains(r).mean(1)]
        c(f'selection.descriptive_SEL.{label}.G', sel['descriptive_SEL'][label]['G'], G)
        tied = [i for i, v in enumerate(G) if v == max(G)]
        j = names.index(astar_name) if names.index(astar_name) in tied else tied[0]
        prime[key] = names[j]
        c(f'selection.{key}', sel[key], dict(name=names[j], index=j, G_SEL=G[j]))
    recs = pchain['records']
    i = argmax_first([r['G_SEL'] for r in recs])
    late = [n for n, r in enumerate(recs) if r['gen'] >= man['params']['plus']['pp_min_gen']]
    j = late[argmax_first([recs[n]['G_SEL'] for n in late])]
    for key, n in (('A_plus', i), ('A_plusplus', j)):
        c(f'selection_plus.{key}', selp[key], dict(gen=recs[n]['gen'], G_SEL=recs[n]['G_SEL'], theta=recs[n]['theta'], theta_sha256=theta_id(recs[n]['theta'])))
    c('selection_plus.collapsed', selp['collapsed'], recs[i]['gen'] == 0)

    # ------------------------------------------------------------- E1 v2 D from its raw files
    d_e1 = iv(gains(e1o)[0]-gains(e1c)[0])
    e1D = {k_: d_e1[k_] for k_ in ('mean', 'LB', 'UB')}
    for a, b in (('mean_D', 'mean'), ('LB', 'LB'), ('UB_D', 'UB')):
        c(f'e1v2.result.{a}', e1res[a], e1D[b])

    # ------------------------------------------------------------- primary result
    mg = g['main_orig']
    delta = mg[1]-mg[0]
    p = iv(delta)
    if p['LB'] > EPS:
        cat, sub, label = 'stronger', None, '更強'
    elif p['UB'] < EPS:
        sub = 'weaker' if p['UB'] < 0 else 'small_gain' if p['LB'] > 0 else 'flat'
        cat, label = 'not_stronger', dict(weaker='更弱', small_gain='小幅提升（排除高出 ε 以上）', flat='持平')[sub]
    else:
        cat, sub, label = 'insufficient', None, '證據不足以判定'
    c('result', res, dict(category=cat, sub=sub, label=label, n=p['n'], mean_delta=p['mean'], LB=p['LB'], UB=p['UB'], eps=EPS,
                          G_orig_astar=float(mg[0].mean()), G_orig_A_fresh_orig=float(mg[1].mean()), A_fresh_orig=f'ea2_fresh_run{k}', A_fresh_orig_gen=best[k]['gen'],
                          consequence_row=row_main(p['LB'], p['UB']), e1v2_D=e1D, ub_over_e1v2_D=p['UB']/e1D['mean'],
                          manifest_sha256=man['sha256'], selection_frozen_sha256=fsel))

    # ------------------------------------------------------------- re-adaptation arm
    po, pc = g['plus_orig'], g['plus_C2']
    gen, gen_pp = recs[i]['gen'], recs[j]['gen']
    dp_, dpp = iv(po[2]-po[0]), iv(po[3]-po[0])
    row_p = 'R8' if gen == 0 else row_arm(('R9', 'R10', 'R11', 'R12'), dp_['LB'], dp_['UB'])
    row_pp = 'R13' if gen > 0 else row_arm(('R14', 'R15', 'R16', 'R17'), dpp['LB'], dpp['UB'])
    cols = dict(a_star=pc[0], A_plus=pc[1], A_plusplus=pc[2], ea1_A_fresh=pc[3])
    c('plus', plus, dict(
        manifest_sha256=man['sha256'], plus_frozen_sha256=fplus, collapsed=gen == 0, gen_plus=gen, gen_plusplus=gen_pp,
        delta_plus=dict(dp_, row=row_p, gen=gen, collapsed=gen == 0), delta_plusplus=dict(dpp, row=row_pp, gen=gen_pp),
        delta_plus_minus_delta=iv(po[2]-po[1]),
        G_orig=dict(a_star=float(po[0].mean()), A_fresh_orig=float(po[1].mean()), A_plus=float(po[2].mean()), A_plusplus=float(po[3].mean())),
        cross_setting={f'{r}|{n}': iv(x-y) for r, x in (('A_plus', po[2]), ('A_plusplus', po[3])) for n, y in cols.items()}))

    # ------------------------------------------------------------- batch independence: same policy, same setting -> same per-seed G
    seen, bad = {}, []
    for n in have:
        which, th = spec[n]
        for t, row in zip(th, g[n]):
            key = (which, theta_id(t))
            if key not in seen:
                seen[key] = (n, row)
            elif row.tobytes() != seen[key][1].tobytes():
                bad.append(f'{which}:{key[1][:12]}:{seen[key][0]}!={n}')
    c.true(f'batch independence across {have} ({bad})', not bad)
    for part in ('plus', 'rest'):
        f = EA/f'batch_independence_{part}.json'
        if f.exists():
            c(f'batch_independence_{part}.mismatches', rd(f)['mismatches'], [])

    # ------------------------------------------------------------- machine drift (descriptive)
    drift, mine_drift = rd(EA/'drift.json'), {}
    for label in ('orig', 'C2'):
        new = rd(EA/drift[label]['raw'])
        old = rd(E1/e1sel['transfer_matrix_AS'][label]['raw'])
        gn, go = gains(new)[0], gains(old)[e1sel['attackers'].index('orig_adapt0')]
        mine_drift[label] = dict(G_new=float(gn.mean()), mean_diff=float((gn-go).mean()), max_abs_per_seed=float(np.abs(gn-go).max()),
                                 n_bitwise_identical=int(sum(x.tobytes() == y.tobytes() for x, y in zip(gn, go))), n=len(gn))
        c(f'drift.{label}', drift[label], dict(mine_drift[label], G_e1v2_AS=float(go.mean())))

    # ------------------------------------------------------------- secondary (needs aux_C2, sec_orig, sec_C2)
    mine_sec = None
    if all(n in have for n in PENDING_EVALS):
        so, sc, ac = g['sec_orig'], g['sec_C2'], g['aux_C2']
        ix = {n: n_ for n_, n in enumerate(names)}
        S = ix[astar_name]
        dpool = iv(so[ix[prime['A_O_prime']]]-sc[ix[prime['A_C2_prime']]])
        row_d = [r for r, cond in (('R5', dpool['LB'] > DELTA), ('R6', dpool['UB'] < DELTA), ('R7', dpool['LB'] <= DELTA <= dpool['UB'])) if cond]
        assert len(row_d) == 1
        cells = {f'{r}|{n}': iv(mg[ri]-ac[ci]) for ri, r in enumerate(('a_star', 'A_fresh_orig')) for ci, n in ((0, 'a_star'), (2, 'ea1_A_fresh'))}
        d_ea1 = iv(gains(rd(EA1/'test/main_orig_raw.json'))[0]-gains(rd(EA1/'test/main_C2_raw.json'))[0])
        frozen = [n for n in names if n.startswith('frozen_run')]
        chain_names = [f'ea2_fresh_run{r}' for r in range(3)]
        (rc, acs), (ro, ao) = honest(raw['sec_C2']), honest(raw['sec_orig'])
        summ = []
        for r, x in enumerate(chains):
            traj = [[y['gen'], y['G_SEL']] for y in x['records']]
            summ.append(dict(run=r, trajectory=traj, best_gen=best[r]['gen'], saturation=saturation(traj, man['params']['attacker']['val_every']),
                             curve_gens=len(x['curve']), curve=curve_stats(x['curve'])))
        traj = [[y['gen'], y['G_SEL']] for y in recs]
        mine_sec = dict(
            manifest_sha256=man['sha256'], selection_frozen_sha256=fsel,
            D_pool=dict(dpool, row=row_d[0], delta=DELTA, **prime),
            two_by_two=dict(cells=cells), D_sym=cells['A_fresh_orig|ea1_A_fresh'],
            D_new=dict(cells['a_star|a_star'], cross_machine_reference_only=True, e1v2_D=e1D, ea1_D_new={k_: d_ea1[k_] for k_ in ('mean', 'LB', 'UB')}),
            chains_vs_astar_orig={n: iv(so[ix[n]]-so[S]) for n in chain_names},
            new_vs_old_orig={a: {f: iv(so[ix[a]]-so[ix[f]]) for f in frozen} for a in chain_names},
            ea1_checkpoints_vs_astar_orig={n: iv(so[ix[n]]-so[S]) for n in names if n.startswith('ea1_fresh_run')},
            by_entry={n: dict(G_orig=iv(so[j_]), G_C2=iv(sc[j_]), diff_mean=float((so[j_]-sc[j_]).mean()), aliases=sel['pool'][j_]['aliases']) for n, j_ in ix.items()},
            honest_service=dict(delta_regret=iv(rc-ro), delta_alpha=iv(acs-ao)),
            chain_summaries=dict(chains=summ, plus=dict(trajectory=traj, selected_gen=recs[i]['gen'], saturation=saturation(traj, man['params']['plus']['val_every']),
                                                        curve_gens=len(pchain['curve']), curve=curve_stats(pchain['curve']))),
            drift={lab: dict(mine_drift[lab], raw=drift[lab]['raw'], G_e1v2_AS=e1sel['G_AS_astar'][lab]) for lab in ('orig', 'C2')})
        mine_sec['new_vs_old_orig']['A_fresh_orig'] = {f: iv(so[ix[f'ea2_fresh_run{k}']]-so[ix[f]]) for f in frozen}
        if (EA/'secondary.json').exists():
            c('secondary', rd(EA/'secondary.json'), mine_sec)

    # ------------------------------------------------------------- post hoc (only what the results document cites)
    sel_d = gr[1+k]-gr[0]          # rows of the re-evaluation: a*, chain0, chain1, chain2
    ph = dict(
        A_fresh_orig_minus_astar_on_EA2_SEL=dict(iv(sel_d), note='the same 128 seeds that selected A_fresh_orig; optimistic for A_fresh_orig'),
        SEL_to_TEST_level_shift=dict(a_star=float(mg[0].mean())-G_re[0], A_fresh_orig=float(mg[1].mean())-G_re[1+k]))
    if mine_sec is not None:
        ph['ea2_minus_ea1_checkpoints_orig'] = {f'ea2_fresh_run{i}': {f'ea1_fresh_run{j}': iv(so[ix[f'ea2_fresh_run{i}']]-so[ix[f'ea1_fresh_run{j}']])
                                                                     for j in range(3)} for i in range(3)}
        ph['C2_side_vs_astar'] = {e: iv(sc[ix[e]]-sc[ix['orig_adapt0']]) for e in ('C2_adapt0', 'ea2_fresh_run2')}
    primary = dict(p, SD=float(delta.std(ddof=1)), SE=float(delta.std(ddof=1)/math.sqrt(len(delta))), t=float(stats.t.ppf(.95, len(delta)-1)))

    check = dict(n_compared=c.n, n_not_bitwise=len(c.not_bitwise), not_bitwise_fields=c.not_bitwise, max_abs_diff=c.max_abs, tolerance=TOL,
                 mismatches=c.bad, saved_fields_not_recomputed=c.uncovered, primary=primary, evaluations=have, secondary_checked=mine_sec is not None and not missing)

    print(f'numpy {np.__version__} scipy {scipy.__version__}')
    print(f"primary: mean {p['mean']:.6f} LB {p['LB']:.6f} UB {p['UB']:.6f} SD {primary['SD']:.6f} SE {primary['SE']:.6f} t {primary['t']:.6f} "
          f"-> {cat}:{sub} (saved {res['category']}:{res['sub']})")
    print(f'evaluations checked: {have}')
    print(f'compared {c.n}, not bitwise {len(c.not_bitwise)}, max abs diff {c.max_abs:.3g}, mismatches {len(c.bad)}')
    for x in c.bad:
        print('  MISMATCH', x)
    print('saved fields not recomputed:', c.uncovered or 'none')
    if partial:
        s = ph['A_fresh_orig_minus_astar_on_EA2_SEL']
        print(f"post hoc, A_fresh_orig - a* on EA2_SEL: {s['mean']:.6f} [{s['LB']:.6f}, {s['UB']:.6f}]")
        print('partial: nothing written'+('' if not missing else '; pending: '+', '.join(missing)))
        return 1 if c.bad else 0
    out = dict(schema='ea2-posthoc/1', note=('read-only recomputation from raw; "check" compares registered numbers, "post_hoc" numbers are not '
                                            'registered, not corrected for multiplicity, not part of the decision'),
               env=dict(numpy=np.__version__, scipy=scipy.__version__), check=check, post_hoc=ph)
    OUT.write_text(json.dumps(out, indent=1, sort_keys=True, ensure_ascii=False)+'\n')
    print('wrote', OUT.relative_to(ROOT))
    return 1 if c.bad else 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
