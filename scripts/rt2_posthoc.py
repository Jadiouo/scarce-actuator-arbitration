#!/usr/bin/env python3
"""RT2 post-hoc numbers: independent recomputation of the verdict plus every post-hoc quantity of the RT2 write-up.

Run from anywhere:
  python3 scripts/rt2_posthoc.py                       write results/direction2_rt2/posthoc.json
  python3 scripts/rt2_posthoc.py --check               recompute and compare with the saved file; writes nothing
  python3 scripts/rt2_posthoc.py --verify-doc docs/direction2/results/rt2.md
                                                       compare the numbers printed in the document; writes nothing

Standard library and numpy only; imports nothing from this repository.  Everything is derived from the files under
results/direction2_rt2/.  None of the post-hoc quantities is registered, corrected for multiplicity, or part of the verdict.

Conventions
  G            (util_b[k,:,1] - util_b[0,:,1]) / T_score, per seed; policy 0 is the honest policy
  regret       reg_b[0] / T_score of the honest policy, per seed
  alpha        mean over the three agents of pen[0] / T_score of the honest policy, per seed (suspended share)
  suspended    pen[k,:,1] / T_score, per seed (the liar itself)
  t bounds     mean -/+ t(q, n-1) * sd(ddof=1) / sqrt(n); q=.95 one-sided 95%, q=.975 two-sided 95%

Exit status: 0 agreement; 1 a mismatch with result.json (or with the saved file / the document).
"""
import datetime
import json
import math
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
R = ROOT/'results/direction2_rt2'
OUT = R/'posthoc.json'
TOL = 1e-9
O, C = 'k0.5_h6.0_L2500.0', 'k0.1_h21.4_L5000.0'
E, V = 'k0.2_h12.0_L2500.0', 'k0.4663589529547838_h6.175461735115074_L2412.0'
ONE = 'one-sided 95% t bounds'
TWO = 'two-sided 95% t interval'


def J(p):
    return json.loads((R/p).read_text())


# ---------------------------------------------------------------- Student t quantile (no scipy)

def _betacf(a, b, x):
    tiny = 1e-300
    c, d = 1.0, 1.0 - (a+b)*x/(a+1)
    d = 1.0/(d if abs(d) > tiny else tiny)
    h = d
    for m in range(1, 1000):
        for num in (m*(b-m)*x/((a+2*m-1)*(a+2*m)), -(a+m)*(a+b+m)*x/((a+2*m)*(a+2*m+1))):
            d = 1.0 + num*d
            d = 1.0/(d if abs(d) > tiny else tiny)
            c = 1.0 + num/c
            c = c if abs(c) > tiny else tiny
            h *= d*c
        if abs(d*c - 1.0) < 1e-16:
            break
    return h


def _betai(a, b, x):
    if x <= 0 or x >= 1:
        return float(x >= 1)
    front = math.exp(math.lgamma(a+b) - math.lgamma(a) - math.lgamma(b) + a*math.log(x) + b*math.log1p(-x))
    if x < (a+1)/(a+b+2):
        return front*_betacf(a, b, x)/a
    return 1.0 - front*_betacf(b, a, 1-x)/b


def t_quantile(q, df):
    lo, hi = 0.0, 50.0
    for _ in range(100):
        mid = (lo+hi)/2
        if 1.0 - .5*_betai(df/2, .5, df/(df+mid*mid)) < q:
            lo = mid
        else:
            hi = mid
    return (lo+hi)/2


def bound(x, q):
    x = np.asarray(x, float)
    n, m = len(x), float(x.mean())
    h = t_quantile(q, n-1)*float(x.std(ddof=1))/math.sqrt(n)
    return dict(mean=m, lo=m-h, hi=m+h, n=n)


# ---------------------------------------------------------------- raw files

def load(path):
    raw = J(path)
    ts, snap = raw['T_score'], raw['snap']
    u = np.asarray(snap['util_b'], float)[:, :, 1]
    pen = np.asarray(snap['pen'], float)
    return dict(G=(u-u[0])/ts, names=raw['contract']['names'], seeds=raw['contract']['seeds'],
                regret=np.asarray(snap['reg_b'], float)[0]/ts, alpha=pen[0].mean(-1)/ts, susp=pen[:, :, 1]/ts)


def gain(d, name):
    return d['G'][d['names'].index(name)]


def seed_block(seeds):
    assert list(seeds) == list(range(seeds[0], seeds[-1]+1))
    return dict(first=seeds[0], last=seeds[-1], n=len(seeds))


def chain(cid):
    return J('chains/%s.json' % cid.replace('/', '__'))


def best_record(cid):
    return max(chain(cid)['records'], key=lambda r: (r['G_AS'], -r['gen']))


def embed_55_to_117(theta55):
    """25-2-1 weights written into the 27-4-1 layout (W1 27x4, b1 4, W2 4, b2 1), every new weight 0."""
    th = np.asarray(theta55, float)
    w1, b1, w2 = np.zeros((27, 4)), np.zeros(4), np.zeros(4)
    w1[:25, :2] = th[:50].reshape(25, 2)
    b1[:2], w2[:2] = th[50:52], th[52:54]
    return np.concatenate([w1.reshape(-1), b1, w2, th[54:55]])


# ---------------------------------------------------------------- build

def build():
    res, sel, rep, man = J('result.json'), J('selection_frozen.json'), J('report.json'), J('manifest.json')
    T = {l: load('test/set__%s_raw.json' % l) for l in (O, C, E, V)}
    B = {l: load('test/b__%s_raw.json' % l) for l in (O, C)}
    CG = {l: load('cg/%s_raw.json' % l) for l in (O, C)}
    a_name = {l: sel['settings'][l]['a']['name'] for l in T}
    a = {l: gain(T[l], a_name[l]) for l in T}
    Q, checks = {}, []

    def put(key, kind, value, definition, seeds=None, interval=None):
        assert key not in Q
        Q[key] = dict(kind=kind, value=value, definition=definition, seeds=seeds, interval=interval)

    def same(label, mine, saved):
        checks.append((label, abs(float(mine)-float(saved))))

    # (a) primary verdict, from test raw only
    d = a[O] - a[C]
    one = bound(d, .95)
    dreg, dal = T[C]['regret']-T[O]['regret'], T[C]['alpha']-T[O]['alpha']
    ur, ua = bound(dreg, .95), bound(dal, .95)
    p = res['primary']
    for label, mine, saved in (
            ('G_orig', a[O].mean(), res['settings'][O]['G']['mean']), ('G_cstar', a[C].mean(), res['settings'][C]['G']['mean']),
            ('delta_mean', one['mean'], p['mean_D']), ('delta_LB', one['lo'], p['LB']), ('delta_UB', one['hi'], p['UB']),
            ('dR_mean', ur['mean'], p['honest']['mean_regret']), ('dR_ub', ur['hi'], p['honest']['ub_regret']),
            ('dalpha_mean', ua['mean'], p['honest']['mean_alpha']), ('dalpha_ub', ua['hi'], p['honest']['ub_alpha'])):
        same(label, mine, saved)
    # registered 2x2 table (design section 5): reduction lower bound > delta; both honest-cost upper bounds within caps
    e_ok = one['lo'] > p['delta']
    h_ok = ur['hi'] <= .002 and ua['hi'] <= .01
    cell = {(True, True): 1, (True, False): 2, (False, True): 3, (False, False): 4}[(e_ok, h_ok)]
    same('cell', cell, p['cell'])
    for l in CG:
        m = bound(CG[l]['G'][1]-CG[l]['G'][2], .975)
        for k, kk in (('mean', 'mean'), ('lo', 'lo'), ('hi', 'hi')):
            same('cg.%s.%s' % (l, k), m[k], res['cg'][l][kk])
    put('primary.G_orig', 'recheck', float(a[O].mean()), 'mean G of a_orig at the original setting', 'RT2_TEST')
    put('primary.G_cstar', 'recheck', float(a[C].mean()), 'mean G of a_C* at C*', 'RT2_TEST')
    put('primary.delta', 'recheck', one, 'paired G_orig(a_orig) - G_C*(a_C*)', 'RT2_TEST', ONE)
    put('primary.dR', 'recheck', ur, 'honest regret, C* - original, paired', 'RT2_TEST', ONE)
    put('primary.dalpha', 'recheck', ua, 'honest suspended share, C* - original, paired', 'RT2_TEST', ONE)

    # (b) post hoc and inferred quantities
    put('delta_pct_of_orig_gain', 'post_hoc', 100*one['mean']/float(a[O].mean()), 'delta mean / G_orig mean, percent', 'RT2_TEST')
    for key, field, what in (('regret', 'regret', 'honest regret'), ('suspended', 'alpha', 'honest suspended share')):
        base, new = float(T[O][field].mean()), float(T[C][field].mean())
        put('honest.%s' % key, 'post_hoc', dict(orig=base, cstar=new, relative_increase_pct=100*(new-base)/base),
            '%s at the original setting and at C*; relative increase = difference / original, percent' % what, 'RT2_TEST')
    put('paired.orig_minus_e1v2', 'post_hoc', bound(a[O]-a[V], .95), 'paired G at original (a_orig) - G at E1 v2 setting (its a_X)',
        'RT2_TEST', ONE)
    for n, key in (('e1v2_C2_run0', 'e1v2_C2_run0'), ('ea1_fresh_run0', 'ea1_fresh_run0')):
        put('rank_reversal.%s_minus_a_orig' % key, 'post_hoc', dict(bound(gain(T[O], n)-a[O], .975), G=float(gain(T[O], n).mean())),
            'original setting: paired G of %s - G of a_orig; G = that liar\'s mean gain' % n, 'RT2_TEST', TWO)
    put('rank_reversal.E_explore_run0', 'post_hoc',
        dict(G=float(gain(T[E], 'explore_adapt_k02h12_run0').mean()), G_a_X=float(a[E].mean())),
        'E setting: mean G of explore_adapt_k02h12_run0 and of a_X', 'RT2_TEST')
    put('chain_settings', 'post_hoc', sorted({p_.name.split('__')[1] for p_ in (R/'chains').glob('*.json')}),
        'settings that have at least one training chain under chains/')

    # ablation
    for l, tag in ((O, 'orig'), (C, 'cstar')):
        b = B[l]
        assert b['names'][2] == 'ablated' and b['names'][1].startswith('bcurve/')
        curve, abl = float(b['G'][1].mean()), float(b['G'][2].mean())
        sc, sa = float(b['susp'][1].mean()), float(b['susp'][2].mean())
        put('ablation.%s' % tag, 'post_hoc',
            dict(gain_curve=curve, gain_ablated=abl, gain_change=abl-curve, suspended_curve=sc, suspended_ablated=sa,
                 suspended_change=sa-sc, suspended_curve_pct=100*sc, suspended_ablated_pct=100*sa),
            'best curve and its ablation (no under-reporting for u>.5): mean gain and the liar\'s suspended share', 'RT2_TEST')

    # C: direct version (RT2_CG)
    d_name = {l: CG[l]['names'][1] for l in CG}
    s_name = {l: CG[l]['names'][2] for l in CG}
    assert all(d_name[l].startswith('cdirect/') and s_name[l] == res['cg'][l]['strongest']['name'] for l in CG)
    assert CG[O]['seeds'] == CG[C]['seeds']
    for l, tag in ((O, 'orig'), (C, 'cstar')):
        put('cg.%s' % tag, 'post_hoc', dict(G_direct=float(CG[l]['G'][1].mean()), G_strongest=float(CG[l]['G'][2].mean()),
                                            direct=d_name[l], strongest=s_name[l]),
            'mean G of the direct-S liar and of the strongest liar at the time of the stopping rule', 'RT2_CG')
    put('cg.direct_cstar_minus_strongest_orig', 'post_hoc', bound(CG[C]['G'][1]-CG[O]['G'][2], .975),
        'paired G: direct version at C* - strongest (stopping-rule pool) at the original setting', 'RT2_CG', TWO)
    put('cg.direct_orig_minus_direct_cstar', 'post_hoc', bound(CG[O]['G'][1]-CG[C]['G'][1], .975),
        'paired G: direct version at the original setting - direct version at C*', 'RT2_CG', TWO)
    cdirect = J('stages/cdirect.json')['chains']
    put('as.direct_cstar', 'post_hoc', max(v['best_G_AS'] for k, v in cdirect.items() if C in k),
        'best direct-version chain at C*, G on the selection seeds', 'RT2_AS')
    put('as.strongest_orig', 'post_hoc', sel['settings'][O]['G_AS'], 'G of a_orig (strongest liar found, original setting)', 'RT2_AS')
    start = chain('cfeas/%s/learned' % O)['records'][0]['G_AS']
    put('as.a_orig_minus_e1v2_C2_run0', 'post_hoc', sel['settings'][O]['G_AS'] - start,
        'G of a_orig - G of e1v2_C2_run0 (the start point of its chain, = generation 0 record)', 'RT2_AS')

    # section 6: chains at C*
    short0, long_ = 'short/%s/run0' % C, 'long/%s/learned' % C
    feas = 'cfeas/%s/learned' % C
    full = ['full/%s/r%d' % (C, i) for i in range(3)]
    br = {k: best_record(k) for k in [short0, long_, feas] + full}
    assert J('stages/long.json')['starts'][C]['name'] == short0
    put('chains.cstar_best', 'post_hoc',
        {k: dict(best_G_AS=v['G_AS'], best_gen=v['gen'], T_train=chain(k)['budget']['T_train'], gens=len(chain(k)['curve']))
         for k, v in br.items()}, 'best validation record of the named C* chains', 'RT2_AS')
    put('chains.cstar_long_minus_short_run0_AS', 'post_hoc', br[long_]['G_AS']-br[short0]['G_AS'],
        'best G of the long chain - best G of short run0', 'RT2_AS')
    put('chains.cstar_full_best_AS', 'post_hoc', max(br[k]['G_AS'] for k in full), 'best of the 3 full-budget chains', 'RT2_AS')
    tst = dict(long=float(gain(T[C], long_).mean()), full_r2=float(gain(T[C], full[2]).mean()), short_run0=float(gain(T[C], short0).mean()))
    tst['long_minus_full_r2'] = tst['long'] - tst['full_r2']
    put('chains.cstar_test', 'post_hoc', tst, 'mean G of the C* chains that were in the top 5, and long - full r2', 'RT2_TEST')
    need = one['lo'] - p['delta']
    put('flip.needed', 'inference',
        dict(extra_gain=need, cstar_gain_needed=float(a[C].mean())+need, relative_increase_pct=100*need/float(a[C].mean())),
        'LB - delta; assumes unchanged original-side gain and unchanged sd of the paired differences', 'RT2_TEST')
    rec = chain(feas)['records']
    put('chains.cfeas_cstar_learned', 'post_hoc',
        dict(start_gen=rec[0]['gen'], start_G_AS=rec[0]['G_AS'], end_gen=rec[-1]['gen'], end_G_AS=rec[-1]['G_AS'],
             max_later_G_AS=max(r['G_AS'] for r in rec[1:]),
             n_later_points_above_start=sum(r['G_AS'] > rec[0]['G_AS'] for r in rec[1:])),
        'validation records of the C* feasible chain started from the long chain (T_train=20000)', 'RT2_AS')
    gens = {}
    for f in sorted((R/'chains').glob('*.json')):
        gens.setdefault(str(len(json.loads(f.read_text())['curve'])), []).append(f.stem.replace('__', '/'))
    put('chains.generations', 'post_hoc', dict(n_chains=sum(map(len, gens.values())), counts={k: len(v) for k, v in gens.items()},
                                               by_generations=gens), 'number of generations run by each chain')
    groups = {g['group']: g['max_G_AS'] for g in rep['figure']}
    low, cs = groups['k0.15_L5000.0'], groups['k0.1_L5000.0']
    put('groups.k0.15_L5000_below_cstar', 'post_hoc', dict(k015_L5000=low, cstar=cs, cstar_minus_k015=cs-low),
        'strongest G found per group in the final pool', 'RT2_AS')

    # tie between C* top 1 and top 2: how it was verified
    top = sel['settings'][C]['top']
    assert [e['name'] for e in top[:2]] == [long_, feas]
    lr = [r for r in chain(long_)['records'] if r['gen'] == br[long_]['gen']][0]
    emb = embed_55_to_117(lr['theta'])
    arrays = [gain(T[C], e['name']) for e in top]
    distinct = []
    for x in arrays:
        if not any(np.array_equal(x, y) for y in distinct):
            distinct.append(x)
    tie = dict(long_best_gen=lr['gen'],
               top1_theta_equals_long_record=bool(np.array_equal(np.asarray(top[0]['theta'], float), np.asarray(lr['theta'], float))),
               top2_theta_equals_embedded_top1=bool(np.array_equal(np.asarray(top[1]['theta'], float), emb)),
               cfeas_gen0_theta_equals_embedded_top1=bool(np.array_equal(np.asarray(rec[0]['theta'], float), emb)),
               n_params=[len(top[0]['theta']), len(top[1]['theta'])],
               hashes_differ=top[0]['hash'] != top[1]['hash'],
               test_per_seed_gains_identical=bool(np.array_equal(arrays[0], arrays[1])),
               distinct_in_top5_by_test_gains=len(distinct))
    put('tie.cstar_top1_top2', 'post_hoc', tie,
        'long-chain best 55 weights written into the 117-weight layout (new weights 0) compared exactly with top 2 and the '
        'cfeas generation-0 theta; per-seed test gains compared exactly', 'RT2_TEST')

    # test start time
    first = min(J('test/ledger.json').values(), key=lambda v: v['started_unix'])['started_unix']
    tz = datetime.timezone(datetime.timedelta(hours=8))
    put('test.first_item_started', 'post_hoc',
        dict(unix=first, local=datetime.datetime.fromtimestamp(first, tz).isoformat(timespec='seconds')),
        'earliest started_unix in test/ledger.json, shown at +08:00')

    seeds = dict(RT2_TEST=seed_block(T[O]['seeds']), RT2_CG=seed_block(CG[O]['seeds']),
                 RT2_AS=seed_block(man['seeds']['AS']))
    assert all(T[l]['seeds'] == T[O]['seeds'] for l in T) and all(B[l]['seeds'] == T[O]['seeds'] for l in B)
    bad = [dict(field=k, abs_diff=v) for k, v in checks if not v <= TOL]
    return dict(
        schema='rt2-posthoc/1',
        note='post hoc / inferred numbers are not registered, not corrected for multiplicity, not part of the verdict',
        interval_types=dict(one_sided=ONE + ' (lo and hi are each a one-sided bound)', two_sided=TWO),
        seeds=seeds,
        check_against_result_json=dict(n_compared=len(checks), tolerance=TOL, mismatches=bad),
        quantities=Q)


def dump(doc):
    return json.dumps(doc, sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False) + '\n'


# ---------------------------------------------------------------- document check

def num(x, digits=4, sign=False):
    """The document's number style: no leading zero, typographic minus."""
    s = '%.*f' % (digits, abs(x))
    if s.startswith('0.'):
        s = s[1:]
    neg = x < 0 and float(s) != 0
    return ('−' if neg else ('+' if sign else '')) + s


def interval(v, digits=4):
    return '[%s, %s]' % (num(v['lo'], digits), num(v['hi'], digits))


def expectations(doc):
    """(line anchor, expected token, key) for every post-hoc / inferred number printed in the document."""
    q = {k: v['value'] for k, v in doc['quantities'].items()}
    out = []

    def add(anchor, key, *tokens):
        out.extend((anchor, t, key) for t in tokens)

    add('白話說', 'delta_pct_of_orig_gain', '%.1f%%' % q['delta_pct_of_orig_gain'])
    cg_o, cg_c = q['cg.orig'], q['cg.cstar']
    vdd = q['cg.direct_orig_minus_direct_cstar']
    add('- 登記的判定只涵蓋看不到自己懷疑統計量', 'cg.*', num(cg_o['G_direct']), num(cg_c['G_direct']), num(cg_o['G_strongest']))
    add('- 登記的判定只涵蓋看不到自己懷疑統計量', 'cg.direct_orig_minus_direct_cstar', num(vdd['mean']), interval(vdd))
    for row, key, digits in (('| regret |', 'honest.regret', 4), ('| 停權比例 |', 'honest.suspended', 4)):
        v = q[key]
        add(row, key, num(v['orig']), num(v['cstar']), '約 %.0f%%' % v['relative_increase_pct'])
    add('- E1 v2 設定在 RT2 沒有做任何適應訓練', 'chain_settings', *(['κ=.15'] if any('k0.15_' in s for s in q['chain_settings']) else ['?']))
    v = q['paired.orig_minus_e1v2']
    add('| 原設定 − E1 v2 設定 |', 'paired.orig_minus_e1v2', num(v['mean'], 6), num(v['lo'], 6), num(v['hi'], 6))
    ab_o, ab_c = q['ablation.orig'], q['ablation.cstar']
    add('| 消融後得利', 'ablation.*.gain_ablated', num(ab_o['gain_ablated'], 6), num(ab_c['gain_ablated'], 6))
    add('| 消融後停權比例', 'ablation.*.suspended_ablated', num(ab_o['suspended_ablated'], 6), num(ab_c['suspended_ablated'], 6))
    add('- **C\\*：** 中段多報', 'ablation.cstar', '%.1f%%' % ab_c['suspended_curve_pct'],
        '%.1f%%' % ab_c['suspended_ablated_pct'], num(ab_c['gain_ablated']))
    add('- **原設定：** κ=.5', 'ablation.orig', '%.1f%%' % ab_o['suspended_curve_pct'],
        '%.1f%%' % ab_o['suspended_ablated_pct'], num(-ab_o['gain_change']))
    add('| 直接版得利（RT2_CG）', 'cg.*.G_direct', num(cg_o['G_direct'], 6), num(cg_c['G_direct'], 6))
    add('| 我們找到的最強說謊者得利（RT2_CG）', 'cg.*.G_strongest', num(cg_o['G_strongest'], 6), num(cg_c['G_strongest'], 6))
    v = q['cg.direct_cstar_minus_strongest_orig']
    add('- RT2_CG（事後）：直接版', 'cg.cstar', num(cg_c['G_direct']))
    add('- RT2_CG（事後）：直接版', 'cg.orig', num(cg_o['G_strongest']))
    add('- RT2_CG（事後）：直接版', 'cg.direct_cstar_minus_strongest_orig', num(v['mean']), interval(v))
    add('- RT2_AS（事後）：直接版', 'as.direct_cstar', num(q['as.direct_cstar']))
    add('- RT2_AS（事後）：直接版', 'as.strongest_orig', num(q['as.strongest_orig']))
    diff = num(q['as.a_orig_minus_e1v2_C2_run0'], 5)
    for anchor in ('- 原設定的比較對象是停止規則', '- **原設定：** 學習策略起點', '- 原設定的 a_原'):
        add(anchor, 'as.a_orig_minus_e1v2_C2_run0', diff)
    v = q['cg.direct_orig_minus_direct_cstar']
    add('- 兩邊都換成直接版時', 'cg.direct_orig_minus_direct_cstar', num(v['mean']), interval(v))
    cb = q['chains.cstar_best']
    add('- C\\* 側唯一的 T_train=40000', 'chains.cstar_best',
        num(cb['short/%s/run0' % C]['best_G_AS']), num(cb['long/%s/learned' % C]['best_G_AS']),
        '第 %d 代' % cb['short/%s/run0' % C]['best_gen'])
    add('- 所以多出的', 'chains.cstar_long_minus_short_run0_AS', num(q['chains.cstar_long_minus_short_run0_AS']))
    add('- RT2_AS 上，C\\* 自己的', 'chains.cstar_best', num(cb['short/%s/run0' % C]['best_G_AS']),
        num(cb['cfeas/%s/learned' % C]['best_G_AS']), '第 %d 代' % cb['cfeas/%s/learned' % C]['best_gen'])
    add('- RT2_AS 上，C\\* 自己的', 'chains.cstar_full_best_AS', num(q['chains.cstar_full_best_AS']))
    t = q['chains.cstar_test']
    add('- RT2_TEST 上（除前 5 名外只另測了 B 的曲線', 'chains.cstar_test', num(t['full_r2']), num(t['short_run0']), num(t['long']),
        num(t['long_minus_full_r2']))
    f = q['flip.needed']
    add('- **（推論）C\\* 側', 'flip.needed', num(f['extra_gain']), num(f['extra_gain'], 6), num(f['cstar_gain_needed']),
        '約 %.0f%%' % f['relative_increase_pct'])
    w = q['chains.cfeas_cstar_learned']
    add('- C 可行版本的鏈（多一個 S 估計特徵', 'chains.cfeas_cstar_learned', num(w['start_G_AS']), '%d 代' % w['end_gen'],
        num(w['end_G_AS']), '沒有任何驗證點超過起點' if w['n_later_points_above_start'] == 0 else '?')
    g = q['groups.k0.15_L5000_below_cstar']
    add('2. **最終池下', 'groups.k0.15_L5000_below_cstar', num(g['k015_L5000'], 6), num(g['cstar'], 6),
        num(g['cstar_minus_k015'], 6))
    r0, r1 = q['rank_reversal.e1v2_C2_run0_minus_a_orig'], q['rank_reversal.ea1_fresh_run0_minus_a_orig']
    add('- 原設定的 a_原', 'rank_reversal.*', num(r0['G'], 6), num(r1['G'], 6), num(r0['mean'], 6), interval(r0, 6),
        num(r1['mean'], 6), interval(r1, 6))
    add('- 原設定的 a_原', 'primary.G_orig', num(doc['quantities']['primary.G_orig']['value'], 6))
    x = q['rank_reversal.E_explore_run0']
    add('- E 設定在 RT2_TEST 上', 'rank_reversal.E_explore_run0', num(x['G'], 6), num(x['G_a_X'], 6))
    tie = q['tie.cstar_top1_top2']
    ok = all(tie[k] for k in ('top2_theta_equals_embedded_top1', 'cfeas_gen0_theta_equals_embedded_top1',
                              'test_per_seed_gains_identical', 'hashes_differ', 'top1_theta_equals_long_record'))
    add('- C\\* 前 5 名的第 1、2 名', 'tie.cstar_top1_top2', '逐位元相同' if ok else '?', '第 %d 代' % tie['long_best_gen'],
        '%d 個不同的說謊者' % tie['distinct_in_top5_by_test_gains'])
    add('10. **登記的判定只涵蓋', 'cg.*', num(cg_c['G_direct']), num(cg_o['G_direct']), num(cg_c['G_direct'] - cg_c['G_strongest']))
    add('10. **登記的判定只涵蓋', 'cg.direct_orig_minus_direct_cstar', num(vdd['mean']), interval(vdd))
    gens = q['chains.generations']['by_generations']
    add('| 選取階段 |', 'chains.generations', *['%s 代' % k for k in sorted(gens)])
    add('| 測試 |', 'test.first_item_started', q['test.first_item_started']['local'][11:16])
    add('4. 在 r=.5', 'cg.*', num(doc['quantities']['cg.orig']['value']['G_direct'] - cg_o['G_strongest']),
        num(cg_c['G_direct'] - cg_c['G_strongest']))
    add('4. 在 r=.5', 'cg.direct_orig_minus_direct_cstar', num(vdd['mean']), interval(vdd))
    add('6. 限制', 'cg.*', num(cg_c['G_direct'] - cg_c['G_strongest']), num(vdd['mean']))
    add('6. 限制', 'flip.needed', num(f['extra_gain']))
    return out


def verify_doc(path, doc):
    lines = Path(path).read_text().split('\n')
    exp, bad = expectations(doc), []
    for anchor, token, key in exp:
        hit = [s for s in lines if s.lstrip().startswith(anchor)]
        pat = r'(?<![\d.])' + re.escape(token) + r'(?!\d)'
        if len(hit) != 1 or not re.search(pat, hit[0]):
            bad.append((anchor, token, key, len(hit)))
    print('document check: %d numbers compared, %d mismatches' % (len(exp), len(bad)))
    for anchor, token, key, n in bad:
        print('  mismatch: line %r expected %s (%s; lines matched %d)' % (anchor, token, key, n))
    return 1 if bad else 0


def main(argv):
    doc = build()
    chk = doc['check_against_result_json']
    print('result.json check: %d compared, %d mismatches' % (chk['n_compared'], len(chk['mismatches'])))
    for m in chk['mismatches']:
        print('  mismatch:', m)
    status = 1 if chk['mismatches'] else 0
    if argv[:1] == ['--verify-doc'] and len(argv) == 2:
        return status | verify_doc(argv[1], doc)
    if argv == ['--check']:
        same = OUT.exists() and OUT.read_text() == dump(doc)
        print('posthoc.json:', 'identical' if same else 'DIFFERS')
        return status | (0 if same else 1)
    if argv:
        print(__doc__)
        return 2
    OUT.write_text(dump(doc))
    print('wrote %s (%d quantities)' % (OUT.relative_to(ROOT), len(doc['quantities'])))
    return status


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
