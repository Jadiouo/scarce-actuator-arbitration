#!/usr/bin/env python3
"""RT2 "list reading": how far the hand-written list understates what a liar can gain, before and after re-tuning.

Run from anywhere:
  python3 scripts/rt2_list_reading.py            write results/direction2_rt2_posthoc/list_reading.json
  python3 scripts/rt2_list_reading.py --check    recompute and compare with the saved file; writes nothing

Standard library and numpy only; imports nothing from this repository and runs no simulation.  Everything is derived
from the files under results/direction2_rt2/.

Conventions
  G          (u1 of the liar - u1 of the honest policy) / T_score, per seed, paired (as rt2.Store.gains)
  intervals  two-sided 95% Student t over seeds (selection seeds: n=256, 255 degrees of freedom)
  ratios     ratio of the two means; percentile bootstrap over seeds with the chosen entries held fixed, so the
             interval does NOT account for the uncertainty of having picked the entries
  status     registered     enters the registered verdict of docs/direction2/design/rt2.md
             pre_specified  the quantity or the pick is written in that design but is not part of the verdict
             post_hoc       defined after the results were seen

Every entry carries source (files relative to results/direction2_rt2/, and fields), status and the seed block.
Exit status: 0; 1 if --check finds a mismatch.
"""
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
R = ROOT/'results/direction2_rt2'
OUT = ROOT/'results/direction2_rt2_posthoc/list_reading.json'
O, C = 'k0.5_h6.0_L2500.0', 'k0.1_h21.4_L5000.0'
SETTINGS = (('orig', O, dict(p=.1, tol=6.0, kref=.5, L=2500.0)), ('tuned', C, dict(p=.1, tol=21.4, kref=.1, L=5000.0)))
T_VAL, T_SCORE = 100000, 95000
BOOT_N, BOOT_SEED = 10000, 0
TOL = 1e-12
AS, TEST = 'RT2_AS', 'RT2_TEST'


def J(p):
    return json.loads((R/p).read_text())


# ---------------------------------------------------------------- Student t quantile (no scipy, as rt2_posthoc.py)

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


def interval(x):
    """Mean and two-sided 95% t interval of per-seed values."""
    x = np.asarray(x, float)
    n, m = len(x), float(x.mean())
    h = t_quantile(.975, n-1)*float(x.std(ddof=1))/math.sqrt(n)
    return dict(mean=m, lo=m-h, hi=m+h, n=n)


# ---------------------------------------------------------------- selection-seed evaluations

def evaluations(man, cfg):
    """All selection-seed evaluations at one setting -> (per-seed gain by hash, name by hash, file by hash, honest file)."""
    u1, name, file = {}, {}, {}
    for p in sorted((R/'evals').glob('*/*.json')):
        d = json.loads(p.read_text())
        c = d['contract']
        if c['cfg'] != cfg or c['block'] != 'AS' or c['T'] != T_VAL:
            continue
        assert c['manifest_sha256'] == man['sha256'] and c['seeds'] == man['seeds']['AS'] and c['T_score'] == T_SCORE
        for i, h in enumerate(c['policies']):
            x = np.asarray(d['u1'][i], float)
            assert h not in u1 or np.array_equal(u1[h], x)
            u1[h], name[h], file[h] = x, c['names'][i], str(p.relative_to(R))
    honest = [h for h in u1 if name[h] == 'honest']
    assert len(honest) == 1
    h0 = honest[0]
    gain = {h: (x - u1[h0])/T_SCORE for h, x in u1.items() if h != h0}
    return gain, name, file, file[h0]


# ---------------------------------------------------------------- build

def build():
    man, fin, s1 = J('manifest.json'), J('stages/final.json'), J('stages/score1.json')
    rep, res = J('report.json'), J('result.json')
    assert len(man['seeds']['AS']) == 256 and man['params']['T_val'] - man['params']['exclude'] == T_SCORE
    pool = {e['hash']: e for e in man['pool']}
    final_name = {h: n for n, h in fin['pool']}
    groups = dict(
        list_hw36=[h for h, e in pool.items() if 'hw36' in e['tags']],
        scan_no_underreport=[h for h, e in pool.items() if e['name'].startswith('scan|') and e['name'].endswith('|e=0.0')],
        scan_all=[h for h, e in pool.items() if e['name'].startswith('scan|')],
        initial_pool=list(pool))
    assert [len(v) for v in groups.values()] == [36, 40, 160, 217]
    hw2 = [h for h, e in pool.items() if 'hw2star' in e['tags']]
    assert len(hw2) == 1

    ev = {tag: evaluations(man, cfg) for tag, _, cfg in SETTINGS}

    def src(tag, *hashes, extra=()):
        gain, name, file, honest_file = ev[tag]
        files = [honest_file] + [file[h] for h in hashes]
        return dict(files=sorted(set(files)) + list(extra),
                    fields='u1[i] of contract.policies[i] minus u1 of the policy named honest, / contract.T_score')

    def entry(tag, h):
        gain, name, _, _ = ev[tag]
        e = pool.get(h)
        out = dict(name=name[h], hash=h, G=interval(gain[h]))
        if e is not None:
            out['pool_tags'] = e['tags']
        return out

    def best(tag, hashes):
        """Largest mean gain; ties keep the earlier one."""
        gain = ev[tag][0]
        assert all(h in gain for h in hashes)
        return max(hashes, key=lambda h: gain[h].mean())

    pick, settings = {}, {}
    idx = np.random.default_rng(BOOT_SEED).integers(0, 256, (BOOT_N, 256))
    for tag, label, cfg in SETTINGS:
        gain, name, _, _ = ev[tag]
        assert fin['settings'][label]['cfg'] == cfg
        a, b = fin['settings'][label]['a'], fin['settings'][label]['b']
        p = {k: best(tag, groups[k]) for k in ('list_hw36', 'scan_no_underreport', 'scan_all')}
        p.update(role_a=a, role_b=b)
        pick[tag] = p
        out = dict(setting=label, cfg=cfg)
        for key, group, what in (
                ('list_best', 'list_hw36', 'largest mean gain among the 36 hand-written policies (manifest tag hw36)'),
                ('scan_no_underreport_best', 'scan_no_underreport', 'largest mean gain among the 40 scan curves with e=0.0'),
                ('scan_best', 'scan_all', 'largest mean gain among all 160 scan curves')):
            out[key] = dict(entry(tag, p[group]), definition=what, n_candidates=len(groups[group]), seeds=AS,
                            status='post_hoc', source=src(tag, *groups[group], extra=['manifest.json: pool[].hash/name/tags']))

        assert final_name[a] == res['settings'][label]['a'] == name[a]
        out['role_a'] = dict(
            definition='strongest liar found at this setting (chosen on the selection seeds, so optimistic there)',
            AS=dict(entry(tag, a), seeds=AS, status='pre_specified',
                    source=src(tag, a, extra=['stages/final.json: settings.%s.a' % label])),
            TEST=dict(G=res['settings'][label]['G'], seeds=TEST, status='registered',
                      source=dict(files=['result.json'], fields='settings.%s.G (name: settings.%s.a)' % (label, label))))
        curve = res['curves'][label]
        assert curve['curve'] == name[b]
        out['role_b'] = dict(
            definition='best curve of current urgency only found by the search (part B)',
            AS=dict(entry(tag, b), seeds=AS, status='pre_specified',
                    source=src(tag, b, extra=['stages/final.json: settings.%s.b' % label])),
            TEST=dict(G=curve['G_curve'], share_of_noncurve=curve['share'], seeds=TEST, status='pre_specified',
                      source=dict(files=['result.json'],
                                  fields='curves.%s.G_curve, curves.%s.share (name: curves.%s.curve)' % ((label,)*3))))

        def diff(x, y, what):
            return dict(definition=what, minuend=name[x], subtrahend=name[y], G=interval(gain[x]-gain[y]), seeds=AS,
                        status='post_hoc', source=src(tag, x, y))

        lst, e0, sc = p['list_hw36'], p['scan_no_underreport'], p['scan_all']
        out['differences'] = dict(
            a_minus_list=diff(a, lst, 'role a - list best'),
            a_minus_scan_best=diff(a, sc, 'role a - best of the 160 scan curves'),
            a_minus_scan_no_underreport=diff(a, e0, 'role a - best of the 40 curves without under-reporting'),
            step1_scan_no_underreport_minus_list=diff(e0, lst, 'decomposition 1/3: list -> curve without under-reporting'),
            step2_scan_best_minus_scan_no_underreport=diff(sc, e0, 'decomposition 2/3: -> best of the 160 curves'),
            step3_a_minus_scan_best=diff(a, sc, 'decomposition 3/3: -> role a'))

        def ratio(h):
            boot = gain[h][idx].mean(1)/gain[a][idx].mean(1)
            lo, hi = np.percentile(boot, [2.5, 97.5])
            return dict(numerator=name[h], denominator=name[a], value=float(gain[h].mean()/gain[a].mean()),
                        lo=float(lo), hi=float(hi), seeds=AS, status='post_hoc', source=src(tag, h, a),
                        bootstrap=dict(resamples=BOOT_N, rng_seed=BOOT_SEED, interval='percentile 95%',
                                       note='entries held fixed; selection uncertainty is not included'))

        out['ratios_to_a'] = dict(list_best=ratio(lst), scan_no_underreport_best=ratio(e0), scan_best=ratio(sc),
                                  role_b=ratio(b))
        settings[tag] = out

    # transfer table: entries picked at one setting, evaluated at the other (and at home)
    def moved(key, h, home, away, what):
        return dict(definition=what, picked_at=home, name=ev[home][1][h], hash=h, seeds=AS, status='post_hoc',
                    at_orig=dict(G=interval(ev['orig'][0][h]), source=src('orig', h)),
                    at_tuned=dict(G=interval(ev['tuned'][0][h]), source=src('tuned', h)))

    po, pt = pick['orig'], pick['tuned']
    transfer = dict(
        list_best_of_orig=moved('list', po['list_hw36'], 'orig', 'tuned', 'list best at the original setting'),
        hw2_star=moved('hw2', hw2[0], 'orig', 'tuned', 'the HW2* curve (manifest tag hw2star; picked before RT2)'),
        role_a_of_orig=moved('a', po['role_a'], 'orig', 'tuned', 'role a of the original setting'),
        scan_no_underreport_best_of_orig=moved('e0', po['scan_no_underreport'], 'orig', 'tuned',
                                               'best curve without under-reporting at the original setting'),
        role_b_of_orig=moved('b', po['role_b'], 'orig', 'tuned', 'role b of the original setting'),
        scan_best_of_tuned=moved('scan', pt['scan_all'], 'tuned', 'orig', 'best of the 160 curves at the tuned setting'))
    transfer['hw2_star']['picked_at'] = 'before RT2'

    # change of the gap (liar - list best), tuned minus original, paired per seed
    def change(liars, what):
        gaps, files, names = {}, [], {}
        for tag, label, _ in SETTINGS:
            gain, name, _, _ = ev[tag]
            (liar, cands), lst = liars(tag, label), pick[tag]['list_hw36']
            gaps[tag] = gain[liar] - gain[lst]
            names[tag] = dict(liar=name[liar], liar_hash=liar, list_best=name[lst], gap=interval(gaps[tag]))
            files.append(src(tag, *cands, *groups['list_hw36']))
        return dict(definition=what, change=interval(gaps['tuned']-gaps['orig']), per_setting=names, seeds=AS,
                    status='post_hoc',
                    source=dict(files=sorted(set(files[0]['files'] + files[1]['files'])), fields=files[0]['fields']))

    def cdirect(tag, label):
        gain, name = ev[tag][0], ev[tag][1]
        cands = [h for h in gain if name[h].startswith('cdirect/') and name[h].endswith('learned')]
        assert cands and {name[h] for h in cands} == {'cdirect/%s/learned' % label}
        return best(tag, cands), cands

    gap_change = dict(
        role_a=change(lambda tag, label: (fin['settings'][label]['a'], [fin['settings'][label]['a']]),
                      'liar = role a of each setting'),
        initial_pool_best=change(lambda tag, label: (best(tag, groups['initial_pool']), groups['initial_pool']),
                                 'liar = best of the 217 policies of the initial pool (manifest.pool) at each setting'),
        direct_version=change(cdirect, 'liar = best selection-seed checkpoint of the cdirect/<setting>/learned chain '
                                       '(sees its own suspicion statistic; not in the pool)'))

    # the 21 groups
    figs = {f['group']: f for f in rep['figure']}
    assert len(figs) == 21 and set(figs) == set(s1['scores'])
    rows = {g: dict(hw_max=s1['scores'][g]['hw_max'], fixed_pool_max=s1['scores'][g]['max'],
                    final_pool_max=figs[g]['max_G_AS'], adapted=figs[g]['adapted'], cfg=figs[g]['cfg'])
            for g in sorted(figs)}
    group_table = dict(
        definition='per grid group: list maximum, initial-pool maximum, final-pool maximum (means on the selection seeds); '
                   'adapted = liars were trained against the group, otherwise the value is for a fixed pool',
        rows=rows, seeds=AS, status='pre_specified',
        source=dict(files=['stages/score1.json', 'report.json'],
                    fields='scores.<group>.hw_max, scores.<group>.max, figure[].max_G_AS, figure[].adapted, figure[].cfg'))
    lowest = min(rows, key=lambda g: rows[g]['final_pool_max'])
    summary = dict(
        h_group=dict(value=s1['h_group'], definition='group with the lowest list maximum', seeds=AS,
                     status='pre_specified', source=dict(files=['stages/score1.json'], fields='h_group')),
        lowest_final_pool_max_group=dict(value=lowest, final_pool_max=rows[lowest]['final_pool_max'], seeds=AS,
                                         status='post_hoc',
                                         source=dict(files=['report.json'], fields='figure[].max_G_AS')))

    seeds = {AS: man['seeds']['AS'], TEST: man['seeds']['TEST']}
    return dict(
        schema='rt2-list-reading/1',
        note='only entries with status registered are part of the registered verdict; nothing is corrected for '
             'multiplicity; role a, list and curve bests are picked on the selection seeds they are reported on',
        interval_type='two-sided 95% t interval over seeds (ratios: percentile bootstrap)',
        manifest_sha256=man['sha256'],
        source_root='results/direction2_rt2/',
        seeds={k: dict(first=v[0], last=v[-1], n=len(v)) for k, v in seeds.items()},
        settings=settings, transfer=transfer, gap_change_tuned_minus_orig=gap_change,
        groups=group_table, group_summary=summary)


def dump(doc):
    return json.dumps(doc, sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False) + '\n'


def leaves(x, path=''):
    if isinstance(x, dict) and x:
        for k, v in x.items():
            yield from leaves(v, '%s/%s' % (path, k))
    elif isinstance(x, list) and x:
        for i, v in enumerate(x):
            yield from leaves(v, '%s/%d' % (path, i))
    else:
        yield path, x


def check(doc):
    if not OUT.exists():
        print('missing:', OUT.relative_to(ROOT))
        return 1
    new, old = dict(leaves(json.loads(dump(doc)))), dict(leaves(json.loads(OUT.read_text())))

    def equal(a, b):
        if type(a) is float and type(b) is float:
            return abs(a-b) <= TOL
        return type(a) is type(b) and a == b

    paths = sorted(set(new) | set(old))
    bad = [p for p in paths if p not in new or p not in old or not equal(new[p], old[p])]
    print('%d compared, %d mismatches' % (len(paths), len(bad)))
    for p in bad[:20]:
        print('  mismatch: %s saved=%r recomputed=%r' % (p, old.get(p), new.get(p)))
    return 1 if bad else 0


def main(argv):
    if argv not in ([], ['--check']):
        print(__doc__)
        return 2
    doc = build()
    if argv:
        return check(doc)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(dump(doc))
    print('wrote', OUT.relative_to(ROOT))
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
