"""Iteration 8 on the development data: round-8 grid, fill removal and per-template roles; fit on dev2 + dev26 + devT,
thresholds per calibration school (cal, cal26, calT), the strictest one used (results/rounds.md, "Round 8 plan").

    run_i8.py --iter 1 --note "..."                   -> results/i8_iter1.json, sources to results/i8_iter1_src/
    run_i8.py --iter 1 --observe                       observations and roles only (no gate, no F1)
    run_i8.py --iter 1 --ablate oldgrid|single         -> results/i8_iter1_abl_*.json
    run_i8.py --iter 1 --stress                        -> results/i8_iter1_stress.json (the chosen iteration)

Nothing of calT, cal26 or cal is listed: their predictions are used for the thresholds only.
"""
import argparse
import hashlib
import json
import pickle
import shutil
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor

import run_i5_observe as observe_i5
import run_i6
from run_r2 import folds
from stairauto import (arms2, config, data7, data8, experiment, layout_auto, metrics, obs_i8, pipeline, r2data,
                       realtruth_dsu, role_eval, roles_i8, roman, stress, timeaxis, units)

T0 = time.time()
ARMS = ('M0', 'M1', 'M2', 'M2b', 'M3', 'M4', 'M4-noA', 'M4-noB', 'M4-nocheck', 'M4-noshape')
SESSIONS = tuple('t' + s for s in data8.SESSIONS)
FIT_POOLS = ('dev2', 'c26', *SESSIONS)
MARGIN = layout_auto.MARGIN
JOBS = 3


def log(*a):
    print(f'[{time.time() - T0:7.1f}s]', *a, flush=True)


def source_hashes():
    files = [config.ROOT / 'run_ext_i8.py', config.ROOT / 'ocr_win.ps1', *sorted((config.ROOT / 'stairauto').glob('*.py'))]
    return {f.relative_to(config.ROOT).as_posix(): hashlib.sha256(f.read_bytes()).hexdigest() for f in files
            if f.exists() and not f.name.startswith('ref_')}


def switch_on():
    pipeline.shape_on()
    arms2.AXIS = timeaxis.apply


def pools(data, stressed=False):
    old = observe_i5.pools(data)
    out = {'dev2': old['dev2'], 'c26': data7.c26_items(config.CONDITIONS), 'cal': old['cal'], 'dsu': old['dsu']}
    out.update({'t' + s: data8.t_items(s, config.CONDITIONS) for s in data8.SESSIONS})
    if stressed:
        out = {'dev2_stress': old['dev2_stress'], 'c26_stress': data7.c26_items(stress.CONDITIONS),
               'dsu_stress': old['dsu_stress'],
               **{f't{s}_stress': data8.t_items(s, stress.CONDITIONS) for s in data8.SESSIONS}, **out}
    return out


def build(part, name, single):
    composed, info = roles_i8.compose(part, MARGIN, single)
    obs_i8.mark_shapes(composed, part)
    for o in composed:
        o['vocab_group'] = name.split('_')[0]          # one timetable (or session) = one batch
    return composed, info


def shapes(obs):
    total, bad = Counter(), Counter()
    for o in obs:
        for c in o['events']:
            total[o['condition']] += 1
            bad[o['condition']] += c['odd'] > pipeline.ODD or c['solid'] > pipeline.SOLID
    return {c: [bad[c], total[c]] for c in total}


# ---------------------------------------------------------------- reference side: cells found, roles right

def layout_scores(raw, info, cells, pages):
    """Against the reference, for the images of `pages`: share of reference cells the image side found (IoU > 0.5)
    and share of detected reference cells whose template got the true course and venue slot."""
    records = layout_auto.cell_values(raw)
    truths = [run_i6.Truth.at(cells, o, c) for o in raw for c in o['events']]
    want = {}
    for t in set(info['template_of']):
        members = [i for i, w in enumerate(info['template_of']) if w == t]
        want[t] = role_eval.true_slots([records[i] for i in members], [truths[i] for i in members])
    chosen = {}
    for t in want:
        if t is None:
            chosen[t] = None
        elif info['templates'] is None:
            chosen[t] = None if info['withheld'] else info['roles']
        else:
            p = info['templates'][t]
            chosen[t] = None if p['withheld'] else p['roles']
    counts = Counter()
    for r, truth, t in zip(records, truths, info['template_of']):
        if truth is None or r['page'][0] not in pages:
            continue
        counts['cells'] += 1
        x = chosen[t]
        if x is None:
            counts['withheld'] += 1
        else:
            counts['right' if (x['course'], x['venue']) == want[t] else 'wrong'] += 1
    for o in raw:
        if o['inst'] not in pages:
            continue
        k = r2data.scale(o['condition'])
        for e in cells[o['inst']]:
            box = [v * k for v in e['box']]
            counts['reference'] += 1
            for c in o['events']:
                b = c['box']
                w, h = min(b[2], box[2]) - max(b[0], box[0]), min(b[3], box[3]) - max(b[1], box[1])
                inter = max(0, w) * max(0, h)
                if inter and inter > 0.5 * ((b[2] - b[0]) * (b[3] - b[1]) + (box[2] - box[0]) * (box[3] - box[1]) - inter):
                    counts['found'] += 1
                    break
    return dict(counts)


# ---------------------------------------------------------------- cross-validation, folds in parallel

def one_fold(job):
    n, held, pool, train_keys, tr, pairs, readers_, teachers, unit_of = job
    switch_on()
    model = pipeline.fit(pool, train_keys, tr, pairs, readers_, teachers, lambda *a: None)
    preds = pipeline.apply(model, pool, teachers)
    kept = {name: {k: v for k, v in pages.items() if unit_of[k[0]] in held} for name, pages in preds.items()}
    return n, kept, {'fold': n, 'held': sorted(map(str, held)), 'order': model['order'], 'params': model['params'],
                     'reader_F1': model['reader_F1']}


def final_fit(job):
    pool, keys, tr, pairs, readers_, teachers = job
    switch_on()
    return pipeline.fit(pool, keys, tr, pairs, readers_, teachers, lambda *a: None)


# ---------------------------------------------------------------- tables

def block(preds, keys, tr, unit, conditions):
    part = {n: {k: v for k, v in pages.items() if k in keys} for n, pages in preds.items()}
    results, boot, repairs = pipeline.report(part, tr, unit, conditions)
    for b in ('M0', 'M1', 'M4-nocheck', 'M4-noshape'):
        run_i6.compare(boot, f'M4-{b}', part['M4'], part[b], tr, unit, conditions)
    return {'arms': results, 'bootstrap': boot, 'repairs': repairs,
            'timetables': units.timetable_counts(part, tr, unit, conditions)}


def pct(v, sign=''):
    return '-' if v is None else format(100 * v, sign + '.2f')


def show(title, b):
    log(title)
    for name in ARMS:
        a = b['arms'][name]['all']
        log(f"  {name:11s} F1={pct(a['F1'])} cov={pct(a['coverage'])} selrisk={pct(a['selective_risk'])}")
    for k, v in b['bootstrap'].items():
        if k.startswith(('M4-M0 ', 'M4-M1 ')):
            log(f'  {k}: ' + ' '.join(f'{key}={pct(val, "+")}' for key, val in v.items()))


def accepted(preds, thresholds):
    out = {}
    for n, pages in preds.items():
        out[n] = {k: [dict(e) for e in events] for k, events in pages.items()}
        if n in thresholds:
            for events in out[n].values():
                pipeline.accept(events, thresholds[n])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--iter', type=int, required=True)
    ap.add_argument('--note', default='')
    ap.add_argument('--observe', action='store_true')
    ap.add_argument('--ablate', choices=('oldgrid', 'single'))
    ap.add_argument('--stress', action='store_true')
    ap.add_argument('--counts', action='store_true', help='only per-timetable counts of a finished run, from its fits')
    ap.add_argument('--fits', help='cache file of the fits of that run')
    args = ap.parse_args()
    suffix = f'_abl_{args.ablate}' if args.ablate else '_stress' if args.stress else ''
    out_file = config.RESULTS / f'i8_iter{args.iter}{suffix}{"_timetables" if args.counts else ""}.json'
    if out_file.exists():
        raise SystemExit(f'{out_file} exists; results are never overwritten')
    if not args.observe and not args.counts and not suffix:
        src = config.RESULTS / f'i8_iter{args.iter}_src'
        for f in [*sorted((config.ROOT / 'stairauto').glob('*.py')), *config.ROOT.glob('run_*i8.py'),
                  *config.ROOT.glob('tests/test_i8.py'), config.ROOT / 'ocr_win.ps1']:
            to = src / f.relative_to(config.ROOT)
            to.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(f, to)
    switch_on()
    if args.iter == 1:          # iteration 1 had no fourth role term
        roles_i8.TERMS = layout_auto.TERMS
    data = data8.Data8(log)
    grid = 'old' if args.ablate == 'oldgrid' else 'new'
    single = args.ablate == 'single'
    folder = f'it{args.iter}{"_oldgrid" if grid == "old" else ""}'

    raw = {n: obs_i8.observe(items, n, folder, log, grid) for n, items in pools(data, args.stress).items()}
    composed, info = {}, {}
    for name, part in raw.items():
        composed[name], info[name] = build(part, name, single)
        log('roles', name, 'withheld', info[name]['withheld'], 'margin', round(info[name]['margin'], 3))
        for t in info[name]['templates'] or [{'slots': None, 'cells': info[name]['cells'], 'roles': info[name]['roles'],
                                              'margin': info[name]['margin'], 'withheld': info[name]['withheld']}]:
            log('    template', t['slots'], 'cells', t['cells'], t['roles'], round(t['margin'], 3),
                'withheld' if t['withheld'] else '')
    seen = {}
    obs = {n: roman.apply(o, seen.setdefault(n.split('_')[0], set())) for n, o in composed.items()}

    dev_pages = sorted({o['inst'] for o in raw['dev2']})
    cal_pages = data.pages('cal')
    dsu = realtruth_dsu.extract()
    dsu_cells = {p: r['events'] for p, r in dsu.items()}
    dsu_group = {p: realtruth_dsu.group_of(r['title'], p) for p, r in dsu.items()}
    dev2, dev26, devT = set(dev_pages), set(data.dev26), set(data.devT)
    cal26, calT = set(data.cal26), set(data.calT)
    cells = {p: v[0] for p, v in data.parsed.items()}

    # cells found and roles right, development schools only
    layout_report = {}
    for label, pool_name, table, pages in (
            ('dev2', 'dev2', cells, dev2), ('dev26', 'c26', cells, dev26), ('dsu', 'dsu', dsu_cells, set(dsu_cells)),
            *((f'devT_{s}', 't' + s, cells, {p for p in devT if data.session[p] == s}) for s in data8.SESSIONS)):
        layout_report[label] = layout_scores(raw[pool_name], info[pool_name], table, pages)
        log('layout', label, layout_report[label])
    public = {n: {k: v for k, v in i.items() if k != 'template_of'} for n, i in info.items()}
    if args.observe:
        return

    tr = data.truth([*dev_pages, *cal_pages, *data.dev26, *data.cal26, *data.devT, *data.calT])
    tr_dsu = {f'{p}/0': [{f: e[f] for f in config.FIELDS} for e in dsu_cells[p]] for p in dsu_cells}
    unit = lambda p: data.group[p]
    unit_dsu = lambda p: dsu_group[p]
    dev_units = {data.group[p] for p in (*dev2, *dev26, *devT)}
    cal_units = {data.group[p] for p in (*cal26, *calT)}
    assert not cal_units & dev_units

    pool = [o for n in FIT_POOLS for o in obs[n]]
    keys = {pipeline.key_of(o) for o in pool if o['inst'] in dev2 | dev26 | devT}
    readers_ = list(config.READERS) + ['rec_server']
    pairs_of = lambda train: data.channel_pairs(pool, {k[0] for k in train}, readers_)
    teachers = arms2.teacher_strings(pool)
    unit_of = {o['inst']: data.group[o['inst']] for o in pool}
    log(f'fit pool: dev2 {len(dev2)}, dev26 {len(dev26)}, devT {len(devT)} pages; thresholds: cal {len(cal_pages)}, '
        f'cal26 {len(cal26)}, calT {len(calT)} pages')

    # the fits are kept, so that a failure in the reporting below does not repeat them
    stamp = hashlib.sha256(pickle.dumps((pool, sorted(map(str, keys)), tr, sorted(map(str, dev_units)),
                                         sorted(map(str, cal_units)), source_hashes()['stairauto/pipeline.py']))).hexdigest()
    saved = config.CACHE / 'auto_i8' / f'fits_{stamp[:16]}.pkl'
    if args.fits:
        saved = config.CACHE / 'auto_i8' / args.fits
        assert saved.exists(), saved
    jobs = []
    for n, held in enumerate(folds(dev_units)):
        train_keys = {pipeline.key_of(o) for o in pool
                      if unit(o['inst']) not in held and unit(o['inst']) not in cal_units}
        jobs.append((n, held, pool, train_keys, tr, pairs_of(train_keys), readers_, teachers, unit_of))
    if saved.exists():
        cv, folds_info, model = pickle.loads(saved.read_bytes())
        log('fits reused', saved.name)
    else:
        cv, folds_info = defaultdict(dict), [None] * len(jobs)
        with ProcessPoolExecutor(JOBS) as workers:
            full = workers.submit(final_fit, (pool, keys, tr, pairs_of(keys), readers_, teachers))
            for n, kept, record in workers.map(one_fold, jobs):
                for name, pages in kept.items():
                    cv[name].update(pages)
                folds_info[n] = record
                log(f'fold {n} done')
            model = full.result()
        log('final fit done')
        saved.write_bytes(pickle.dumps((cv, folds_info, model)))

    union = pool + obs['cal']
    cal_preds = pipeline.apply(model, union, arms2.teacher_strings(union))
    schools = {'cal': {pipeline.key_of(o) for o in obs['cal']},
               'cal26': {pipeline.key_of(o) for o in pool if o['inst'] in cal26},
               'calT': {pipeline.key_of(o) for o in pool if o['inst'] in calT}}
    per_school, pooled = {}, {}
    for n in pipeline.GATED_ALL:
        for school, wanted in [*schools.items(), ('pooled', set().union(*schools.values()))]:
            t = pipeline.threshold({n: {k: v for k, v in cal_preds[n].items() if k in wanted}}, tr, unit, n)
            (pooled if school == 'pooled' else per_school.setdefault(school, {}))[n] = t
    thresholds = {n: max(t[n] for t in per_school.values()) for n in pipeline.GATED_ALL}
    del cal_preds                    # used for the thresholds and for nothing else
    for school, t in [*per_school.items(), ('strictest', thresholds), ('pooled', pooled)]:
        log('threshold', school, {k: round(v, 3) for k, v in t.items() if k in ARMS})

    def transfer(part):
        return pipeline.apply(model, part, arms2.teacher_strings(part))

    report = {'iter': args.iter, 'note': args.note, 'ablation': args.ablate, 'margin_threshold': MARGIN,
              'check': {'odd': pipeline.ODD, 'solid': pipeline.SOLID, 'min_height': model['min_height']},
              'roles_used': public, 'layout': layout_report, 'thresholds': thresholds,
              'thresholds_per_school': per_school, 'thresholds_pooled': pooled, 'folds': folds_info,
              'params': model['params'], 'order': model['order'],
              'flagged': {'dev2': shapes(obs['dev2']), 'dev26': shapes([o for o in obs['c26'] if o['inst'] in dev26]),
                          'devT': shapes([o for n in SESSIONS for o in obs[n] if o['inst'] in devT]),
                          'dsu': shapes(obs['dsu'])}}
    dsu_raw = transfer(obs['dsu'])
    # devT as its own batch (what run_ext_i8 does with the devT files alone): the freeze smoke test compares with it
    alone = []
    for s in data8.SESSIONS:
        part = [o for o in raw['t' + s] if o['inst'] in devT]
        composed_alone, _ = build(part, 't' + s, single)
        alone.append(roman.apply(composed_alone, set()))
    schools_out = {'dev2': (dev2, cv), 'dev26': (dev26, cv), 'devT': (devT, cv),
                   **{f'devT_{s}': ({p for p in devT if data.session[p] == s}, cv) for s in data8.SESSIONS}}
    groups = [('normal', config.CONDITIONS, cv, dsu_raw)]
    if args.stress:
        hard = defaultdict(dict)
        with ProcessPoolExecutor(JOBS) as workers:
            stressed = [o for n in ('dev2', 'c26', *SESSIONS) for o in obs[n + '_stress']]
            again = [(n, held, pool + [{**o, 'condition': o['condition']} for o in stressed], *rest)
                     for n, held, _, *rest in jobs]
            for n, kept, _ in workers.map(one_fold, again):
                for name, pages in kept.items():
                    hard[name].update(pages)
        dsu_hard = transfer(obs['dsu_stress'])
        groups += [(c, (c,), hard, dsu_hard) for c in stress.CONDITIONS]
    for label, conditions, table, dsu_table in groups:
        used = accepted(table, thresholds)          # out-of-fold scores, the strictest calibration threshold
        dsu_used = accepted(dsu_table, thresholds)
        out = report[label] = {}
        for name, (pages, _) in schools_out.items():
            wanted = {(p, 0, c) for p in pages for c in conditions}
            out[name] = block(used, wanted, tr, unit, conditions)
            show(f'{name} {label}', out[name])
        wanted = {k for k in dsu_used['M4'] if k[2] in conditions}
        out['dsu'] = block(dsu_used, wanted, tr_dsu, unit_dsu, conditions)
        show(f'dsu {label}', out['dsu'])
    if not args.stress:
        used = accepted(cv, thresholds)
        by_pooled = accepted(cv, pooled)
        report['pooled_threshold'] = {}
        for name, (pages, _) in schools_out.items():
            wanted = {(p, 0, c) for p in pages for c in config.CONDITIONS}
            report['pooled_threshold'][name] = experiment.table_for(
                {k: v for k, v in by_pooled['M4'].items() if k in wanted}, tr, None, unit)[0]
        report['pooled_threshold']['dsu'] = experiment.table_for(accepted(dsu_raw, pooled)['M4'], tr_dsu, None,
                                                                 unit_dsu)[0]
        for name, r in report['pooled_threshold'].items():
            a = r['all']
            log('pooled threshold', name, f"F1={pct(a['F1'])} cov={pct(a['coverage'])} selrisk={pct(a['selective_risk'])}")
        alone_preds = [accepted(transfer(part), thresholds) for part in alone]
        merged = {n: {k: v for p in alone_preds for k, v in p[n].items()} for n in pipeline.TABLE}
        report['devT_alone'] = block(merged, set(merged['M4']), tr, unit, config.CONDITIONS)
        show('devT alone (final model)', report['devT_alone'])
        report['accepted_errors'] = {}
        for name, pages in (('dev2', dev2), ('dev26', dev26), ('devT', devT)):
            report['accepted_errors'][name] = run_i6.accepted_errors(
                {k: v for k, v in used['M4'].items() if k[0] in pages}, tr, cells)
            log('accepted errors', name, report['accepted_errors'][name]['by_type'])
        report['accepted_errors']['dsu'] = run_i6.accepted_errors(accepted(dsu_raw, thresholds)['M4'], tr_dsu, dsu_cells)
        log('accepted errors dsu', report['accepted_errors']['dsu']['by_type'])
        if not args.ablate and not args.counts:
            store = config.CACHE / 'auto_i8' / f'model_iter{args.iter}.json'
            store.write_text(json.dumps({'sources': source_hashes(), 'margin': MARGIN, 'model': model,
                                         'thresholds': thresholds}), encoding='utf-8')
    if args.counts:          # the counts must be the ones behind the tables already written
        done = json.loads((config.RESULTS / f'i8_iter{args.iter}{suffix}.json').read_text(encoding='utf-8'))
        kept = {}
        for label, *_ in groups:
            for name, b in report[label].items():
                for arm, per in b['timetables'].items():
                    total = [sum(c[x] for c in per.values()) for x in ('TP', 'FP', 'FN')]
                    old = done[label][name]['arms'].get(arm, {}).get('all')
                    assert old is None or total == [old['TP'], old['FP'], old['FN']], (label, name, arm, total)
                kept.setdefault(label, {})[name] = b['timetables']
        report = kept
    out_file.write_text(json.dumps(report, indent=1), encoding='utf-8')
    log('written', out_file)


if __name__ == '__main__':
    main()
