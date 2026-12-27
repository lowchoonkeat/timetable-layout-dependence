"""Iteration 7 on the development data: solid fills removed before line cutting, GPU recognition, line-shape
check, fit on dev2 + dev26, thresholds on cal + cal26 (results/rounds.md, "Round 7 plan").

    run_i7.py --iter 1 --note "..."                   -> results/i7_iter1.json
    run_i7.py --iter 1 --stress                       -> results/i7_iter1_stress.json (the chosen iteration)
--obs itN reuses the observations of an earlier iteration (only when segmentation did not change).
"""
import argparse
import json
import time
from collections import Counter

import run_i5_observe as observe_i5
import run_i6
from run_r2 import folds
from stairauto import (arms2, config, data7, layout_auto, metrics, obs_i7, pipeline, realtruth_dsu, roman, stress,
                       timeaxis)

T0 = time.time()
ARMS = ('M0', 'M1', 'M2', 'M2b', 'M3', 'M4', 'M4-noA', 'M4-noB', 'M4-nocheck', 'M4-noshape')


def log(*a):
    print(f'[{time.time() - T0:7.1f}s]', *a, flush=True)


def source_hashes():
    import hashlib
    files = [config.ROOT / 'run_ext_i7.py', config.ROOT / 'ocr_win.ps1', *sorted((config.ROOT / 'stairauto').glob('*.py'))]
    return {f.relative_to(config.ROOT).as_posix(): hashlib.sha256(f.read_bytes()).hexdigest() for f in files
            if f.exists() and not f.name.startswith('ref_')}


def pools(data, stressed):
    old = observe_i5.pools(data)
    out = {'dev2': old['dev2'], 'c26': data7.c26_items(config.CONDITIONS), 'cal': old['cal'],
           'dsu': old['dsu']}
    if stressed:
        out.update(dev2_stress=old['dev2_stress'], c26_stress=data7.c26_items(stress.CONDITIONS),
                   dsu_stress=old['dsu_stress'])
    return out


def shapes(obs):
    """Share of composed events whose line boxes are flagged by the shape check, per condition."""
    total, bad = Counter(), Counter()
    for o in obs:
        for c in o['events']:
            total[o['condition']] += 1
            bad[o['condition']] += c['odd'] > pipeline.ODD or c['solid'] > pipeline.SOLID
    return {c: [bad[c], total[c]] for c in total}


def block(preds, keys, tr, unit, conditions):
    part = {n: {k: v for k, v in pages.items() if k in keys} for n, pages in preds.items()}
    results, boot, repairs = pipeline.report(part, tr, unit, conditions)
    for b in ('M0', 'M1', 'M4-nocheck', 'M4-noshape'):
        run_i6.compare(boot, f'M4-{b}', part['M4'], part[b], tr, unit, conditions)
    return {'arms': results, 'bootstrap': boot, 'repairs': repairs}


def show(title, b, conditions_note=''):
    log(title, conditions_note)
    for name in ARMS:
        a = b['arms'][name]['all']
        risk = a['selective_risk']
        log(f"  {name:11s} F1={100 * a['F1']:6.2f} cov={100 * a['coverage']:6.2f} "
            f"selrisk={'-' if risk is None else round(100 * risk, 2)}")
    for k, v in b['bootstrap'].items():
        if k.startswith(('M4-M0 ', 'M4-M1 ')):
            log(f'  {k}: {v}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--iter', type=int, required=True)
    ap.add_argument('--note', default='')
    ap.add_argument('--obs')
    ap.add_argument('--stress', action='store_true')
    args = ap.parse_args()
    out_file = config.RESULTS / f'i7_iter{args.iter}{"_stress" if args.stress else ""}.json'
    if out_file.exists():
        raise SystemExit(f'{out_file} exists; results are never overwritten')
    folder = args.obs or f'it{args.iter}'
    pipeline.shape_on()
    arms2.AXIS = timeaxis.apply
    data = data7.Data7(log)

    raw = {n: obs_i7.observe(items, n, folder, log) for n, items in pools(data, args.stress).items()}
    composed, info = {}, {}
    for name, part in raw.items():
        composed[name], info[name] = layout_auto.compose(part)
        obs_i7.mark_shapes(composed[name], part)
        for o in composed[name]:
            o['vocab_group'] = name.split('_')[0]          # one timetable = one batch
        log('roles', name, info[name]['roles'], round(info[name]['margin'], 3), 'withheld', info[name]['withheld'])
    seen = {}
    obs = {n: roman.apply(o, seen.setdefault(n.split('_')[0], set())) for n, o in composed.items()}

    dev_pages = sorted({o['inst'] for o in raw['dev2']})
    cal_pages = data.pages('cal')
    tr = data.truth([*dev_pages, *cal_pages, *data.dev26, *data.cal26])
    dsu = realtruth_dsu.extract()
    dsu_cells = {p: r['events'] for p, r in dsu.items()}
    dsu_group = {p: realtruth_dsu.group_of(r['title'], p) for p, r in dsu.items()}
    tr_dsu = {f'{p}/0': [{f: e[f] for f in config.FIELDS} for e in dsu_cells[p]] for p in dsu_cells}
    unit = lambda p: data.group[p]
    unit_dsu = lambda p: dsu_group[p]
    cal26_units = {data.group[p] for p in data.cal26}
    dev_units = {data.group[p] for p in (*dev_pages, *data.dev26)}
    assert not cal26_units & dev_units
    cal26, dev26, dev2 = set(data.cal26), set(data.dev26), set(dev_pages)

    pool = obs['dev2'] + obs['c26']
    keys = {pipeline.key_of(o) for o in pool if o['inst'] in dev2 | dev26}
    cal_keys = {pipeline.key_of(o) for o in pool if o['inst'] in cal26} | {pipeline.key_of(o) for o in obs['cal']}
    keys_of = lambda pages: {k for k in keys if k[0] in pages}
    readers_ = list(config.READERS) + ['rec_server']
    pairs_of = lambda train: data.channel_pairs(pool, {k[0] for k in train}, readers_)
    teachers = arms2.teacher_strings(pool)
    hard = None
    if args.stress:
        hard = (obs['dev2_stress'] + obs['c26_stress'], None)
    log(f'fit pool: dev2 {len(dev2)} pages, dev26 {len(dev26)} pages, cal26 {len(cal26)} pages, cal {len(cal_pages)}')
    cv, cv_hard, folds_info = pipeline.cross_validate(pool, tr, unit, folds(dev_units), pairs_of, readers_, teachers,
                                                      lambda *a: None, None, hard, unlabelled=cal26_units)
    log('cross-validation done')
    model = pipeline.fit(pool, keys, tr, pairs_of(keys), readers_, teachers, lambda *a: None)
    union = pool + obs['cal']
    cal_preds = pipeline.apply(model, union, arms2.teacher_strings(union))
    thresholds = {n: pipeline.threshold({n: {k: v for k, v in cal_preds[n].items() if k in cal_keys}}, tr, unit, n)
                  for n in pipeline.GATED_ALL}
    del cal_preds                    # cal26 predictions are used for the thresholds and for nothing else
    log('thresholds (cal + cal26)', {k: round(v, 3) for k, v in thresholds.items()})

    def transfer(part):
        preds = pipeline.apply(model, obs[part], arms2.teacher_strings(obs[part]))
        for n in pipeline.GATED_ALL:
            for events in preds[n].values():
                pipeline.accept(events, thresholds[n])
        return preds

    report = {'iter': args.iter, 'note': args.note, 'observations': folder, 'margin_threshold': layout_auto.MARGIN,
              'check': {'odd': pipeline.ODD, 'solid': pipeline.SOLID, 'min_height': model['min_height']},
              'roles_used': info, 'thresholds': thresholds, 'folds': folds_info,
              'params': model['params'], 'order': model['order'],
              'flagged': {n: shapes(o) for n, o in obs.items() if n != 'c26' and n != 'c26_stress'}}
    for n, o in (('c26', obs['c26']),):
        report['flagged']['dev26'] = shapes([x for x in o if x['inst'] in dev26])
    dsu_preds = transfer('dsu')
    groups = [('normal', config.CONDITIONS, cv, dsu_preds)]
    if args.stress:
        dsu_hard = transfer('dsu_stress')
        groups += [(c, (c,), cv_hard, dsu_hard) for c in stress.CONDITIONS]
    for label, conditions, table, dsu_table in groups:
        out = report[label] = {}
        for name, pages in (('dev2', dev2), ('dev26', dev26)):
            wanted = {(p, 0, c) for p in pages for c in conditions}
            out[name] = block(table, wanted, tr, unit, conditions)
            show(f'{name} {label}', out[name])
        wanted = {k for k in dsu_table['M4'] if k[2] in conditions}
        out['dsu'] = block(dsu_table, wanted, tr_dsu, unit_dsu, conditions)
        show(f'dsu {label}', out['dsu'])
    if not args.stress:
        com_cells = {p: v[0] for p, v in data.parsed.items()}
        report['accepted_errors'] = {}
        for name, pages in (('dev2', dev2), ('dev26', dev26)):
            report['accepted_errors'][name] = run_i6.accepted_errors(
                {k: v for k, v in cv['M4'].items() if k[0] in pages}, tr, com_cells)
            log('accepted errors', name, report['accepted_errors'][name]['by_type'])
        report['accepted_errors']['dsu'] = run_i6.accepted_errors(dsu_preds['M4'], tr_dsu, dsu_cells)
        log('accepted errors dsu', report['accepted_errors']['dsu']['by_type'])
        store = config.CACHE / 'auto_i7' / f'model_iter{args.iter}.json'
        store.write_text(json.dumps({'sources': source_hashes(), 'margin': layout_auto.MARGIN, 'model': model,
                                     'thresholds': thresholds}), encoding='utf-8')
    out_file.write_text(json.dumps(report, indent=1), encoding='utf-8')
    log('written', out_file)


if __name__ == '__main__':
    main()
