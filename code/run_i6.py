"""Iteration 6 on the development data (nothing frozen): run_i5 with fragment features, the input check, their
ablations and the list of errors M4 still accepts on dev2.

    run_i6.py --iter 1 --note "..."        -> results/i6_iter1.json  (needs run_i5_observe.py first)
"""
import argparse
import json
import random
import time
from collections import Counter

import run_i5_observe as observe_i5
from run_r2 import folds
from stairauto import (arms2, auto_obs, config, experiment, layout_auto, metrics, pipeline, r2data, realtruth_dsu,
                       role_eval, roman, stress, timeaxis, vlm, vlm_events)

T0 = time.time()
SIZES = (3, 5, 10, 25, 'all')
DRAWS = 20
TERM_SETS = ('abc', 'c', 'ab', 'a', 'b', 'bc', 'ac')


def log(*a):
    print(f'[{time.time() - T0:7.1f}s]', *a, flush=True)


def pooled(obs):
    for o in obs:
        o['vocab_group'] = 'pool'
    return obs


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


# ---------------------------------------------------------------- reference side

class Truth:
    def __init__(self):
        self.data = r2data.Data(lambda *a: None)
        dsu = realtruth_dsu.extract()
        self.dsu_cells = {p: r['events'] for p, r in dsu.items()}
        self.dsu_group = {p: realtruth_dsu.group_of(r['title'], p) for p, r in dsu.items()}
        self.com_cells = {p: v[0] for p, v in self.data.parsed.items()}

    def tr(self, cells, pages):
        return {f'{p}/0': [{f: e[f] for f in config.FIELDS} for e in cells[p]] for p in pages}

    @staticmethod
    def at(cells, obs, cell):
        k = r2data.scale(obs['condition'])
        cx, cy = (cell['box'][0] + cell['box'][2]) / 2 / k, (cell['box'][1] + cell['box'][3]) / 2 / k
        for e in cells[obs['inst']]:
            b = e['box']
            if b[0] <= cx <= b[2] and b[1] <= cy <= b[3]:
                return e
        return None


# ---------------------------------------------------------------- roles

def role_table(raw, cells):
    records = layout_auto.cell_values(raw)
    truths = [Truth.at(cells, o, c) for o in raw for c in o['events']]
    table, support = layout_auto.assignments(records)
    want = role_eval.true_slots(records, truths)
    out = {}
    for name in TERM_SETS:
        best, lead = layout_auto.choose(table, tuple(name))
        got = None if best is None else (best['course'], best['venue'])
        out[name] = {'roles': got, 'correct': got == want, 'margin': lead,
                     'withheld': best is None or lead < layout_auto.MARGIN}
    return {'true': want, 'slots': support, 'by_terms': out}


def stability(raw, cells):
    pages = sorted({o['inst'] for o in raw})
    out = {}
    for size in SIZES:
        n = len(pages) if size == 'all' else size
        if size != 'all' and n >= len(pages):
            continue
        rng = random.Random(config.SEED + n)
        draws = 1 if size == 'all' else DRAWS
        rows = []
        for _ in range(draws):
            sample = set(rng.sample(pages, n))
            rows.append(role_table([o for o in raw if o['inst'] in sample], cells)['by_terms'])
        out[str(size)] = {t: {'correct': sum(r[t]['correct'] for r in rows) / draws,
                              'withheld': sum(r[t]['withheld'] for r in rows) / draws,
                              'accepted_and_wrong': sum(not r[t]['correct'] and not r[t]['withheld']
                                                        for r in rows) / draws,
                              'median_margin': sorted(r[t]['margin'] for r in rows)[draws // 2]}
                          for t in TERM_SETS}
        out[str(size)]['draws'] = draws
        log('  stability', size, out[str(size)]['abc'])
    return out


# ---------------------------------------------------------------- experiment

def counts_for(preds, tr, unit, conditions=config.CONDITIONS):
    return experiment.table_for(preds, tr, None, unit, conditions)


def compare(boot, label, a, b, tr, unit, conditions=config.CONDITIONS):
    ca, cb = counts_for(a, tr, unit, conditions)[1], counts_for(b, tr, unit, conditions)[1]
    for name, stat in (('F1', metrics.stat_f1), ('coverage', metrics.stat_coverage),
                       ('selective_risk', metrics.stat_selective)):
        boot[f'{label} {name}'] = metrics.bootstrap(ca, cb, stat)


def summarise(variants, tr, unit, conditions):
    """variants: {name: preds}; 'auto' is the main one."""
    main = variants['auto']
    results, boot, repairs = pipeline.report(main, tr, unit, conditions)
    for name in ('noroman', 'oldaxis'):
        results[f'M4-{name}'] = counts_for(variants[name]['M4'], tr, unit, conditions)[0]
        compare(boot, f'M4-M4-{name}', main['M4'], variants[name]['M4'], tr, unit, conditions)
    for b in ('M4-noprefix', 'M4-nofrag', 'M4-nocheck'):
        compare(boot, f'M4-{b}', main['M4'], main[b], tr, unit, conditions)
    for b in ('M0', 'M1'):
        compare(boot, f'M4-{b}', main['M4'], main[b], tr, unit, conditions)
    by_condition = {}
    for c in conditions:
        part = {n: {k: v for k, v in main[n].items() if k[2] == c} for n in ('M1', 'M2', 'M2b', 'M3')}
        by_condition[c] = {'B (M1->M2b)': experiment.repair_stats(part['M1'], part['M2b'], tr, config.FIELDS),
                           'B on A (M2->M3)': experiment.repair_stats(part['M2'], part['M3'], tr, config.FIELDS)}
    out = {'arms': results, 'bootstrap': boot, 'repairs': repairs, 'B_by_condition': by_condition}
    if 'manual' in variants:
        other = variants['manual']
        rows = {n: counts_for(other[n], tr, unit, conditions)[0] for n in pipeline.TABLE}
        cmp_ = {}
        for n in ('M0', 'M1', 'M4'):
            compare(cmp_, f'auto-manual {n}', main[n], other[n], tr, unit, conditions)
        out['manual_layout'] = {'arms': rows, 'bootstrap': cmp_}
    return out


def show(title, block):
    log(title)
    for name, t in block['arms'].items():
        a = t['all']
        risk = a['selective_risk']
        log(f"  {name:11s} F1={a['F1']:.4f} cov={a['coverage']:.4f} "
            f"selrisk={'-' if risk is None else round(risk, 4)}")


def error_type(pred, truth):
    if truth is None:
        return 'no reference cell'
    bad = [f for f in config.FIELDS if metrics.norm({**truth, f: pred[f]}) != metrics.norm(truth)]
    if bad == ['course']:
        got, want = pred['course'].lower().split(), truth['course'].lower().split()
        if got == want[:len(got)]:
            return 'course: last word(s) missing'
        if want == got[:len(want)]:
            return 'course: extra text after the name'
        return 'course: garbled'
    return '+'.join(bad) or 'duplicate'


def accepted_errors(preds, tr, cells):
    rows = []
    for k, events in preds.items():
        for e, wrong in zip(events, metrics.label(events, tr[f'{k[0]}/{k[1]}'])):
            if wrong and e['eligible']:
                t = Truth.at(cells, {'inst': k[0], 'condition': k[2]}, e)
                rows.append({'page': k[0], 'condition': k[2], 'score': round(e['score'], 2),
                             'type': error_type(e, t), 'read': {f: e[f] for f in config.FIELDS},
                             'reference': None if t is None else {f: t[f] for f in config.FIELDS}})
    rows.sort(key=lambda r: -r['score'])
    return {'count': len(rows), 'by_type': dict(Counter(r['type'] for r in rows).most_common()), 'rows': rows}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--iter', type=int, required=True)
    ap.add_argument('--note', default='')
    args = ap.parse_args()
    out_file = config.RESULTS / f'i6_iter{args.iter}.json'
    pipeline.fragments_on()
    if out_file.exists():
        raise SystemExit(f'{out_file} exists; results are never overwritten')
    T = Truth()
    data = T.data
    raw = {n: auto_obs.observe(items, n, log) for n, items in observe_i5.pools(data).items()}
    composed, info = {}, {}
    server = auto_obs.server_reader(sorted((config.CACHE / 'real_r2b').glob('obs_*.json'))
                                    + sorted((config.CACHE / 'ext_dsu').glob('e*/obs_*.json')))
    for name, obs in raw.items():
        composed[name], info[name] = layout_auto.compose(obs, read_server=server)
        pooled(composed[name])
        log('roles', name, info[name]['roles'], round(info[name]['margin'], 3), 'withheld', info[name]['withheld'])
    seen = {'dev2': set(), 'dsu': set()}
    normalised = {n: roman.apply(o, seen.get(n.split('_')[0])) for n, o in composed.items()}

    by_path = {o['path']: o['text_height'] for part in composed.values() for o in part}
    both = lambda f: f('dev') + f('T1')
    r2 = lambda n: read_json(config.CACHE / 'real_r2b' / f'obs_{n}.json')
    real2 = {'dev2': pooled(both(r2)), 'dev2_stress': pooled(both(lambda n: r2('stress_' + n))), 'cal': pooled(r2('cal'))}
    adapter = {'dsu': pooled(read_json(config.CACHE / 'ext_dsu' / 'e2' / 'obs_normal.json')),
               'dsu_stress': pooled(read_json(config.CACHE / 'ext_dsu' / 'e2' / 'obs_stress.json'))}
    for part in (*real2.values(), *adapter.values()):          # the same input check for the same images
        for o in part:
            o['text_height'] = by_path.get(o['path'])
    manual = {n: roman.apply(o) for n, o in {**real2, **adapter}.items()}
    r1 = {'dev2': both(data.round1_observations), 'dev2_stress': both(data.round1_stress),
          'cal': data.round1_observations('cal')}

    pages = sorted({o['inst'] for o in raw['dev2']})
    cal_pages = data.pages('cal')
    tr = T.tr(T.com_cells, pages)
    tr_all = {**tr, **T.tr(T.com_cells, cal_pages)}
    tr_dsu = T.tr(T.dsu_cells, sorted(T.dsu_cells))
    unit = lambda p: data.group[p]
    unit_dsu = lambda p: T.dsu_group[p]
    groups = {data.group[p] for p in pages}
    log(f'dev2 {len(pages)} pages, {len(groups)} groups; cal {len(cal_pages)} pages; dsu {len(T.dsu_cells)} pages')

    readers_ = list(config.READERS) + ['rec_server']
    specs = {  # name -> (school-1 observations, DSU observations, DSU control-arm observations, time axis)
        'auto': (normalised, normalised, composed, timeaxis.apply),
        'noroman': (composed, composed, composed, timeaxis.apply),
        'oldaxis': (normalised, normalised, composed, None),
        'manual': (manual, manual, adapter, timeaxis.apply)}
    cv, cv_hard, dsu, dsu_hard, record = {}, {}, {}, {}, {}
    for name, (com, target, control, axis) in specs.items():
        arms2.AXIS = axis
        log('=== variant', name)
        obs, hard = com['dev2'], com['dev2_stress']
        teachers = arms2.teacher_strings(obs)
        pairs_of = lambda keys, o=obs: data.channel_pairs(o, {k[0] for k in keys}, readers_)
        cv[name], cv_hard[name], folds_info = pipeline.cross_validate(
            obs, tr, unit, folds(groups), pairs_of, readers_, teachers, lambda *a: None, r1['dev2'],
            (hard, r1['dev2_stress']))
        log('  5 folds done')
        keys = {pipeline.key_of(o) for o in obs}
        model = pipeline.fit(obs, keys, tr, pairs_of(keys), readers_, teachers, lambda *a: None, r1['dev2'])
        union = obs + com['cal']
        cal_preds = pipeline.apply(model, union, arms2.teacher_strings(union), r1['dev2'] + r1['cal'])
        cal_keys = {pipeline.key_of(o) for o in com['cal']}
        thresholds = {n: pipeline.threshold({n: {k: v for k, v in cal_preds[n].items() if k in cal_keys}},
                                            tr_all, unit, n) for n in pipeline.GATED_ALL}
        log('  thresholds (cal)', {k: round(v, 3) for k, v in thresholds.items()})
        for part, store in (('dsu', dsu), ('dsu_stress', dsu_hard)):
            preds = pipeline.apply(model, target[part], arms2.teacher_strings(target[part]), control[part])
            for n in pipeline.GATED_ALL:
                for events in preds[n].values():
                    pipeline.accept(events, thresholds[n])
            store[name] = preds
        log('  DSU transfer done')
        record[name] = {'thresholds': thresholds, 'min_height': model['min_height'], 'params': model['params'], 'order': model['order'],
                        'folds': folds_info}
    arms2.AXIS = None

    report = {'iter': args.iter, 'note': args.note, 'margin_threshold': layout_auto.MARGIN, 'roles_used': info,
              'models': record}
    report['dev2'] = summarise({n: cv[n] for n in cv}, tr, unit, config.CONDITIONS)
    report['dsu'] = summarise(dsu, tr_dsu, unit_dsu, config.CONDITIONS)
    for label, store, t, u in (('dev2_stress', cv_hard, tr, unit), ('dsu_stress', dsu_hard, tr_dsu, unit_dsu)):
        report[label] = {}
        for c in stress.CONDITIONS:
            part = {n: {a: {k: v for k, v in p[a].items() if k[2] == c} for a in pipeline.TABLE}
                    for n, p in store.items()}
            report[label][c] = summarise(part, t, u, (c,))
    for label in ('dev2', 'dsu'):
        show(label, report[label])
    for label in ('dev2_stress', 'dsu_stress'):
        for c in stress.CONDITIONS:
            show(f'{label} {c}', report[label][c])
    report['dev2_accepted_errors'] = accepted_errors(cv['auto']['M4'], tr, T.com_cells)
    log('accepted errors', report['dev2_accepted_errors']['by_type'])
    report['min_height'] = {n: m.get('min_height') for n, m in record.items()}
    report['text_height'] = {n: [round(min(o['text_height'] for o in p), 1),
                                 sorted(o['text_height'] for o in p)[len(p) // 2]] for n, p in composed.items()}
    report['roman_changes'] = {k: sorted(v) for k, v in seen.items()}

    # arm V (cached model output): roman normalisation only
    vlm_out = {**vlm.load(config.CACHE / 'vlm_dev_trivia_v1.jsonl'), **vlm.load(config.CACHE / 'vlm_T1_round1.jsonl')}
    report['V'] = {}
    for label, items, t, u, cache in (
            ('dev2', observe_i5.pools(data)['dev2'], tr, unit, vlm_out),
            ('dsu', observe_i5.dsu_items(config.CONDITIONS), tr_dsu, unit_dsu,
             vlm.load(config.CACHE / 'ext_dsu' / 'vlm.jsonl'))):
        got = [(p, c, path) for p, _, c, path in items if path in cache]
        for suffix, fix in (('', roman.normalise), ('-noroman', lambda x: x)):
            pred = {}
            for p, c, path in got:
                events = vlm_events.from_otsl(cache[path]['text'])
                for e in events:
                    e.update(course=fix(e['course']), venue=fix(e['venue']), eligible=True)
                pred[p, 0, c] = events
            used = {f'{p}/0' for p, _, _ in got}
            report['V'][label + suffix] = {'images': len(got),
                                           'table': experiment.table_for(pred, {k: t[k] for k in used}, None, u)[0]}
            log('V', label + suffix, len(got), 'F1', report['V'][label + suffix]['table'].get('all', {}).get('F1'))

    log('roles and stability')
    report['roles'] = {}
    for label, pool, cells in (('dev2', raw['dev2'], T.com_cells), ('dsu', raw['dsu'], T.dsu_cells)):
        report['roles'][label] = {'full': role_table(pool, cells), 'stability': stability(pool, cells)}
    for label, pool, cells in (('cal', raw['cal'], T.com_cells), ('dev2_stress', raw['dev2_stress'], T.com_cells),
                               ('dsu_stress', raw['dsu_stress'], T.dsu_cells)):
        report['roles'][label] = {'full': role_table(pool, cells)}
    out_file.write_text(json.dumps(report, indent=1), encoding='utf-8')
    log('written', out_file)


if __name__ == '__main__':
    main()
