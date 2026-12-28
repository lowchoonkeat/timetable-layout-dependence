"""Round 10, method S, DEVELOPMENT only (results/rounds.md, "Round 10: S"). Nothing here is frozen.

    exp_s.py run                       (.venv)  12 configurations on the development data -> results/dev_s.json
    exp_s.py synth                     (.venv)  the adapter on synthetic re-renderings (CPU) -> results/dev_s_adapter.json
    exp_s.py observe NAME PDF... [--no-adapter]   observations of the clean pages of new PDFs through the wide-input
                                                  adapter (CPU recognisers; --gpu uses the GPU ones) -> cache/s10/obs/

Everything is computed from saved observations, saved model output and the frozen round-8 model; no image is read
and no GPU is used by `run`. Set STAIR_AUTO_CACHE first.
"""
import hashlib
import json
import pickle
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import exp_h
import exp_h_final
from stairauto import config

WORK = config.CACHE / 's10'
OUT = config.RESULTS / 'dev_s.json'
H_NAME = 'signature/0.6/0.3/any'                       # the frozen round-9 configuration
SCHOOLS = ('COMSATS', 'DSU', 'TARUMT', 'Bahria', 'AUCSE')
SETS = {'dev2': ('dev2',), 'dev26': ('dev26',), 'dsu': ('dsu',), 'devT': ('devT202305', 'devT202205'),
        'bahria': ('bahria',), 'aucse': ('aucse',), 'tarumt202601': ('tarumt',)}
SCHOOL_OF = {'dev2': 'COMSATS', 'dev26': 'COMSATS', 'dsu': 'DSU', 'devT202305': 'TARUMT', 'devT202205': 'TARUMT',
             'bahria': 'Bahria', 'aucse': 'AUCSE', 'tarumt': 'TARUMT'}
# the 12 configurations, all fixed before the first S score
CONFIGS = {
    1: {'group': 'batch', 'terms': 'E'},
    2: {'group': 'batch', 'terms': 'SDR'},
    3: {'group': 'batch', 'terms': 'EU'},
    4: {'group': 'batch', 'terms': 'EUSDRK'},
    5: {'group': 'batch', 'terms': 'EUSDRK', 'fallback': True},
    6: {'group': 'template', 'terms': 'EU'},
    7: {'group': 'template', 'terms': 'SDR'},
    8: {'group': 'template', 'terms': 'EUSDRK'},
    9: {'group': 'template', 'terms': 'EUSDRK', 'fallback': True},
    10: {'group': 'batch', 'terms': 'SDRK'},
    11: {'group': 'batch', 'terms': 'EUSDRK', 'withhold': 0.5},
    12: {'group': 'batch', 'terms': 'SDR', 'fallback': True},
}
TIE = 0.002                                            # 0.2 F1 points, as in round 8
log = lambda *a: print(*a, flush=True)
pct = lambda x: '-' if x is None else f'{100 * x:.2f}'


def simplicity(n):
    c = CONFIGS[n]
    return c['group'] == 'template', 'withhold' in c, c.get('fallback', False), len(c['terms']), n


def load_batches():
    """{name: raw observations (clean), model events, reference, unit of the bootstrap}."""
    from stairauto import obs_i8, vlm_events
    d = json.loads((exp_h.WORK / 'dev_pages.json').read_text(encoding='utf-8'))
    rows = exp_h.model_rows()
    out = {}
    for s in ('dev2', 'dev26', 'dsu', 'devT'):
        items = {i[0]: tuple(i) for i in d['items'][s]}
        if s != 'devT':
            parts = {s: json.loads((config.CACHE / 'auto_i8' / 'h_dev' / f'raw_{s}.json').read_text(encoding='utf-8'))}
        else:                                          # each TAR UMT session is its own batch
            parts = {}
            for session in ('202305', '202205'):
                full = json.loads((config.CACHE / 'auto_i8' / 'h_final' / f'raw_devT_{session}.json')
                                  .read_text(encoding='utf-8'))
                parts['devT' + session] = sorted((o for o in full if o['inst'] in items), key=lambda o: o['inst'])
        for name, raw in parts.items():
            out[name] = {
                'raw': raw,
                'vlm': {(o['inst'], o['page']): vlm_events.from_json(rows[items[o['inst']][3]]['text']) for o in raw},
                'truth': {f"{o['inst']}/0": d['truth'][s][f"{o['inst']}/0"] for o in raw},
                'unit': {o['inst']: str(d['group'][s][str(o['inst'])]) for o in raw}}
    for name in ('bahria', 'aucse', 'tarumt'):
        base = exp_h_final.base_of(name)
        rows_n = exp_h_final.rows_of(name, base)
        truth, unit = exp_h_final.reference(name, base)
        units = {p: str(unit(p)) for p in base['pages']}
        if name == 'bahria':                           # 13 source files
            units = {p: u.rsplit(':', 1)[0] for p, u in units.items()}
        out[name] = {'raw': base['raw'], 'truth': truth, 'unit': units, 'saved': base['preds'],
                     'vlm': {(p, 0): vlm_events.from_json(rows_n[p]['text']) for p in base['pages']}}
    return out


# ---------------------------------------------------------------- one pass of the frozen method on given roles

def run_roles(frozen, raw, records, best, repair):
    """-> {'M3': pages, 'M4': pages (accepted by the frozen thresholds)} or None when no cell has roles."""
    from stairauto import arms2, obs_i8, pipeline, roles_i8, roman, teacher_fix
    if all(x is None for x in best):
        return None
    composed = roles_i8.apply_roles(raw, records, best, roles_i8.ranged(raw))
    obs_i8.mark_shapes(composed, raw)
    for o in composed:
        o['vocab_group'] = 'batch'
    obs = roman.apply(composed)
    teachers = (teacher_fix if repair else arms2).teacher_strings(obs)
    preds = pipeline.apply(frozen['model'], obs, teachers)
    for events in preds['M4'].values():
        pipeline.accept(events, frozen['thresholds']['M4'])
    plain = arms2.teacher_strings(obs)
    return {'M3': preds['M3'], 'M4': preds['M4'], 'teachers': len(plain), 'removed_by_repair': len(plain - teachers)}


def key_of_job(name, best, repair):
    return hashlib.sha256(repr((name, [None if x is None else (x['course'], x['venue'], tuple(x['teacher']))
                                       for x in best], repair)).encode()).hexdigest()[:20]


def work(job):
    name, raw, records, best, repair, path = job
    frozen = exp_h_final.setup()
    path.write_bytes(pickle.dumps(run_roles(frozen, raw, records, best, repair)))
    return path.name


def assemble(batch, records, source, result):
    """S output: a cell with the pipeline's roles gives its M4 events, a cell with the model's roles its M3 events."""
    empty = {(o['inst'], o['page'], o['condition']): [] for o in batch['raw']}
    if result is None:
        return empty
    boxes, it = {}, iter(source)
    for o in batch['raw']:
        for c in o['events']:
            boxes[o['inst'], o['page'], tuple(c['box'])] = next(it)
    out = empty
    for k in out:
        for arm, wanted in (('M4', 'M4'), ('M3', 'H')):
            out[k] = out[k] + [e for e in result[arm].get(k, []) if boxes[k[0], k[1], tuple(e['box'])] == wanted]
    return out


# ---------------------------------------------------------------- reference side

def counts_of(preds, batch):
    from stairauto import experiment
    unit = lambda p: batch['unit'][p]
    units = sorted({unit(k[0]) for k in preds})
    per = experiment.table_for(preds, batch['truth'], None, unit, ('clean',))[1]
    return {u: {'TP': c.get('tp', 0), 'FP': c.get('fp', 0), 'FN': c.get('ref', 0) - c.get('tp', 0)}
            for u, c in zip(units, per)}


def total(counts):
    t = {x: sum(c[x] for c in counts) for x in ('TP', 'FP', 'FN')}
    accepted, reference = t['TP'] + t['FP'], t['TP'] + t['FN']
    return {**t, 'F1': 2 * t['TP'] / (accepted + reference) if accepted + reference else 0.0,
            'coverage': accepted / reference if reference else None,
            'selective_risk': t['FP'] / accepted if accepted else None}


def pooled(per_batch, names):
    return total([c for n in names for c in per_batch[n].values()])


def school_scores(per_batch):
    return {s: pooled(per_batch, [n for n in per_batch if SCHOOL_OF[n] == s]) for s in SCHOOLS}


def right_share(records, best, members, truth):
    """Share of a group's cells (pages with reference events) whose course and venue strings are in the page's reference."""
    from stairauto.roles_vlm import norm, similarity
    n = good = 0
    for i in members:
        ref = truth.get(f'{records[i]["page"][0]}/0', [])
        if not ref:
            continue
        n += 1
        x = best[i]
        good += x is not None and all(any(similarity(norm(records[i]['value'].get(x[f], '')), norm(e[f])) >= 0.8
                                          for e in ref) for f in ('course', 'venue'))
    return (good / n if n else None), n


def synth(pages_per_school=4):
    """The adapter on synthetic re-renderings of development pages, CPU recognisers: M0 and M4 with and without it."""
    out_file = config.RESULTS / 'dev_s_adapter.json'
    if out_file.exists():
        raise SystemExit(f'{out_file} exists; results are never overwritten')
    import random
    import run_ext_i8 as ext
    from stairauto import experiment, wide_input, wide_synth
    frozen = exp_h_final.setup()
    d = json.loads((exp_h.WORK / 'dev_pages.json').read_text(encoding='utf-8'))
    pages = []
    for s in ('dev2', 'dev26', 'dsu'):
        usable = [k for k, v in sorted(d['truth'][s].items()) if len(wide_synth.place(v)[2]) >= 6]
        pages += [(s, k) for k in sorted(random.Random(0).sample(usable, min(pages_per_school, len(usable))))]
    folder = WORK / 'synth'
    folder.mkdir(parents=True, exist_ok=True)
    result = {'note': 'SYNTHETIC re-renderings of development references; says nothing beyond these drawings',
              'pages': pages, 'variants': {}}
    for variant in wide_synth.VARIANTS:
        items, truth = [], {}
        for n, (s, k) in enumerate(pages):
            path = folder / f'{variant}_{n:02d}.png'
            truth[f'{n}/0'] = wide_synth.render(d['truth'][s][k], variant, path)
            items.append((n, 0, 'clean', str(path)))
        cache = folder / f'raw_{variant}.json'
        if cache.exists():
            plain = json.loads(cache.read_text(encoding='utf-8'))
        else:
            plain = wide_input.observe(items, variant, 's10', log, adapter=False, cpu=True)
            cache.write_text(json.dumps(plain), encoding='utf-8')
        wide = wide_input.adapt(plain, cpu=True)
        entry = {'reference_events': sum(map(len, truth.values())),
                 'pages_changed': sum(a is not b for a, b in zip(plain, wide)),
                 'identical_when_not_triggered': all(a is b or 'adapted' in b for a, b in zip(plain, wide))}
        for name, raw in (('off', plain), ('on', wide)):
            info, preds = ext.predict(frozen, raw)
            for arm in ('M0', 'M4'):
                pred = preds[arm] if preds else {(o['inst'], 0, 'clean'): [] for o in raw}
                r = experiment.table_for(pred, truth, None, lambda p: p, ('clean',))[0]['all']
                entry[f'{arm}_adapter_{name}'] = {x: r[x] for x in ('F1', 'TP', 'FP', 'FN', 'coverage',
                                                                   'selective_risk', 'field_accuracy')}
        result['variants'][variant] = entry
        log(variant, 'changed', entry['pages_changed'], {a: pct(entry[a]['F1']) for a in entry if a.startswith('M')},
            {f: pct(v) for f, v in entry['M0_adapter_on']['field_accuracy'].items()})
    out_file.write_text(json.dumps(result, indent=1), encoding='utf-8')
    log('written', out_file)


def run():
    if OUT.exists():
        raise SystemExit(f'{OUT} exists; results are never overwritten')
    import run_ext_i8 as ext
    from stairauto import metrics, select_s
    t0 = time.time()
    frozen = exp_h_final.setup()
    (WORK / 'runs').mkdir(parents=True, exist_ok=True)
    batches = load_batches()
    h_config = exp_h.CONFIGS[H_NAME]
    props = {n: select_s.proposals(b['raw'], b['vlm'], frozen['margin'], h_config) for n, b in batches.items()}

    chosen, jobs = {}, {}
    def want(name, best, repair):
        key = key_of_job(name, best, repair)
        path = WORK / 'runs' / f'{key}.pkl'
        if not path.exists():
            jobs[key] = (name, batches[name]['raw'], props[name][0], best, repair, path)
        return path
    for n in batches:
        records, p, where, _ = props[n]
        for c, cfg in CONFIGS.items():
            best, source, decisions = select_s.select(records, p, where, cfg)
            chosen[c, n] = {'best': best, 'source': source, 'decisions': decisions,
                            'repair': want(n, best, True), 'plain': want(n, best, False)}
        for s in select_s.SOURCES:                     # checks: all-M4 and all-H
            chosen[s, n] = {'best': p[s], 'source': [s if x is not None else None for x in p[s]],
                            'repair': want(n, p[s], True), 'plain': want(n, p[s], False)}
    log(len(jobs), 'passes of the method to run')
    with ProcessPoolExecutor(5) as pool:
        for i, name in enumerate(pool.map(work, jobs.values()), 1):
            log(f'  pass {i}/{len(jobs)} [{time.time() - t0:.0f}s]')

    def s_preds(c, n, repair=True):
        x = chosen[c, n]
        result = pickle.loads(x['repair' if repair else 'plain'].read_bytes())
        return assemble(batches[n], props[n][0], x['source'], result), result

    # ---------- baselines
    base = {a: {} for a in ('M0', 'M2b', 'M4', 'M4_repair', 'H')}
    repair_info, saved_check = {}, {}
    for n, b in batches.items():
        info, preds = ext.predict(frozen, b['raw'])
        empty = {(o['inst'], o['page'], o['condition']): [] for o in b['raw']}
        h, _ = exp_h.predict_h(frozen, b['raw'], b['vlm'], h_config)
        for a in ('M0', 'M2b', 'M4'):
            base[a][n] = counts_of(preds[a] if preds else empty, b)
        base['H'][n] = counts_of(h, b)
        fixed, result = s_preds('M4', n)
        base['M4_repair'][n] = counts_of(fixed, b)
        repair_info[n] = {'teacher_strings': result['teachers'], 'removed': result['removed_by_repair']} if result else {}
        # all-M4 and all-H without repair must be the arms M4 and H themselves
        for s, arm in (('M4', 'M4'), ('H', 'H')):
            again = counts_of(s_preds(s, n, repair=False)[0], b)
            assert again == base[arm][n], (n, s)
        if 'saved' in b:
            saved_check[n] = {a: counts_of(b['saved'][a], b) == base[a][n] for a in ('M0', 'M4')}
        log('baselines', n, {a: pct(total(base[a][n].values())['F1']) for a in base},
            'repair removed', repair_info[n].get('removed'), 'of', repair_info[n].get('teacher_strings'))

    # hindsight best of M4 and H per unit (uses the reference: an upper bound only)
    f1 = lambda c: total([c])['F1']
    base['best_of_M4_H'] = {n: {u: max((base['M4'][n][u], base['H'][n][u]), key=f1) for u in base['M4'][n]}
                            for n in batches}

    # ---------- configurations
    configs = {}
    for c, cfg in CONFIGS.items():
        per = {n: counts_of(s_preds(c, n)[0], batches[n]) for n in batches}
        schools = school_scores(per)
        configs[c] = {'config': cfg, 'schools': schools, 'per_batch': per,
                      'sets': {s: pooled(per, names) for s, names in SETS.items()},
                      'mean_F1': sum(x['F1'] for x in schools.values()) / len(schools)}
        log('config', c, cfg, 'mean', pct(configs[c]['mean_F1']),
            {s: pct(x['F1']) for s, x in schools.items()})

    def pick(schools):
        value = {c: sum(configs[c]['schools'][s]['F1'] for s in schools) / len(schools) for c in CONFIGS}
        best = max(value.values())
        return min((c for c in CONFIGS if value[c] >= best - TIE), key=simplicity), value

    selected, _ = pick(SCHOOLS)
    loso = {}
    for held in SCHOOLS:
        c, value = pick([s for s in SCHOOLS if s != held])
        loso[held] = {'config': c, 'train_mean_F1': value[c], 'held_out': configs[c]['schools'][held]}
    used = sorted({selected, *(x['config'] for x in loso.values())})
    plain = {c: {n: counts_of(s_preds(c, n, repair=False)[0], batches[n]) for n in batches} for c in used}
    for held, x in loso.items():
        x['held_out_without_repair'] = school_scores(plain[x['config']])[held]

    arms = {**base, 'S': configs[selected]['per_batch'], 'S_without_repair': plain[selected]}
    table = {a: {'sets': {s: pooled(v, names) for s, names in SETS.items()}, 'schools': school_scores(v)}
             for a, v in arms.items()}
    for a, x in table.items():
        x['mean_F1_schools'] = sum(y['F1'] for y in x['schools'].values()) / len(SCHOOLS)
    loso_mean = {k: sum(x[k]['F1'] for x in loso.values()) / len(loso)
                 for k in ('held_out', 'held_out_without_repair')}

    # ---------- bootstrap: Bahria by source file, AUCSE by programme; LOSO choice and selected configuration
    boot = {}
    for n, school in (('bahria', 'Bahria'), ('aucse', 'AUCSE')):
        for label, c in (('S', selected), ('S_loso', loso[school]['config'])):
            mine = configs[c]['per_batch'][n]
            for other in ('M4', 'H'):
                rows = lambda x: [{'tp': x[u]['TP'], 'fp': x[u]['FP'], 'ref': x[u]['TP'] + x[u]['FN']}
                                  for u in sorted(x)]
                boot[f'{n}: {label}-{other}'] = {'config': c, 'units': len(mine), **metrics.bootstrap(
                    rows(mine), rows(base[other][n]), metrics.stat_f1, n=10000, seed=0)}

    # ---------- what the selector chose, and where that was wrong (reference used here only)
    choices = {}
    for c in used:
        for n, b in batches.items():
            records, p, where, info = props[n]
            rows = []
            for d in chosen[c, n]['decisions']:
                members = [i for i in range(len(records))
                           if CONFIGS[c]['group'] == 'batch' or where[i] == d['group']]
                right = {s: right_share(records, p[s], members, b['truth']) for s in select_s.SOURCES}
                scored = right['M4'][1]
                other = None if d['chosen'] is None else 'H' if d['chosen'] == 'M4' else 'M4'
                wrong = bool(scored and d['chosen'] and right[other][0] - right[d['chosen']][0] > 0.02)
                rows.append({**d, 'cells_checked': scored,
                             'right_share': {s: right[s][0] for s in right}, 'chose_wrong': wrong})
            m4 = props[n][3]['M4']
            choices[f'{c}/{n}'] = {'groups': rows, 'batch_F1': {a: total(base[a][n].values())['F1']
                                                                for a in ('M4', 'H')},
                                   'M4_templates': [{'slots': t['slots'], 'cells': t['cells'], 'roles': t['roles'],
                                                     'margin': t['margin'], 'withheld': t['withheld']}
                                                    for t in m4['templates']]}

    result = {'note': 'DEVELOPMENT results of round 10; all data seen before', 'H_config': H_NAME,
              'school_of': SCHOOL_OF, 'configs': configs, 'selected': selected, 'loso': loso,
              'loso_mean_F1': loso_mean, 'arms': table, 'bootstrap': boot, 'repair': repair_info,
              'saved_preds_equal': saved_check, 'choices': choices,
              'counts': {a: v for a, v in arms.items()}, 'seconds': time.time() - t0}
    OUT.write_text(json.dumps(result, indent=1), encoding='utf-8')

    log('\nF1 / coverage / selective risk')
    cell = lambda x: f"{pct(x['F1'])}/{pct(x['coverage'])}/{pct(x['selective_risk'])}"
    for part in ('sets', 'schools'):
        log('==', part)
        for a, x in table.items():
            log(f'{a:18s}', '  '.join(f'{s} {cell(y)}' for s, y in x[part].items()))
    log('mean over schools', {a: pct(x['mean_F1_schools']) for a, x in table.items()})
    log('selected', selected, CONFIGS[selected])
    for held, x in loso.items():
        log('LOSO', held, 'config', x['config'], 'train', pct(x['train_mean_F1']), 'held', cell(x['held_out']),
            'without repair', cell(x['held_out_without_repair']))
    log('LOSO mean', {k: pct(v) for k, v in loso_mean.items()})
    for k, v in boot.items():
        log(k, v['config'], v['units'], pct(v['diff']), pct(v['low']), pct(v['high']))
    log('saved predictions equal', saved_check)
    for k, v in choices.items():
        for r in v['groups']:
            log(k, 'group', r['group'], 'cells', r['cells'], 'differ', r['differ'], 'chose', r['chosen'],
                {s: round(x, 3) for s, x in r['score'].items()},
                'right', {s: None if x is None else round(x, 2) for s, x in r['right_share'].items()},
                'WRONG' if r['chose_wrong'] else '')
    log('written', OUT, f'{time.time() - t0:.0f}s')


if __name__ == '__main__':
    if sys.argv[1] == 'run':
        run()
    elif sys.argv[1] == 'synth':
        synth()
    else:
        from stairauto import wide_input
        wide_input.main(sys.argv[2:])
