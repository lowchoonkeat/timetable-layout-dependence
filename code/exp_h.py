"""Round 9, method H, DEVELOPMENT only (dev2, dev26, devT, DSU; clean pages). Not a frozen source.

    exp_h.py pages     (.venv-gpu)  24 pages per development set (the 8 of E3 + 16 with seed 1) -> cache/h/
    exp_h.py read      (.venv-e3)   Qwen3.5-9B with the frozen E3 setting on the pages E3 did not read -> cache/h/
    exp_h.py full      (.venv-gpu)  M0, M4 with the whole candidate pool as batch -> results/dev_h_fullbatch.json
    exp_h.py dev       (.venv-gpu)  observe, run every configuration, baselines, role audit -> results/dev_h.json

Bahria, TAR UMT 202601 and the new schools are never read here.
"""
import hashlib
import json
import os
import random
import sys
from pathlib import Path

from stairauto import config

WORK = config.CACHE / 'h'
OLD_CACHE = os.environ.get('STAIR_AUTO_OLD_CACHE', str(config.CACHE))
PER_SET = 24
SETS = ('dev2', 'dev26', 'devT', 'dsu')
# the six configurations of H, fixed before the first development run; equal means: the first listed wins
CONFIGS = {
    'page/0.8/0.5/any': {'unit': 'page', 'tau': 0.8, 'min_share': 0.5, 'min_cells': 1, 'match': 'any'},
    'signature/0.8/0.5/any': {'unit': 'signature', 'tau': 0.8, 'min_share': 0.5, 'min_cells': 1, 'match': 'any'},
    'page/0.6/0.3/any': {'unit': 'page', 'tau': 0.6, 'min_share': 0.3, 'min_cells': 1, 'match': 'any'},
    'signature/0.6/0.3/any': {'unit': 'signature', 'tau': 0.6, 'min_share': 0.3, 'min_cells': 1, 'match': 'any'},
    'page/0.8/0.5/joint': {'unit': 'page', 'tau': 0.8, 'min_share': 0.5, 'min_cells': 1, 'match': 'joint'},
    'signature/0.8/0.5/joint': {'unit': 'signature', 'tau': 0.8, 'min_share': 0.5, 'min_cells': 1, 'match': 'joint'},
}
AGREE = (0.6, 0.7, 0.8, 0.9, 1.0)          # loosest first
LIMIT = 0.05
log = lambda *a: print(*a, flush=True)
pct = lambda x: '-' if x is None else f'{100 * x:.2f}'


def here(path):
    """Paths saved by earlier rounds point to the old temporary cache; the files are in the project cache now."""
    return str(config.CACHE) + path[len(OLD_CACHE):] if path.startswith(OLD_CACHE) else path


def check_frozen():
    """freeze_i8 with every frozen source unchanged (files added later are not part of it)."""
    frozen = json.loads((config.RESULTS / 'freeze_i8.json').read_text(encoding='utf-8'))
    changed = [n for n, h in frozen['sources'].items()
               if hashlib.sha256((config.ROOT / n).read_bytes()).hexdigest() != h]
    if changed:
        raise SystemExit(f'frozen sources changed: {changed}')
    return frozen


def pages():
    from stairauto import data8, r2data, realpages, ref_dsu_generic
    target = WORK / 'dev_pages.json'
    if target.exists():
        raise SystemExit(f'{target} exists')
    e3 = json.loads((config.CACHE / 'e3' / 'dev_truth.json').read_text(encoding='utf-8'))
    data = data8.Data8(log)
    pool = {}
    pool['dev2'] = [i for n in ('dev', 'T1') for i in realpages.render(data.pages(n), n, r2data.TAG) if i[2] == 'clean']
    dev26, devT = set(data.dev26), set(data.devT)
    pool['dev26'] = [i for i in data8.data7.c26_items(('clean',)) if i[0] in dev26]
    pool['devT'] = [i for s in data8.SESSIONS for i in data8.t_items(s, ('clean',))
                    if i[0] in devT and data.parsed[i[0]][0]]
    run = json.loads((config.RESULTS / 'results_EXT_smoke_i8_dsu.json').read_text(encoding='utf-8'))
    parsed = ref_dsu_generic.parse(run['pdfs'])
    images = config.CACHE / 'ext_i8' / 'smoke_i8_dsu' / 'images'
    pool['dsu'] = [(p, 0, 'clean', str(images / f'{p:03d}_0_clean.png')) for p in sorted(parsed) if parsed[p]['events']]
    items, truth, group = {}, {}, {}
    for s in SETS:
        kept = [(*i[:3], here(i[3])) for i in e3['items'][s]]
        rest = sorted(tuple(i) for i in pool[s] if i[0] not in {k[0] for k in kept})
        more = random.Random(1).sample(rest, min(PER_SET - len(kept), len(rest)))
        items[s] = sorted(kept + more)
        for i in items[s]:
            assert Path(i[3]).exists(), i[3]
        if s == 'dsu':
            truth[s] = {f'{i[0]}/0': [{f: e[f] for f in config.FIELDS} for e in parsed[i[0]]['events']] for i in items[s]}
            group[s] = {i[0]: parsed[i[0]]['group'] for i in items[s]}
        else:
            t = data.truth([i[0] for i in items[s]])
            truth[s] = {f'{i[0]}/0': t[f'{i[0]}/0'] for i in items[s]}
            group[s] = {i[0]: data.group[i[0]] for i in items[s]}
        for k, v in e3['truth'][s].items():
            if truth[s][k] != v:     # E3 merged DSU's page numbers into one dictionary with the other sets'
                assert s != 'dsu' and int(k.split('/')[0]) in {i[0] for i in e3['items']['dsu']}, (s, k)
                log(f'E3 development reference of {s} page {k} was DSU\'s page of the same number; corrected here')
    WORK.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps({'items': items, 'truth': truth, 'group': group,
                                  'e3_pages': {s: [i[0] for i in e3['items'][s]] for s in SETS},
                                  'pool': {s: len(pool[s]) for s in SETS}}, indent=1), encoding='utf-8')
    read = {here(json.loads(x)['path']) for x in open(config.CACHE / 'e3' / 'qwen35_short_2000_dev.jsonl', encoding='utf-8')}
    new = [i[3] for s in SETS for i in items[s] if i[3] not in read]
    (WORK / 'qwen_new.json').write_text(json.dumps(new, indent=1), encoding='utf-8')
    log({s: len(v) for s, v in items.items()}, 'pool', {s: len(pool[s]) for s in SETS}, 'to read', len(new))


def read():
    import torch
    import transformers
    import exp_e3_read
    import exp_vlm_e2
    quant = transformers.BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4',
                                            bnb_4bit_compute_dtype=torch.bfloat16)
    exp_e3_read.generate(exp_e3_read.paths_of(WORK / 'qwen_new.json'), WORK / 'qwen35_short_2000_devh.jsonl',
                         exp_e3_read.QWEN35, 'Qwen3_5ForConditionalGeneration', exp_vlm_e2.PROMPTS['short'], 2000,
                         quant=quant, patch=32, template={'enable_thinking': False})


def model_rows():
    rows = {}
    for f in (config.CACHE / 'e3' / 'qwen35_short_2000_dev.jsonl', WORK / 'qwen35_short_2000_devh.jsonl'):
        for r in map(json.loads, open(f, encoding='utf-8')):
            rows[here(r['path'])] = r
    return rows


def predict_h(frozen, raw, vlm, cfg):
    """-> (H predictions = arm M3 on the roles from the model, info)."""
    from stairauto import arms2, obs_i8, pipeline, roles_vlm, roman
    composed, info = roles_vlm.compose(raw, vlm, cfg)
    empty = {(o['inst'], o['page'], o['condition']): [] for o in raw}
    if not info['cells_with_roles']:
        return empty, info
    obs_i8.mark_shapes(composed, raw)
    for o in composed:
        o['vocab_group'] = 'batch'
    obs = roman.apply(composed)
    preds = pipeline.apply(frozen['model'], obs, arms2.teacher_strings(obs))
    return {**empty, **preds['M3']}, info


def audit(info, truth, tau=0.8):
    """Share of cells with roles whose course / venue slot string is a course / venue of the page's reference."""
    from stairauto.roles_vlm import norm, similarity
    n = c = v = both = 0
    for r, x in zip(info['records'], info['best']):
        if x is None:
            continue
        ref = truth.get(f'{r["page"][0]}/0', [])
        if not ref:
            continue
        ok_c = any(similarity(norm(r['value'].get(x['course'], '')), norm(e['course'])) >= tau for e in ref)
        ok_v = any(similarity(norm(r['value'].get(x['venue'], '')), norm(e['venue'])) >= tau for e in ref)
        n, c, v, both = n + 1, c + ok_c, v + ok_v, both + (ok_c and ok_v)
    units = [u for u in info['units']]
    return {'cells': info['cells'], 'cells_with_roles': info['cells_with_roles'], 'cells_checked': n,
            'course': c / n if n else None, 'venue': v / n if n else None, 'both': both / n if n else None,
            'units': len(units), 'units_decided': sum(u['decided'] for u in units),
            'withheld': {w: sum(u['why'] == w for u in units) for w in sorted({u['why'] for u in units if u['why']})}}


def swap_check(info, vlm, cfg):
    """Code check only: exchange the two chosen slot names in every other page's records and decide again; the
    course and venue strings of every cell must not change."""
    from stairauto import roles_vlm
    records, best = info['records'], info['best']
    pages_ = sorted({r['page'] for r, x in zip(records, best) if x})
    rng = random.Random(0)
    picked = set(rng.sample(pages_, len(pages_) // 2))
    changed = []
    swaps = {}                                       # one exchange per page: the commonest decided pair
    for p in picked:
        pairs = [(x['course'], x['venue']) for r, x in zip(records, best) if x and r['page'] == p]
        swaps[p] = max(sorted(set(pairs)), key=pairs.count)
    for r in records:
        if r['page'] in picked:
            a, b = swaps[r['page']]
            move = {a: b, b: a}
            r = {**r, 'value': {move.get(s, s): v for s, v in r['value'].items()}}
        changed.append(r)
    again, _ = roles_vlm.decide(changed, vlm, cfg)
    total = same = 0
    for r, s, x, y in zip(records, changed, best, again):
        if r['page'] not in picked:
            continue
        before = None if x is None else (r['value'].get(x['course']), r['value'].get(x['venue']))
        after = None if y is None else (s['value'].get(y['course']), s['value'].get(y['venue']))
        total += 1
        same += before == after
    return {'pages_swapped': len(picked), 'cells': total, 'same_strings': same}


def dev():
    out_file = config.RESULTS / 'dev_h.json'
    if out_file.exists():
        raise SystemExit(f'{out_file} exists; results are never overwritten')
    import exp_vlm_e2
    import run_ext_i8 as ext
    from stairauto import arms2, experiment, obs_i8, pipeline, roles_vlm, timeaxis, vlm_events
    frozen = check_frozen()
    pipeline.shape_on()
    arms2.AXIS = timeaxis.apply
    data = json.loads((WORK / 'dev_pages.json').read_text(encoding='utf-8'))
    rows = model_rows()
    result = {'configs': CONFIGS, 'agree_levels': AGREE, 'pages': {s: [i[0] for i in data['items'][s]] for s in SETS},
              'sets': {}}
    sets = {}
    for s in SETS:
        items = [tuple(i) for i in data['items'][s]]
        raw = obs_i8.observe(items, s, 'h_dev', log)
        truth, group = data['truth'][s], data['group'][s]
        vlm = {(i[0], i[1]): vlm_events.from_json(rows[i[3]]['text']) for i in items}
        sets[s] = raw, truth, vlm, (lambda g: lambda p: g[str(p)])(group)
    score = lambda pred, s: experiment.table_for(pred, sets[s][1], None, sets[s][3], ('clean',))[0]['all']
    keep = lambda r: {k: r[k] for k in ('F1', 'TP', 'FP', 'FN', 'coverage', 'selective_risk')}

    kept = {}
    for s, (raw, truth, vlm, unit) in sets.items():
        info_m, preds = ext.predict(frozen, raw)
        whole = {(o['inst'], o['page'], 'clean'): exp_vlm_e2.events_of(rows[o['path']]['text']) for o in raw}
        entry = {'pages': len(raw), 'pages_without_grid': sum(not o['layout_ok'] for o in raw),
                 'reference_events': sum(map(len, truth.values())), 'M4_withheld': info_m['withheld'], 'arms': {}}
        for arm in ('M0', 'M4'):
            entry['arms'][arm] = keep(score(preds[arm] if preds else {k: [] for k in whole}, s))
        entry['arms']['qwen'] = keep(score(whole, s))
        result['sets'][s] = entry
        for name, cfg in CONFIGS.items():
            h, info = predict_h(frozen, raw, vlm, cfg)
            entry.setdefault('H', {})[name] = {**keep(score(h, s)), 'audit': audit(info, truth),
                                               'swap_check': swap_check(info, vlm, cfg)}
            kept[name, s] = h
            log(s, name, pct(entry['H'][name]['F1']), entry['H'][name]['audit'], entry['H'][name]['swap_check'])
    means = {name: sum(result['sets'][s]['H'][name]['F1'] for s in SETS) / len(SETS) for name in CONFIGS}
    chosen = max(CONFIGS, key=lambda n: means[n])
    result['H_mean_F1'], result['chosen'] = means, chosen

    table = {}
    for tau in AGREE:
        per = {s: keep(score(roles_vlm.agree(kept[chosen, s], sets[s][2], tau), s)) for s in SETS}
        risks = [x['selective_risk'] for x in per.values() if x['selective_risk'] is not None]
        table[str(tau)] = {'sets': per, 'mean_F1': sum(x['F1'] for x in per.values()) / len(per),
                           'meets_limit': all(r <= LIMIT for r in risks)}
    result['H_agree'] = table
    result['chosen_agree'] = next((tau for tau in AGREE if table[str(tau)]['meets_limit']), None)
    out_file.write_text(json.dumps(result, indent=1), encoding='utf-8')
    for s in SETS:
        log('==', s, {a: (pct(r['F1']), pct(r['coverage']), pct(r['selective_risk']))
                      for a, r in result['sets'][s]['arms'].items()})
    log('H mean F1', {n: pct(v) for n, v in means.items()}, 'chosen', chosen)
    for tau, row in table.items():
        log('agree', tau, row['meets_limit'], {s: (pct(r['F1']), pct(r['coverage']), pct(r['selective_risk']))
                                               for s, r in row['sets'].items()})
    log('chosen agree', result['chosen_agree'])
    log('written', out_file)


def full():
    """M0 and M4 again, with every clean page of the same candidate pool as the batch (the roles and the prior of the
    frozen method see more pages), scored on the same 24 pages. Added after dev(); no configuration depends on it."""
    out_file = config.RESULTS / 'dev_h_fullbatch.json'
    if out_file.exists():
        raise SystemExit(f'{out_file} exists; results are never overwritten')
    import run_ext_i8 as ext
    from stairauto import arms2, data8, experiment, obs_i8, pipeline, r2data, realpages, timeaxis
    frozen = check_frozen()
    pipeline.shape_on()
    arms2.AXIS = timeaxis.apply
    d = json.loads((WORK / 'dev_pages.json').read_text(encoding='utf-8'))
    data = data8.Data8(log)
    dev26, devT = set(data.dev26), set(data.devT)
    pool = {'dev2': [i for n in ('dev', 'T1') for i in realpages.render(data.pages(n), n, r2data.TAG) if i[2] == 'clean'],
            'dev26': [i for i in data8.data7.c26_items(('clean',)) if i[0] in dev26],
            'devT': [i for s in data8.SESSIONS for i in data8.t_items(s, ('clean',))
                     if i[0] in devT and data.parsed[i[0]][0]],
            'dsu': [tuple(i) for i in d['items']['dsu']]}
    missing = 25 - len(pool['dsu'])                                   # DSU: the one page with events not drawn
    images = config.CACHE / 'ext_i8' / 'smoke_i8_dsu' / 'images'
    run = json.loads((config.RESULTS / 'results_EXT_smoke_i8_dsu.json').read_text(encoding='utf-8'))
    from stairauto import ref_dsu_generic
    parsed = ref_dsu_generic.parse(run['pdfs'])
    have = {i[0] for i in pool['dsu']}
    extra = [(p, 0, 'clean', str(images / f'{p:03d}_0_clean.png'))
             for p in sorted(parsed) if parsed[p]['events'] and p not in have]
    assert len(extra) == missing
    pool['dsu'] = sorted(pool['dsu'] + extra)
    result = {}
    for s in SETS:
        raw = obs_i8.observe([tuple(i) for i in pool[s]], f'{s}_full', 'h_dev', log)
        info, preds = ext.predict(frozen, raw)
        keys = [(i[0], i[1], 'clean') for i in d['items'][s]]
        g = d['group'][s]
        result[s] = {'batch_pages': len(raw), 'withheld': info['withheld'], 'arms': {}}
        for arm in ('M0', 'M4'):
            pred = {k: preds[arm][k] if preds else [] for k in keys}
            r = experiment.table_for(pred, d['truth'][s], None, lambda p: g[str(p)], ('clean',))[0]['all']
            result[s]['arms'][arm] = {k: r[k] for k in ('F1', 'TP', 'FP', 'FN', 'coverage', 'selective_risk')}
        log(s, len(raw), {a: (pct(r['F1']), pct(r['coverage']), pct(r['selective_risk']))
                          for a, r in result[s]['arms'].items()})
    out_file.write_text(json.dumps(result, indent=1), encoding='utf-8')
    log('written', out_file)


if __name__ == '__main__':
    {'pages': pages, 'read': read, 'dev': dev, 'full': full}[sys.argv[1]]()
