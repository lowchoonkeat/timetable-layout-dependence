"""Round 9, method H: development with session batches, freeze, the confirmatory test (AUCSE) and the exploratory
runs (Bahria, TAR UMT 202601). Frozen by results/freeze_h.json.

    exp_h_final.py devsessions       (.venv-gpu)  devT by session, six configurations -> results/dev_h_sessions.json
    exp_h_final.py prepare NAME      (.venv-gpu)  dryrun | aucse: render, observe, M0 / M4 predictions
                                                  bahria | tarumt: cached observations and saved M0 / M4 predictions
    exp_h_final.py read NAME         (.venv-e3)   dryrun | aucse: Qwen3.5-9B, frozen E3 setting, on the clean pages
    exp_h_final.py hpred NAME        (.venv-gpu)  H, H-agree 1.0, Qwen events; every arm written to disk
    exp_h_final.py freeze            (.venv-gpu)  results/freeze_h.json
    exp_h_final.py score NAME        (.venv-gpu)  imports the reference, scores the predictions on disk
    exp_h_final.py sums                           results/preds_h/SHA256SUMS.txt

dryrun = the DSU development set through the whole chain (scored pages: the first six), output in the cache only.
"""
import hashlib
import json
import pickle
import re
import sys
import time

import exp_h
from stairauto import config

WORK = config.CACHE / 'h_final'
FREEZE = config.RESULTS / 'freeze_h.json'
SESS = config.RESULTS / 'dev_h_sessions.json'
AUCSE_PDF = '../external-aucse/Summer_School_Timetable_Programmewise_2.pdf'
AUCSE_PAGES = 42
SOURCES = {'bahria': 'bahria2026_i8', 'tarumt': 'tarumt202601_i8'}
DRY_PAGES = list(range(6))
AGREE_DESCRIPTIVE = 1.0
ARMS = ('M0', 'M4', 'M4_cleanbatch', 'qwen', 'H', 'H-agree-1.0')
CODE = ('stairauto/roles_vlm.py', 'exp_h.py', 'exp_h_final.py', 'stairauto/ref_newgrid.py', 'stairauto/ref_aucse.py',
        'stairauto/ref_bahria.py', 'stairauto/realtruth.py', 'stairauto/ref_comsats2026.py', 'exp_e3_read.py',
        'exp_vlm_e2.py', 'ab_test.py', 'run_ext_i8.py', 'run_ext_new.py')
log = exp_h.log
pct = exp_h.pct


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for block in iter(lambda: fh.read(1 << 22), b''):
            h.update(block)
    return h.hexdigest()


def keep(r):
    return {k: r[k] for k in ('F1', 'TP', 'FP', 'FN', 'coverage', 'selective_risk', 'field_accuracy')}


def setup():
    """The frozen round-8 method, switched on as run_ext_i8.main does."""
    import run_ext_i8 as ext
    import run_ext_new
    from stairauto import arms2, pipeline, timeaxis
    frozen = exp_h.check_frozen()                  # instead of ext.load_frozen: files added later are not part of it
    pipeline.shape_on()
    arms2.AXIS = timeaxis.apply
    run_ext_new.table_box = ext.table_box
    return frozen


def put(preds, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise SystemExit(f'{path} exists')
    path.write_text(json.dumps(
        {name: {'|'.join(map(str, k)): [{f: e[f] for f in (*config.FIELDS, 'eligible')} for e in ev]
                for k, ev in pages.items()} for name, pages in preds.items()}), encoding='utf-8')


# ---------------------------------------------------------------- development

def devsessions():
    if SESS.exists():
        raise SystemExit(f'{SESS} exists; results are never overwritten')
    import run_ext_i8 as ext
    from stairauto import data8, experiment, obs_i8, vlm_events
    frozen = setup()
    d = json.loads((exp_h.WORK / 'dev_pages.json').read_text(encoding='utf-8'))
    old = json.loads((config.RESULTS / 'dev_h.json').read_text(encoding='utf-8'))
    rows = exp_h.model_rows()
    truth, group = d['truth']['devT'], d['group']['devT']
    unit = lambda p: group[str(p)]
    score = lambda pred: keep(experiment.table_for(pred, truth, None, unit, ('clean',))[0]['all'])
    scored = {tuple(i)[0]: tuple(i) for i in d['items']['devT']}
    data = data8.Data8(log)
    devT = set(data.devT)
    result = {'note': 'devT: each TAR UMT session is its own batch; scores are the pooled counts of both sessions',
              'configs': exp_h.CONFIGS, 'sessions': {}}
    merged = {a: {} for a in ('M0', 'M4', 'M4_eventpages', *exp_h.CONFIGS)}
    for s, offset in data8.SESSIONS.items():
        items = [i for i in data8.t_items(s, ('clean',)) if i[0] in devT]
        raw = obs_i8.observe(items, f'devT_{s}', 'h_final', log)
        mine = sorted(i for i in scored if offset <= i < offset + 10000)
        keys = [(i, 0, 'clean') for i in mine]
        entry = {'batch_pages': len(raw), 'batch_pages_with_events': sum(bool(data.parsed[o['inst']][0]) for o in raw),
                 'scored_pages': len(mine), 'arms': {}}
        for label, batch in (('', raw), ('_eventpages', [o for o in raw if data.parsed[o['inst']][0]])):
            info, preds = ext.predict(frozen, batch)
            entry['withheld' + label] = info['withheld']
            for arm in (('M0', 'M4') if not label else ('M4',)):
                one = {k: preds[arm][k] if preds else [] for k in keys}
                merged[arm + label].update(one)
                entry['arms'][arm + label] = score(one)
        sub = sorted((o for o in raw if o['inst'] in set(mine)), key=lambda o: o['inst'])
        assert [o['inst'] for o in sub] == mine
        vlm = {(o['inst'], o['page']): vlm_events.from_json(rows[scored[o['inst']][3]]['text']) for o in sub}
        for name, cfg in exp_h.CONFIGS.items():
            h, _ = exp_h.predict_h(frozen, sub, vlm, cfg)
            merged[name].update(h)
            entry['arms'][name] = score(h)
        result['sessions'][s] = entry
        log(s, len(raw), entry['batch_pages_with_events'], {a: pct(r['F1']) for a, r in entry['arms'].items()})
    result['devT'] = {a: score(p) for a, p in merged.items()}
    table = {}
    for name in exp_h.CONFIGS:
        sets = {n: result['devT'][name]['F1'] if n == 'devT' else old['sets'][n]['H'][name]['F1'] for n in exp_h.SETS}
        table[name] = {'sets': sets, 'mean_F1': sum(sets.values()) / len(sets)}
    result['table'] = table
    result['chosen'] = max(exp_h.CONFIGS, key=lambda n: table[n]['mean_F1'])
    SESS.write_text(json.dumps(result, indent=1), encoding='utf-8')
    log('devT', {a: pct(r['F1']) for a, r in result['devT'].items()})
    for n, v in table.items():
        log(n, pct(v['mean_F1']), {s: pct(x) for s, x in v['sets'].items()})
    log('chosen', result['chosen'])


# ---------------------------------------------------------------- freeze

def qwen_identity():
    d = config.CACHE / 'models' / 'Qwen3.5-9B'
    meta = d / '.cache' / 'huggingface' / 'download' / 'config.json.metadata'
    files = {f.name: sha256(f) for f in sorted(d.iterdir())
             if f.is_file() and f.suffix in ('.safetensors', '.json', '.jinja', '.txt')}
    e3 = json.loads((config.RESULTS / 'freeze_e3.json').read_text(encoding='utf-8'))
    return {'revision': meta.read_text(encoding='utf-8').splitlines()[0], 'sha256': files,
            'same_files_as_freeze_e3': files == e3['model_sha256']['qwen']}


def freeze():
    if FREEZE.exists():
        raise SystemExit(f'{FREEZE} exists')
    import pymupdf
    import exp_e3_read
    import exp_vlm_e2
    exp_h.check_frozen()
    with pymupdf.open(AUCSE_PDF) as doc:
        assert len(doc) == AUCSE_PAGES
    chosen = json.loads(SESS.read_text(encoding='utf-8'))['chosen']
    tests = {'aucse': {'pdf': AUCSE_PDF, 'pdf_sha256': sha256(AUCSE_PDF), 'pages': list(range(AUCSE_PAGES))}}
    for school in SOURCES:
        e3 = json.loads((config.RESULTS / f'results_EXT_e3_{school}.json').read_text(encoding='utf-8'))
        tests[school] = {'exploratory': True, 'pages': e3['pages']}
    frozen = {'frozen_at': time.strftime('%Y-%m-%d %H:%M:%S'), 'method': 'H',
              'config_name': chosen, 'config': exp_h.CONFIGS[chosen], 'agree_descriptive_only': AGREE_DESCRIPTIVE,
              'sha256': {n: sha256(config.ROOT / n) for n in CODE},
              'freeze_i8_sha256': sha256(config.RESULTS / 'freeze_i8.json'),
              'dev_h_sessions_sha256': sha256(SESS),
              'qwen': {'model': 'Qwen3.5-9B', 'load': '4-bit nf4, bfloat16', 'prompt_name': 'short',
                       'prompt': exp_vlm_e2.PROMPTS['short'], 'size': 2000, 'patch': 32,
                       'max_new_tokens': exp_e3_read.MAX_NEW, 'enable_thinking': False, **qwen_identity()},
              'bootstrap': {'resamples': 10000, 'seed': 0, 'unit_aucse': 'programme (both weeks)',
                            'unit_explore': 'as E3 (reference group)'},
              'tests': tests}
    FREEZE.write_text(json.dumps(frozen, indent=1), encoding='utf-8')
    log('frozen', sha256(FREEZE), chosen, frozen['qwen']['revision'], frozen['qwen']['same_files_as_freeze_e3'])


def config_for(name):
    """(configuration name, configuration). Everything but the dry run requires the freeze to hold."""
    if name == 'dryrun':
        chosen = json.loads(SESS.read_text(encoding='utf-8'))['chosen']
        return chosen, exp_h.CONFIGS[chosen]
    frozen = json.loads(FREEZE.read_text(encoding='utf-8'))
    changed = [n for n, h in frozen['sha256'].items() if sha256(config.ROOT / n) != h]
    if changed or sha256(config.RESULTS / 'freeze_i8.json') != frozen['freeze_i8_sha256']:
        raise SystemExit(f'the code differs from the frozen one: {changed}')
    if name == 'aucse':
        assert sha256(AUCSE_PDF) == frozen['tests']['aucse']['pdf_sha256']
    return frozen['config_name'], frozen['config']


def pdfs_of(name):
    if name == 'aucse':
        return [AUCSE_PDF]
    run = json.loads((config.RESULTS / 'results_EXT_smoke_i8_dsu.json').read_text(encoding='utf-8'))
    return run['pdfs']


def preds_dir(name):
    return WORK / name / 'preds' if name == 'dryrun' else config.RESULTS / 'preds_h' / name


# ---------------------------------------------------------------- predictions

def prepare(name):
    config_for(name)
    import run_ext_i8 as ext
    import run_ext_new
    from stairauto import obs_i8
    frozen = setup()
    work = WORK / name
    work.mkdir(parents=True, exist_ok=True)
    if (work / 'base.pkl').exists():
        raise SystemExit(f'{work / "base.pkl"} exists')
    info = {}
    if name in SOURCES:
        source = SOURCES[name]
        pages = json.loads((config.RESULTS / f'results_EXT_e3_{name}.json').read_text(encoding='utf-8'))['pages']
        images = config.CACHE / 'ext_i8' / source / 'images'
        paths = {p: str(images / f'{p:03d}_0_clean.png') for p in pages}
        cache = config.CACHE / 'auto_i8' / f'ext_{source}' / 'raw_normal.json'
        if cache.exists():
            raw = [o for o in json.loads(cache.read_text(encoding='utf-8'))
                   if o['condition'] == 'clean' and o['inst'] in paths]
            info['observations'] = 'cached'
        else:
            raw = obs_i8.observe([(p, 0, 'clean', paths[p]) for p in pages], name, 'h_final', log)
            info['observations'] = 'read again'
        raw.sort(key=lambda o: o['inst'])
        assert [o['inst'] for o in raw] == sorted(pages)
        assert all(exp_h.here(o['path']) == paths[o['inst']] for o in raw)
        saved = run_ext_new.load_preds(config.CACHE / 'ext_i8' / source / 'preds_normal.json')
        preds = {a: {(p, 0, 'clean'): saved[a][p, 0, 'clean'] for p in pages} for a in ('M0', 'M4')}
    else:
        pdfs = pdfs_of(name)
        parts = run_ext_new.render(pdfs, work / 'images')
        raw_all = obs_i8.observe(parts['normal'], 'normal', f'ext_h_{name}', log)
        pages = DRY_PAGES if name == 'dryrun' else sorted({i[0] for i in parts['normal']})
        paths = {i[0]: i[3] for i in parts['normal'] if i[2] == 'clean' and i[0] in pages}
        keys = [(p, 0, 'clean') for p in pages]
        preds = {}
        normal_info, normal = ext.predict(frozen, raw_all)
        for a in ('M0', 'M4'):
            preds[a] = {k: normal[a][k] if normal else [] for k in keys}
        clean_all = [o for o in raw_all if o['condition'] == 'clean']
        clean_info, clean = ext.predict(frozen, clean_all)
        preds['M4_cleanbatch'] = {k: clean['M4'][k] if clean else [] for k in keys}
        info.update(withheld=normal_info['withheld'], margin=normal_info.get('margin'),
                    withheld_cleanbatch=clean_info['withheld'], margin_cleanbatch=clean_info.get('margin'),
                    images_in_batch=len(raw_all), pages_in_clean_batch=len(clean_all))
        raw = [o for o in clean_all if o['inst'] in set(pages)]
        raw.sort(key=lambda o: o['inst'])
    with open(work / 'base.pkl', 'wb') as fh:
        pickle.dump({'pages': pages, 'paths': paths, 'raw': raw, 'preds': preds, 'info': info}, fh)
    log(name, 'pages', len(pages), 'without grid', sum(not o['layout_ok'] for o in raw), info)


def base_of(name):
    with open(WORK / name / 'base.pkl', 'rb') as fh:
        return pickle.load(fh)


def read(name):
    config_for(name)
    import torch
    import transformers
    import exp_e3_read
    import exp_vlm_e2
    base = base_of(name)
    quant = transformers.BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4',
                                            bnb_4bit_compute_dtype=torch.bfloat16)
    exp_e3_read.generate([base['paths'][p] for p in base['pages']], WORK / name / 'qwen35_short_2000.jsonl',
                         exp_e3_read.QWEN35, 'Qwen3_5ForConditionalGeneration', exp_vlm_e2.PROMPTS['short'], 2000,
                         quant=quant, patch=32, template={'enable_thinking': False})


def rows_of(name, base):
    """{page: saved model output row}"""
    if name in SOURCES:
        f = config.CACHE / 'e3' / f'qwen35_short_2000_final_{name}.jsonl'
    else:
        f = WORK / name / 'qwen35_short_2000.jsonl'
    rows = {exp_h.here(r['path']): r for r in map(json.loads, open(f, encoding='utf-8'))}
    return {p: rows[base['paths'][p]] for p in base['pages']}


def hpred(name):
    cfg_name, cfg = config_for(name)
    import exp_vlm_e2
    from stairauto import roles_vlm, vlm_events
    frozen = setup()
    base = base_of(name)
    rows = rows_of(name, base)
    vlm = {(p, 0): vlm_events.from_json(rows[p]['text']) for p in base['pages']}
    h, info = exp_h.predict_h(frozen, base['raw'], vlm, cfg)
    preds = dict(base['preds'])
    preds['qwen'] = {(p, 0, 'clean'): exp_vlm_e2.events_of(rows[p]['text']) for p in base['pages']}
    preds['H'] = h
    preds['H-agree-1.0'] = roles_vlm.agree(h, vlm, AGREE_DESCRIPTIVE)
    out = preds_dir(name) / 'preds.json'
    put(preds, out)
    with open(WORK / name / 'h_info.pkl', 'wb') as fh:
        pickle.dump({'config': cfg_name, 'info': info}, fh)
    log(name, cfg_name, 'cells', info['cells'], 'with roles', info['cells_with_roles'], '->', out)


# ---------------------------------------------------------------- evaluation side

def reference(name, base):
    """-> (truth, unit of the bootstrap). Imported only after the predictions are on disk."""
    import exp_vlm_e2
    if name in SOURCES:
        from stairauto import ref_bahria, ref_tarumt
        run = json.loads((config.RESULTS / f'results_EXT_{SOURCES[name]}.json').read_text(encoding='utf-8'))
        parsed = {'bahria': ref_bahria, 'tarumt': ref_tarumt}[name].parse(run['pdfs'])
        unit = lambda p: parsed[p]['group']
    elif name == 'aucse':
        from stairauto import ref_aucse
        parsed = ref_aucse.parse(pdfs_of(name))
        titles = {p: r['title'] for p, r in ref_aucse.extract(pdfs_of(name)).items()}
        programme = {p: re.search(r'Summer School 2026 (.+), Week [12]$', t)[1] for p, t in titles.items()}
        assert len(set(programme.values())) == 21
        unit = lambda p: programme[p]
    else:
        from stairauto import ref_dsu_generic
        parsed = ref_dsu_generic.parse(pdfs_of(name))
        unit = lambda p: parsed[p]['group']
    return exp_vlm_e2.truth_of(parsed, base['pages']), unit


def evaluate(preds, tr, unit, pairs):
    import ab_test
    from stairauto import experiment, units
    arms = {a: keep(experiment.table_for(p, tr, None, unit, ('clean',))[0]['all']) for a, p in preds.items()}
    counts = units.timetable_counts(preds, tr, unit, ('clean',))
    return {'pages': len(next(iter(preds.values()))), 'reference_events': sum(
                len(tr[f'{k[0]}/{k[1]}']) for k in next(iter(preds.values()))),
            'units': len(counts['H']), 'arms': arms, 'counts': counts,
            'bootstrap': {f'{a}-{b}': ab_test.difference(counts[a], counts[b]) for a, b in pairs}}


def score(name):
    cfg_name, cfg = config_for(name)
    out = WORK / name / 'results.json' if name == 'dryrun' else config.RESULTS / f'results_H_{name}.json'
    if out.exists():
        raise SystemExit(f'{out} exists; results are never overwritten')
    import run_ext_new
    preds_file = preds_dir(name) / 'preds.json'
    preds = run_ext_new.load_preds(preds_file)
    base = base_of(name)
    with open(WORK / name / 'h_info.pkl', 'rb') as fh:
        info = pickle.load(fh)['info']
    rows = rows_of(name, base)

    # ---- evaluation side from here on; every prediction is already on disk ----
    tr, unit = reference(name, base)
    preds = {a: preds[a] for a in ARMS if a in preds}
    explore = name in SOURCES
    pairs = [('H', 'M4'), ('H', 'qwen')] if explore else [('H', 'M4')]
    result = {'name': name, 'label': 'EXPLORATORY (data seen before)' if explore else
              'CONFIRMATORY' if name == 'aucse' else 'DRY RUN (development)',
              'config': cfg_name, 'preds_sha256': sha256(preds_file), 'base': base['info']}
    if name != 'dryrun':
        result['freeze_sha256'] = sha256(FREEZE)
    result['all_pages'] = evaluate(preds, tr, unit, pairs)
    with_events = {p for p in base['pages'] if tr[f'{p}/0']}
    result['pages_with_events'] = evaluate(
        {a: {k: v for k, v in pr.items() if k[0] in with_events} for a, pr in preds.items()}, tr, unit, pairs)
    empty_h = sum(x is None for x in info['best'])
    result['H_detail'] = {
        'pages_without_grid': sum(not o['layout_ok'] for o in base['raw']),
        'cells': info['cells'], 'cells_with_roles': info['cells_with_roles'], 'cells_without_output': empty_h,
        'role_audit': exp_h.audit(info, tr),
        'model_output': {'pages_without_events': sum(not preds['qwen'][p, 0, 'clean'] for p in base['pages']),
                         'truncated_pages': sum(r['tokens'] >= 6000 for r in rows.values()),
                         'mean_seconds': sum(r['seconds'] for r in rows.values()) / len(rows),
                         'peak_vram_gb': max(r['peak_vram_gb'] for r in rows.values())}}
    if explore:
        e3 = json.loads((config.RESULTS / f'results_EXT_e3_{name}.json').read_text(encoding='utf-8'))
        check = {a: {'now': result['all_pages']['arms'][a]['F1'], 'E3': e3['all_fields']['arms'][a]['F1']}
                 for a in ('M0', 'M4', 'qwen')}
        result['equal_to_E3'] = all(v['now'] == v['E3'] for v in check.values())
        result['E3_check'] = check
    if name == 'aucse':
        d = result['all_pages']['bootstrap']['H-M4']
        result['P1'] = {**d, 'supported': d['low'] > 0}
        result['P2'] = {'supported': False, 'reason': 'no agreement level selected in development; not tested'}
    out.write_text(json.dumps(result, indent=1), encoding='utf-8')
    for part in ('all_pages', 'pages_with_events'):
        r = result[part]
        log('==', name, part, 'pages', r['pages'], 'events', r['reference_events'], 'units', r['units'])
        for a, x in r['arms'].items():
            log(f"{a:14s} F1={pct(x['F1'])} cov={pct(x['coverage'])} risk={pct(x['selective_risk'])} "
                f"TP={x['TP']} FP={x['FP']} FN={x['FN']} field={ {f: pct(v) for f, v in x['field_accuracy'].items()} }")
        for k, v in r['bootstrap'].items():
            log(k, pct(v['diff']), pct(v['low']), pct(v['high']))
    log(result['H_detail'])
    for k in ('equal_to_E3', 'E3_check', 'P1', 'P2', 'base'):
        if k in result:
            log(k, result[k])
    log('written', out)


def sums():
    root = config.RESULTS / 'preds_h'
    target = root / 'SHA256SUMS.txt'
    if target.exists():
        raise SystemExit(f'{target} exists')
    target.write_text(''.join(f'{sha256(f)}  {f.relative_to(root).as_posix()}\n'
                              for f in sorted(root.rglob('*.json'))), encoding='utf-8')
    log(target.read_text(encoding='utf-8'))


if __name__ == '__main__':
    command = sys.argv[1]
    if command in ('devsessions', 'freeze', 'sums'):
        {'devsessions': devsessions, 'freeze': freeze, 'sums': sums}[command]()
    else:
        {'prepare': prepare, 'read': read, 'hpred': hpred, 'score': score}[command](sys.argv[2])
