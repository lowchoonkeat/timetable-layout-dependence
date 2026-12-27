"""E3, evaluation side: choose one configuration per baseline on the development pages, freeze it, then score the
test pages once. Not a frozen source. Runs in .venv; reading itself is done by exp_e3_read.py.

    exp_e3_final.py select          development outputs -> results/freeze_e3.json (code, prompt and model hashes)
    exp_e3_final.py pages SCHOOL    the E2 test pages of bahria | tarumt -> cache/e3/final_SCHOOL.json
    exp_e3_final.py score SCHOOL    both frozen baselines, M0 and M4 -> results/results_EXT_e3_SCHOOL.json
"""
import hashlib
import json
import sys
import time

import ab_test
import exp_e3_read
import exp_e3_table
import exp_vlm_e2
from stairauto import config, experiment, units, vlm, vlm_events

WORK = exp_e3_read.WORK
FREEZE = config.RESULTS / 'freeze_e3.json'
MODEL_DIRS = {'trivia': vlm.MODELS['trivia'], 'qwen': exp_e3_read.QWEN35}
CODE = ('exp_e3_read.py', 'exp_e3_table.py', 'exp_e3_final.py', 'exp_vlm_e2.py', 'stairauto/vlm.py',
        'stairauto/vlm_events.py', 'stairauto/parse.py', 'stairauto/experiment.py', 'stairauto/metrics.py', 'ab_test.py')
SOURCES = {'bahria': 'bahria2026_i8', 'tarumt': 'tarumt202601_i8'}
log = lambda *a: print(*a, flush=True)
pct = lambda x: '-' if x is None else f'{100 * x:.2f}'


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for block in iter(lambda: fh.read(1 << 22), b''):
            h.update(block)
    return h.hexdigest()


def code_hash():
    return {n: sha256(config.ROOT / n) for n in CODE}


def configurations():
    """{arm: {name: (output stem, text -> events, description)}}, at most four per baseline."""
    out = {'trivia': {}, 'qwen': {}}
    for size in (1800, 3000):
        for teacher in (True, False):
            out['trivia'][f'{size}/teacher_line={teacher}'] = (
                f'trivia_{size}', lambda text, t=teacher: exp_e3_table.convert(text, t),
                {'size': size, 'teacher_line': teacher, 'prompt': vlm.PROMPT})
    for name in ('detailed', 'short'):
        for size in (2000, 3000):
            out['qwen'][f'{name}/{size}'] = (f'qwen35_{name}_{size}', exp_vlm_e2.events_of,
                                             {'size': size, 'prompt_name': name, 'prompt': exp_vlm_e2.PROMPTS[name]})
    return out


def rows_of(path):
    return {r['path']: r for r in map(json.loads, open(path, encoding='utf-8'))}


def table_row(pred, tr, unit):
    return experiment.table_for(pred, tr, None, unit, ('clean',))[0]['all']


def select():
    if FREEZE.exists():
        raise SystemExit(f'{FREEZE} exists')
    dev = json.loads((WORK / 'dev_truth.json').read_text(encoding='utf-8'))
    frozen = {'dev_table': {}, 'chosen': {}}
    for arm, configs in configurations().items():
        table = {}
        for name, (stem, events_of, _) in configs.items():
            rows = rows_of(WORK / f'{stem}_dev.jsonl')
            per = {}
            for s, items in dev['items'].items():
                pred = {tuple(i[:3]): events_of(rows[i[3]]['text']) for i in items}     # every page must have been read
                r = table_row(pred, dev['truth'][s], lambda p: p)
                per[s] = {k: r[k] for k in ('F1', 'TP', 'FP', 'FN')}
            table[name] = {'mean_F1': sum(x['F1'] for x in per.values()) / len(per), 'sets': per}
            log(arm, name, f'mean F1 {pct(table[name]["mean_F1"])}', {s: pct(x['F1']) for s, x in per.items()})
        best = max(table, key=lambda k: table[k]['mean_F1'])
        frozen['dev_table'][arm] = table
        frozen['chosen'][arm] = {'name': best, **configs[best][2]}
        log(arm, 'chosen', best)
    frozen['dev_pages'] = {s: [i[0] for i in v] for s, v in dev['items'].items()}
    frozen['max_new_tokens'] = exp_e3_read.MAX_NEW
    frozen['sha256'] = code_hash()
    log('hashing model files')
    frozen['model_sha256'] = {arm: {f.name: sha256(f) for f in sorted(d.iterdir())
                                    if f.is_file() and f.suffix in ('.safetensors', '.json', '.jinja', '.txt')}
                              for arm, d in MODEL_DIRS.items()}
    frozen['frozen_at'] = time.strftime('%Y-%m-%d %H:%M:%S')
    FREEZE.write_text(json.dumps(frozen, indent=1), encoding='utf-8')
    log('frozen', sha256(FREEZE))


def test_pages(school):
    """(pages, {page: image path}): exactly the pages E2 was scored on."""
    pages = json.loads((config.RESULTS / f'results_EXT_e2_{school}.json').read_text(encoding='utf-8'))['pages']
    images = config.CACHE / 'ext_i8' / SOURCES[school] / 'images'
    return pages, {p: str(images / f'{p:03d}_0_clean.png') for p in pages}


def write_pages(school):
    pages, paths = test_pages(school)
    target = WORK / f'final_{school}.json'
    target.write_text(json.dumps([paths[p] for p in pages], indent=1), encoding='utf-8')
    log(len(pages), 'pages ->', target)


def score(school):
    out_file = config.RESULTS / f'results_EXT_e3_{school}.json'
    if out_file.exists():
        raise SystemExit(f'{out_file} exists; results are never overwritten')
    frozen = json.loads(FREEZE.read_text(encoding='utf-8'))
    if frozen['sha256'] != code_hash():
        raise SystemExit('the E3 code differs from the frozen one')
    pages, paths = test_pages(school)
    preds, outputs = {}, {}
    for arm, configs in configurations().items():
        stem, events_of, _ = configs[frozen['chosen'][arm]['name']]
        rows = rows_of(WORK / f'{stem}_final_{school}.jsonl')
        rows = [rows[paths[p]] for p in pages]
        preds[arm] = {(p, 0, 'clean'): events_of(r['text']) for p, r in zip(pages, rows)}
        outputs[arm] = {'pages': len(rows), 'no_event_pages': sum(not preds[arm][p, 0, 'clean'] for p in pages),
                        'truncated_pages': sum(r['tokens'] >= exp_e3_read.MAX_NEW for r in rows),
                        'mean_seconds': sum(r['seconds'] for r in rows) / len(rows),
                        'peak_vram_gb': max(r['peak_vram_gb'] for r in rows)}

    # ---- evaluation side from here on; every output is already on disk ----
    import run_ext_new
    from stairauto import ref_bahria, ref_tarumt
    run = json.loads((config.RESULTS / f'results_EXT_{SOURCES[school]}.json').read_text(encoding='utf-8'))
    saved = run_ext_new.load_preds(config.CACHE / 'ext_i8' / SOURCES[school] / 'preds_normal.json')
    for arm in ('M0', 'M4'):
        preds[arm] = {(p, 0, 'clean'): saved[arm][p, 0, 'clean'] for p in pages}
    parsed = {'bahria': ref_bahria, 'tarumt': ref_tarumt}[school].parse(run['pdfs'])
    tr = exp_vlm_e2.truth_of(parsed, pages)
    unit = lambda p: parsed[p]['group']
    no_room = lambda events: [{**e, 'venue': ''} for e in events]
    variants = {'all_fields': (preds, tr),
                'without_room': ({a: {k: no_room(v) for k, v in pr.items()} for a, pr in preds.items()},
                                 {k: no_room(v) for k, v in tr.items()})}
    result = {'school': school, 'frozen': frozen['chosen'], 'freeze_sha256': sha256(FREEZE), 'pages': pages,
              'output': outputs}
    for label, (pr, truth) in variants.items():
        arms = {a: table_row(pr[a], truth, unit) for a in pr}
        counts = units.timetable_counts(pr, truth, unit, ('clean',))
        result[label] = {'arms': arms, 'timetables': counts,
                         'bootstrap': {f'{a}-{b} F1': ab_test.difference(counts[a], counts[b])
                                       for a in ('M0', 'M4') for b in ('trivia', 'qwen')}}
        log('==', label)
        for a, r in arms.items():
            log(a, f"F1={pct(r['F1'])} cov={pct(r['coverage'])} risk={pct(r['selective_risk'])} "
                   f"field={ {f: pct(v) for f, v in r.get('field_accuracy', {}).items()} }")
        for k, v in result[label]['bootstrap'].items():
            log(k, pct(v['diff']), pct(v['low']), pct(v['high']))
    log(outputs)
    out_file.write_text(json.dumps(result, indent=1), encoding='utf-8')
    log('written', out_file)


if __name__ == '__main__':
    if sys.argv[1:] == ['select']:
        select()
    elif len(sys.argv) == 3 and sys.argv[1] in ('pages', 'score'):
        (write_pages if sys.argv[1] == 'pages' else score)(sys.argv[2])
    else:
        raise SystemExit(__doc__)
