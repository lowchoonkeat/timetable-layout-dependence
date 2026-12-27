"""Post-hoc label correction of the frozen round-2b T2 evaluation (run after T2 had been seen).

Method, model, channel, weights, parameters and gates are taken from freeze_R_round2b.json and are not refitted.
The only change is how a time label without AM/PM that ends before it starts is read (parse.after_start), in the
reference and in every arm. The script first reproduces the frozen run with the old rule, then re-evaluates with the
corrected one, checks that a dev2 refit is unaffected, and reports leave-one-cal-group-out thresholds.
"""
import hashlib
import json
import time

import run_r2_final as F
from stairauto import arms2, config, experiment, gate, metrics, parse, pipeline, r2data

OUT = config.RESULTS / 'results_R_round2b_T2_corrected.json'
CHANGED = {'stairauto/parse.py', 'stairauto/realtruth.py', 'run_r2_corrected.py'}
WORK = config.CACHE / 'real_r2b' / f'posthoc_{time.strftime("%H%M%S")}'
NEW_RULE, APPLY, DUMP, HASHES = parse.after_start, pipeline.apply, pipeline.dump, F.source_hashes


def evaluate(label, rule, frozen):
    """The frozen evaluation (run_r2_final.evaluate) under one time rule. -> data, report, predictions."""
    parse.after_start = rule
    captured = []

    def apply(model, obs, teachers, r1_obs=None):
        preds = APPLY(model, obs, teachers, r1_obs)
        captured.append(snapshot(preds))
        return preds

    pipeline.apply = apply
    pipeline.dump = lambda preds, path: DUMP(preds, WORK / f'preds_T2_{label}.json')
    F.source_hashes = lambda: dict(frozen['sha256'])      # the expected changes are checked in main()
    F.RESULT = WORK / f'T2_{label}.json'
    data = r2data.Data(F.log)
    F.evaluate(data, dry=False)
    pipeline.apply, pipeline.dump, F.source_hashes = APPLY, DUMP, HASHES
    return data, json.loads(F.RESULT.read_text(encoding='utf-8')), captured


def snapshot(preds):
    return {n: {k: [dict(e) for e in v] for k, v in pages.items()} for n, pages in preds.items()}


def differences(a, b, path=''):
    """Paths at which two JSON values differ (floats compared to 1e-9)."""
    if isinstance(a, dict) and isinstance(b, dict):
        return [d for k in sorted(set(a) | set(b)) for d in differences(a.get(k), b.get(k), f'{path}/{k}')]
    if isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        return [d for i, (x, y) in enumerate(zip(a, b)) for d in differences(x, y, f'{path}/{i}')]
    if isinstance(a, float) and isinstance(b, (int, float)) and (a == b or abs(a - b) < 1e-9):
        return []
    return [] if a == b else [(path, a, b)]


def prediction_identity(data, before, after):
    """T2 predictions of every arm: number of events, and events differing in a field, box or score."""
    pages = set(data.pages('T2'))
    out = {}
    for part, i in (('normal', 0), ('stress', 1)):
        for name in pipeline.TABLE:
            a, b = before[i][name], after[i][name]
            keys = [k for k in a if k[0] in pages]
            total, fields, scores, examples = 0, 0, 0, []
            for k in keys:
                total += len(a[k])
                if len(a[k]) != len(b[k]):
                    fields += abs(len(a[k]) - len(b[k]))
                for x, y in zip(a[k], b[k]):
                    if any(x[f] != y[f] for f in (*config.FIELDS, 'box')):
                        fields += 1
                        examples.append([list(k), [x[f] for f in config.FIELDS], [y[f] for f in config.FIELDS]])
                    if x.get('score') != y.get('score'):
                        scores += 1
            out[f'{part}:{name}'] = {'events': total, 'fields_differ': fields, 'scores_differ': scores,
                                     'examples': examples[:10]}
    return out


def leave_one_group_out(data, preds):
    """CRC group@0.05 threshold on cal without one group at a time, applied to T2."""
    cal_pages, t2_pages = data.pages('cal'), set(data.pages('T2'))
    cal_tr, tr = data.truth(cal_pages), data.truth(sorted(t2_pages))
    unit = lambda p: data.group[p]
    groups = sorted({unit(p) for p in cal_pages})
    out = {}
    for name in ('M4', 'M4-noB'):
        test = {k: v for k, v in preds[name].items() if k[0] in t2_pages}
        rows = []
        for g in groups:
            cal = {name: {k: v for k, v in preds[name].items() if k[0] in set(cal_pages) and unit(k[0]) != g}}
            per = experiment.by_unit(cal[name], cal_tr, unit)
            assert len(per) == len(groups) - 1
            t = gate.crc_threshold(per, 0.05)
            chosen = {k: [dict(e) for e in v] for k, v in test.items()}
            for events in chosen.values():
                pipeline.accept(events, t)
            a = experiment.table_for(chosen, tr, None, unit)[0]['all']
            rows.append({'left_out': g, 't': t, 'coverage': a['coverage'], 'selective_risk': a['selective_risk'],
                         'F1': a['F1']})
        summary = {}
        for key in ('t', 'coverage', 'selective_risk', 'F1'):
            values = sorted(r[key] for r in rows if r[key] is not None)
            summary[key] = {'min': values[0], 'median': (values[(len(values) - 1) // 2] + values[len(values) // 2]) / 2,
                            'max': values[-1]}
        out[name] = {'runs': len(rows), 'summary': summary, 'rows': rows}
    return out


def refit(data, model):
    """Refit on dev2 with the corrected code, only to compare with the frozen model (nothing is written)."""
    dev2, dev2_r1 = F.load_pool(data, ('dev', 'T1'))
    pages = {o['inst'] for o in dev2}
    fitted = pipeline.fit(dev2, [pipeline.key_of(o) for o in dev2], data.truth(sorted(pages)),
                          data.channel_pairs(dev2, pages, F.READERS), F.READERS, arms2.teacher_strings(dev2), F.log,
                          dev2_r1)
    fitted = json.loads(json.dumps(fitted))
    return {k: [[p, a, b] for p, a, b in differences(model[k], fitted[k])][:20] for k in model}


def main():
    if OUT.exists():
        raise SystemExit(f'{OUT} exists; not overwritten')
    frozen = json.loads(F.FREEZE.read_text(encoding='utf-8'))
    current = HASHES()
    changed = {n for n, h in current.items() if frozen['sha256'].get(n) != h}
    if changed != CHANGED:
        raise SystemExit(f'unexpected source changes: {sorted(changed)}')
    onnx = config.CACHE / 'models' / 'ppocrv5_server' / 'inference.onnx'
    assert hashlib.sha256(onnx.read_bytes()).hexdigest() == frozen['sha256']['model:PP-OCRv5_server_rec']
    WORK.mkdir(parents=True)
    original = json.loads((config.RESULTS / 'results_R_round2b_T2.json').read_text(encoding='utf-8'))

    old_data, old_report, old_preds = evaluate('reproduced', lambda start, end: end, frozen)
    reproduction = differences(original, old_report)
    F.log('reproduction differences', len(reproduction), reproduction[:5])
    data, report, preds = evaluate('corrected', NEW_RULE, frozen)

    reference = {}
    for name in data.splits:
        rows = reference[name] = []
        for p in data.pages(name):
            a, b = old_data.parsed[p], data.parsed[p]
            assert len(a[0]) == len(b[0]) and a[1] == b[1]
            rows += [{'page': p, 'group': data.group[p], 'course': x['course'], 'weekday': x['weekday'],
                      'venue': x['venue'], 'before': [x['start'], x['end']], 'after': [y['start'], y['end']]}
                     for x, y in zip(a[0], b[0]) if x != y]
    assert data.splits == old_data.splits
    report.update({
        'post_hoc_label_correction': True,
        'note': 'Run after the T2 result had been seen. Model, parameters and gates are those of freeze_R_round2b.json.',
        'changed_sources': {n: current[n] for n in sorted(changed)},
        'reproduction_of_frozen_run_differences': reproduction,
        'reference_changes': reference,
        'reference_change_counts': {n: len(v) for n, v in reference.items()},
        'thresholds_frozen_run': original['thresholds'],
        't2_prediction_identity': prediction_identity(data, old_preds, preds),
        'leave_one_cal_group_out': leave_one_group_out(data, preds[0]),
        'dev2_refit_differences': refit(data, frozen['model']),
    })
    with open(OUT, 'x', encoding='utf-8') as fh:
        json.dump(report, fh, indent=1)
    F.log('written', OUT, 'work', WORK)


if __name__ == '__main__':
    main()
