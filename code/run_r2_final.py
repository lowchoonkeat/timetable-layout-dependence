"""Round 2, experiment R: freeze + calibrate, and (later, once approved) the single locked T2 run.

    run_r2_final.py --calibrate          fit on dev2, thresholds on cal (pool dev2+cal), write freeze_R_round2b.json
    run_r2_final.py --dry-run            code check of the test path with T1 (development data) as pseudo test
    run_r2_final.py --test --approved    T2, once: pool dev2+cal+T2, thresholds recomputed on cal, V included
"""
import argparse
import hashlib
import json
import platform
import time

from run_all import source_hashes
from stairauto import arms2, config, experiment, gate, metrics, pipeline, r2data, stress

FREEZE = config.RESULTS / 'freeze_R_round2b.json'
RESULT = config.RESULTS / 'results_R_round2b_T2.json'
READERS = list(config.READERS) + ['rec_server']
PAGE_ALPHAS = (0.02, 0.05)


def log(*a):
    print(f'[{time.strftime("%H:%M:%S")}]', *a, flush=True)


def thresholds(preds, tr, data, cal_keys):
    """CRC on cal: group level alpha 0.05 (primary; 0.02 is infeasible with 36 groups), page level secondary."""
    out = {}
    for name in pipeline.GATED_ALL:
        cal = {name: {k: v for k, v in preds[name].items() if k in cal_keys}}
        out[name] = {}
        for unit_name, unit, alphas in (('group', lambda p: data.group[p], config.ALPHAS),
                                        ('page', lambda p: p, PAGE_ALPHAS)):
            per = experiment.by_unit(cal[name], tr, unit)
            for alpha in alphas:
                out[name][f'{unit_name}@{alpha}'] = {
                    't': gate.crc_threshold(per, alpha), 'n_units': len(per),
                    'feasible': bool(1 / (len(per) + 1) <= alpha)}
    return out


def load_pool(data, names):
    obs, r1 = [], []
    for name in names:
        obs += data.observations(name)
        r1 += data.round1_observations(name)
    return obs, r1


def calibrate(data):
    if FREEZE.exists():
        raise SystemExit(f'{FREEZE} exists; frozen once')
    dev2, dev2_r1 = load_pool(data, ('dev', 'T1'))
    cal, cal_r1 = load_pool(data, ('cal',))
    dev_pages = {o['inst'] for o in dev2}
    tr = data.truth(sorted(dev_pages))
    teachers = arms2.teacher_strings(dev2)
    model = pipeline.fit(dev2, [pipeline.key_of(o) for o in dev2], tr,
                         data.channel_pairs(dev2, dev_pages, READERS), READERS, teachers, log, dev2_r1)
    pool = dev2 + cal
    preds = pipeline.apply(model, pool, arms2.teacher_strings(pool), dev2_r1 + cal_r1)
    cal_tr = data.truth(sorted({o['inst'] for o in cal}))
    th = thresholds(preds, cal_tr, data, {pipeline.key_of(o) for o in cal})
    for name, t in th.items():
        log(name, {k: (round(v['t'], 4), v['n_units'], v['feasible']) for k, v in t.items()})
    onnx = config.CACHE / 'models' / 'ppocrv5_server' / 'inference.onnx'
    sha = source_hashes()
    sha['model:PP-OCRv5_server_rec'] = hashlib.sha256(onnx.read_bytes()).hexdigest()
    FREEZE.write_text(json.dumps({'frozen_at': time.strftime('%Y-%m-%d %H:%M:%S'), 'sha256': sha,
                                  'thresholds_pool_dev2_cal_provisional': th, 'model': model}), encoding='utf-8')
    log('frozen', FREEZE)


def tables(preds, keys, th, label, data, tr, unit, conditions):
    """Tables of the accepted events on the given image keys, thresholds of one CRC setting."""
    chosen = {name: {k: [dict(e) for e in v] for k, v in preds[name].items() if k in keys}
              for name in pipeline.TABLE}
    for name in pipeline.GATED_ALL:
        for events in chosen[name].values():
            pipeline.accept(events, th[name][label]['t'])
    results, boot, repairs = pipeline.report(chosen, tr, unit, conditions)
    log(label, conditions)
    pipeline.show(results, boot, repairs, log)
    return chosen, {'arms': results, 'bootstrap': boot, 'repairs': repairs}


def evaluate(data, dry):
    out = config.CACHE / 'real_r2b' / 'dry_run.json' if dry else RESULT
    if not dry and out.exists():
        raise SystemExit(f'{out} exists; T2 is run once')
    frozen = json.loads(FREEZE.read_text(encoding='utf-8'))
    changed = [n for n, h in source_hashes().items() if frozen['sha256'].get(n) != h]
    if changed and not dry:
        raise SystemExit(f'sources changed since the freeze: {changed}')
    model = frozen['model']
    dev2, dev2_r1 = load_pool(data, ('dev', 'T1'))
    cal, cal_r1 = load_pool(data, ('cal',))
    if dry:     # T1 (development data) plays the test set
        t1 = set(data.pages('T1'))
        test = [o for o in dev2 if o['inst'] in t1]
        pool, pool_r1 = dev2 + cal, dev2_r1 + cal_r1
    else:
        test = data.observe_t2()
        pool, pool_r1 = dev2 + cal + test, dev2_r1 + cal_r1 + data.round1_t2()
    preds = pipeline.apply(model, pool, arms2.teacher_strings(pool), pool_r1)
    cal_keys = {pipeline.key_of(o) for o in cal}
    test_keys = {pipeline.key_of(o) for o in test}
    cal_tr = data.truth(sorted({k[0] for k in cal_keys}))
    th = thresholds(preds, cal_tr, data, cal_keys)          # same cal labels, pool now includes the test images
    test_pages = sorted({k[0] for k in test_keys})
    tr = data.truth(test_pages)
    unit = lambda p: data.group[p]
    report = {'dry_run': dry, 'thresholds': th, 'test_pages': len(test_pages),
              'test_groups': len({unit(p) for p in test_pages}), 'environment': platform.platform()}
    for label in ('group@0.05', 'page@0.02', 'page@0.05'):
        chosen, part = tables(preds, test_keys, th, label, data, tr, unit, config.CONDITIONS)
        excluded = part['excluded'] = {}
        for name in pipeline.TABLE:
            row = excluded[name] = {
                reason: sum(e['eligible'] and data.in_excluded(k, e, reason)
                            for k, events in chosen[name].items() for e in events)
                for reason in ('incomplete_source', 'ambiguous')}
            kept = {k: [e for e in v if not data.in_excluded(k, e, 'ambiguous')] for k, v in chosen[name].items()}
            row['F1_without_ambiguous'] = experiment.table_for(kept, tr, None, unit)[0]['all']['F1']
        part['exact_dash_rule'] = pipeline.old_rule_tables(chosen, tr, unit)
        report[label] = part
        if label == 'group@0.05' and not dry:
            pipeline.dump(chosen, config.CACHE / 'real_r2b' / 'preds_T2.json')
    # stress conditions (secondary): same model and normal-condition thresholds, no CRC guarantee
    name = 'T1' if dry else 'T2'
    hard_test = data.stress_observations(name)
    hard_pool = data.stress_observations('dev') + data.stress_observations('T1') + ([] if dry else hard_test)
    hard_r1 = data.round1_stress('dev') + data.round1_stress('T1') + ([] if dry else data.round1_stress('T2'))
    hard = pipeline.apply(model, hard_pool, arms2.teacher_strings(hard_pool), hard_r1)
    report['stress_secondary_no_crc_guarantee'] = {}
    for c in stress.CONDITIONS:
        keys = {pipeline.key_of(o) for o in hard_test if o['condition'] == c}
        report['stress_secondary_no_crc_guarantee'][c] = tables(hard, keys, th, 'group@0.05', data, tr, unit, (c,))[1]
    report['V'] = run_v(data, name, test_pages, tr, unit, dry)
    report['frozen_at'] = frozen['frozen_at']
    out.write_text(json.dumps(report, indent=1), encoding='utf-8')
    log('written', out)


def run_v(data, name, pages, tr, unit, dry):
    """Arm V with the round-1 frozen reading script (vlm.py, vlm_events.py) on the same page images.
    In the dry run only two images per condition are read (code-path check, cache in the scratch directory)."""
    from stairauto import vlm, vlm_events
    from stairauto.gen import image_path
    used = pages[:2] if dry else pages
    keys = [(p, c) for p in used for c in config.CONDITIONS]
    paths = {k: str(image_path(name, k[0], 0, k[1], r2data.TAG)) for k in keys}
    cache = config.CACHE / 'real_r2b' / 'vlm_dry.jsonl' if dry else config.CACHE / 'vlm_T2_round1.jsonl'
    out = vlm.run(list(paths.values()), cache)
    pred = {(p, 0, c): vlm_events.from_otsl(out[paths[p, c]]['text']) for p, c in keys}
    for events in pred.values():
        for e in events:
            e['eligible'] = True
    return {'images': len(keys),
            'table': experiment.table_for(pred, {k: tr[k] for k in (f'{p}/0' for p in used)}, None, unit)[0]}


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--calibrate', action='store_true')
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--test', action='store_true')
    ap.add_argument('--approved', action='store_true')
    args = ap.parse_args()
    if args.test and not args.approved:
        raise SystemExit('T2 is locked: needs the coordinator approval (--approved)')
    data = r2data.Data(log)
    if args.calibrate:
        calibrate(data)
    elif args.dry_run or args.test:
        evaluate(data, dry=not args.test)
