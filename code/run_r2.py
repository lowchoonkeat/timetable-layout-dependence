"""Round 2: 5-fold group cross-validation on dev2 (never touches cal labels or T2).

    .venv\\Scripts\\python.exe -X utf8 run_r2.py --iter 1 --no-server --no-teacher --note "..."
"""
import argparse
import json
import random
import time

from stairauto import arms2, config, experiment, pipeline, r2data, stress

FOLDS = 5
SERVER = 'rec_server'


def folds(groups, seed=config.REAL_SEED):
    order = sorted(groups)
    random.Random(seed).shuffle(order)
    return [set(order[i::FOLDS]) for i in range(FOLDS)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--iter', type=int, required=True)
    ap.add_argument('--note', default='')
    ap.add_argument('--no-server', action='store_true')
    ap.add_argument('--no-teacher', action='store_true')
    args = ap.parse_args()
    out_file = config.RESULTS / f'r2_dev2_iter{args.iter}.json'
    if out_file.exists():
        raise SystemExit(f'{out_file} exists; results are never overwritten')
    t0 = time.time()
    log = lambda *a: print(f'[{time.time() - t0:7.1f}s]', *a, flush=True)
    data = r2data.Data(log)
    obs = data.observations('dev') + data.observations('T1')
    r1_obs = data.round1_observations('dev') + data.round1_observations('T1')
    hard_obs = data.stress_observations('dev') + data.stress_observations('T1')
    hard_r1 = data.round1_stress('dev') + data.round1_stress('T1')
    pages = sorted({o['inst'] for o in obs})
    tr = data.truth(pages)
    groups = {data.group[p] for p in pages}
    log(f'dev2: {len(groups)} groups, {len(pages)} pages, {len(obs)} images')
    readers_ = list(config.READERS) + ([] if args.no_server else [SERVER])
    teachers = set() if args.no_teacher else arms2.teacher_strings(obs)
    log('teacher strings', len(teachers))
    unit = lambda p: data.group[p]
    pairs_of = lambda keys: data.channel_pairs(obs, {k[0] for k in keys}, readers_)
    preds, hard, info = pipeline.cross_validate(obs, tr, unit, folds(groups), pairs_of, readers_, teachers, log,
                                                r1_obs, (hard_obs, hard_r1))
    # accepted events sitting in cells without a printed room (false positives) / ambiguous cells
    excluded = {}
    for name in pipeline.TABLE:
        row = excluded[name] = {}
        for reason in ('incomplete_source', 'ambiguous'):
            row[reason] = sum(e['eligible'] and data.in_excluded(k, e, reason)
                              for k, events in preds[name].items() for e in events)
        kept = {k: [e for e in events if not data.in_excluded(k, e, 'ambiguous')] for k, events in preds[name].items()}
        row['F1_without_ambiguous'] = experiment.table_for(kept, tr, None, unit)[0]['all']['F1']
    results, boot, repairs = pipeline.report(preds, tr, unit)
    stressed = {}
    for c in stress.CONDITIONS:
        part = {name: {k: v for k, v in hard[name].items() if k[2] == c} for name in pipeline.TABLE}
        tables, boot_c, repairs_c = pipeline.report(part, tr, unit, (c,))
        stressed[c] = {'arms': tables, 'bootstrap': boot_c, 'repairs': repairs_c}
        log('stress', c)
        pipeline.show(tables, boot_c, repairs_c, log)
    out_file.write_text(json.dumps({
        'stress_secondary_no_crc_guarantee': stressed,
        'exact_dash_rule': pipeline.old_rule_tables(preds, tr, unit),
        'excluded': excluded, 'iter': args.iter, 'note': args.note, 'readers': readers_, 'n_groups': len(groups),
        'n_pages': len(pages), 'folds': info, 'arms': results, 'bootstrap': boot, 'repairs': repairs}, indent=1),
        encoding='utf-8')
    pipeline.dump(preds, config.CACHE / 'real_r2b' / f'preds_iter{args.iter}.json')
    pipeline.show(results, boot, repairs, log)


if __name__ == '__main__':
    main()
