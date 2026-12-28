"""Write the public derived files of the follow-up round (Hybrid, RQ5) in ../results from private result files.

    python export_round9_counts.py RESULTS_DIR

RESULTS_DIR holds results_H_*.json, freeze_h.json and results_EXT_*.json (the last only for the unit ids), which are not
part of the public repository. Only integer counts, saved intervals, settings and hashes are written: no file name, no
programme name, no text read from a timetable and no reference string. For TAR UMT only pooled totals are written.
"""
import json
import sys
from pathlib import Path

from export_public_counts import CONDITIONS, SETS, load, write

PARTS = ('all_pages', 'pages_with_events')
FIELDS = {'correct': 'accepted events equal to the reference in all five fields (TP)',
          'wrong': 'accepted events that are not (FP)',
          'reference': 'reference events (TP + FN)',
          'arms': 'pooled counts per variant',
          'counts': 'the same per bootstrap unit, under neutral ids',
          'bootstrap': 'saved paired bootstrap of the difference in pooled F1 (first minus second), as fractions'}
LABELS = {'aucse': 'prespecified', 'bahria': 'exploratory', 'tarumt': 'exploratory'}


def triple(v):
    return {'correct': v['TP'], 'wrong': v['FP'], 'reference': v['TP'] + v['FN']}


def part_of(data, ids):
    """One of all_pages / pages_with_events. ids: {private unit key: neutral id} or None for totals only."""
    arms = {a: triple(v) for a, v in data['arms'].items()}
    out = {'pages': data['pages'], 'reference_events': data['reference_events'], 'units': data['units'], 'arms': arms,
           'bootstrap': data['bootstrap']}
    for arm, table in data['counts'].items():
        rows = [triple(v) for v in table.values()]
        assert len(rows) == data['units']
        total = {n: sum(r[n] for r in rows) for n in ('correct', 'wrong', 'reference')}
        assert total == arms[arm], ('per unit and pooled counts differ', arm)
    if ids:
        # sorted private keys, the order in which the bootstrap takes the units; the ids sort the same way
        out['counts'] = {arm: {ids[k]: triple(table[k]) for k in sorted(table)}
                         for arm, table in data['counts'].items()}
        for rows in out['counts'].values():
            assert list(rows) == sorted(rows)
    return out


def bahria_ids(results):
    """The ids of counts_bahria2026.json, built as export_public_counts.counts builds them."""
    as_run, given, prefix = SETS['bahria2026']
    runs = [load(results / as_run), load(results / given)]
    keys = sorted({k for d in runs for c in CONDITIONS for t in d[c]['timetables'].values() for k in t})
    return {k: f'{prefix}{n:03d}' for n, k in enumerate(keys, 1)}


def counts(results):
    for school, name in (('aucse', 'aucse'), ('bahria', 'bahria2026'), ('tarumt', 'tarumt202601')):
        data = load(results / f'results_H_{school}.json')
        if school == 'aucse':
            keys = sorted(data['all_pages']['counts']['H'])
            ids = {k: f'a{n:02d}' for n, k in enumerate(keys, 1)}
        elif school == 'bahria':
            ids = bahria_ids(results)
            missing = sorted({k for p in PARTS for t in data[p]['counts'].values() for k in t} - set(ids))
            if missing:
                raise SystemExit(f'{len(missing)} units are not in counts_bahria2026.json')
        else:
            ids = None
        out = {'set': name, 'label': LABELS[school], 'fields': FIELDS}
        if ids is None:
            del out['fields']
            out['fields'] = {k: v for k, v in FIELDS.items() if k != 'counts'}
        out.update({p: part_of(data[p], ids) for p in PARTS})
        if school == 'aucse':
            assert data['P1']['supported'] is False and data['P2']['supported'] is False
            out['P1'], out['P2'] = data['P1'], data['P2']
        write(f'counts_round9_{name}.json', out)


def freeze(results):
    f = load(results / 'freeze_h.json')
    keep = ('model', 'revision', 'load', 'prompt_name', 'prompt', 'size', 'patch', 'max_new_tokens', 'enable_thinking',
            'sha256', 'same_files_as_freeze_e3')
    aucse = f['tests']['aucse']
    write('hybrid_freeze.json', {
        'frozen_at': f['frozen_at'], 'config_name': f['config_name'], 'config': f['config'],
        'agree_descriptive_only': f['agree_descriptive_only'], 'bootstrap': f['bootstrap'],
        'code_sha256': f['sha256'], 'freeze_i8_sha256': f['freeze_i8_sha256'],
        'qwen': {k: f['qwen'][k] for k in keep},
        'aucse': {'pdf_sha256': aucse['pdf_sha256'], 'pages': len(aucse['pages'])}}, indent=1)


if __name__ == '__main__':
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    OUT = Path(__file__).resolve().parents[1] / 'results'
    OUT.mkdir(exist_ok=True)
    counts(Path(sys.argv[1]))
    freeze(Path(sys.argv[1]))
