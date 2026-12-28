"""Write the public derived files of the selector round (S, RQ5 follow-up) in ../results from private result files.

    python export_round10_counts.py RESULTS_DIR

RESULTS_DIR holds results_S.json, dev_s.json and freeze_s.json, which are not part of the public repository.
exp_s_final_big.py (amendment 1) is read next to this script. Only integer counts, saved intervals, settings, hashes
and public file names of the three test universities are written: no text read from a timetable, no reference string
and no programme name. Bootstrap units get neutral ids; for TAR UMT only pooled totals per session are written.
"""
import hashlib
import json
import sys
from pathlib import Path, PurePosixPath

from export_public_counts import load, write

SCHOOLS = ('excelsior', 'tcd', 'laikipia')              # the order of the bootstrap draws
FIELDS = {'correct': 'accepted events equal to the reference in all five fields (TP)',
          'wrong': 'accepted events that are not (FP)',
          'reference': 'reference events (TP + FN)',
          'arms': 'pooled counts per variant',
          'counts': 'the same per bootstrap unit, under neutral ids that keep the order of the bootstrap',
          'bootstrap': 'saved paired bootstrap of the difference in pooled F1 (first minus second), as fractions'}
# development sets of dev_s.json -> public name; TAR UMT sets are written as totals only
DEV_UNITS = {'dev2': ('comsats-dev2-', 3), 'dev26': ('comsats-dev26-', 3), 'dsu': ('dsu-', 3),
             'bahria': ('bahria-file-', 2), 'aucse': ('a', 2)}
DEV_POOLED = {'devT202205': 'tarumt-202205', 'devT202305': 'tarumt-202305', 'tarumt': 'tarumt-202601'}


def triple(v):
    return {'correct': v['TP'], 'wrong': v['FP'], 'reference': v['TP'] + v['FN']}


def add(rows):
    return {n: sum(r[n] for r in rows) for n in ('correct', 'wrong', 'reference')}


def ids_of(keys, prefix, width):
    """Neutral ids in the sorted order of the private keys (the order in which the bootstrap takes the units)."""
    out = {k: f'{prefix}{n:0{width}d}' for n, k in enumerate(sorted(keys), 1)}
    assert list(out.values()) == sorted(out.values())
    return out


def test_counts(res):
    for school in SCHOOLS:
        part = res['schools'][school]
        ids = ids_of(part['counts']['S'], f'{school}-', 3)
        arms = {a: triple(v) for a, v in part['arms'].items()}
        counts = {}
        for arm, table in part['counts'].items():
            assert set(table) == set(ids) and len(ids) == part['units']
            counts[arm] = {ids[k]: triple(table[k]) for k in ids}
            assert add(counts[arm].values()) == arms[arm], ('per unit and pooled counts differ', school, arm)
            assert arms[arm]['reference'] == part['reference_events']
        write(f'counts_round10_{school}.json', {
            'set': school, 'label': 'prespecified', 'fields': FIELDS, 'pages': part['pages'],
            'reference_events': part['reference_events'], 'units': part['units'], 'arms': arms,
            'bootstrap': part['bootstrap'], 'counts': counts})


def dev_counts(dev):
    keys = {s: ids_of(dev['counts']['S'][s], *DEV_UNITS[s]) for s in DEV_UNITS}
    arms = {}
    for arm, sets in dev['counts'].items():
        assert set(sets) == set(DEV_UNITS) | set(DEV_POOLED)
        units = {}
        for s, ids in keys.items():
            assert set(sets[s]) == set(ids)
            units[s] = {ids[k]: triple(sets[s][k]) for k in ids}
        pooled = {name: add([triple(v) for v in sets[s].values()]) for s, name in DEV_POOLED.items()}
        arms[arm] = {'units': units, 'pooled': pooled}
    selected = str(dev['selected'])
    write('counts_round10_dev.json', {
        'set': 'development', 'label': 'development (all data seen before)',
        'fields': {k: FIELDS[k] for k in ('correct', 'wrong', 'reference')},
        'schools': {'COMSATS': ['dev2', 'dev26'], 'DSU': ['dsu'], 'Bahria': ['bahria'], 'AUCSE': ['aucse'],
                    'TAR UMT': list(DEV_POOLED.values())},
        'units_of_sets': {'dev2': 'programme group', 'dev26': 'programme group', 'dsu': 'timetable group',
                          'bahria': 'source file', 'aucse': 'programme (both weeks)',
                          'tarumt-*': 'pooled per session only'},
        'selected_configuration': {'number': dev['selected'], 'content': dev['configs'][selected]['config']},
        'arms': arms})


def freeze(results, res):
    f = load(results / 'freeze_s.json')
    sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
    assert sha(results / 'freeze_s.json') == res['freeze_sha256'], 'results_S.json names another freeze'
    assert f['bootstrap']['definition'] == res['bootstrap_definition']
    recognisers = {'/'.join(PurePosixPath(n).parts[-2:]): h for n, h in f['recognisers_sha256'].items()}
    assert len(recognisers) == len(f['recognisers_sha256'])
    qwen = {k: f['qwen'][k] for k in ('model', 'revision', 'load', 'prompt_name', 'prompt', 'size', 'patch',
                                      'max_new_tokens', 'enable_thinking', 'sha256')}
    tests = {s: {'pages': len(t['pages']), 'files_on_tested_pages': len({p['file'] for p in t['pages']}),
                 'units': t['units'], 'reference_sha256': t['reference_sha256'], 'pdf_sha256': t['pdf_sha256']}
             for s, t in ((s, f['tests'][s]) for s in SCHOOLS)}
    write('selector_freeze.json', {
        'frozen_at': f['frozen_at'], 'freeze_s_sha256': res['freeze_sha256'], 'method': f['method'],
        'configuration_number': f['configuration_number'], 'configuration': f['configuration'],
        'repair': f['repair'], 'adapter': f['adapter'], 'H_config_name': f['H_config_name'],
        'H_config': f['H_config'], 'observation': f['observation'], 'arms': f['arms'], 'hypotheses': f['hypotheses'],
        'bootstrap': f['bootstrap'], 'code_sha256': f['sources_sha256'], 'recognisers_sha256': recognisers,
        'freeze_i8_sha256': f['freeze_i8_sha256'], 'freeze_h_sha256': f['freeze_h_sha256'],
        'dev_sha256': {PurePosixPath(n).name: h for n, h in f['dev_sha256'].items()}, 'qwen': qwen, 'tests': tests,
        'amendment_1': {
            'note': 'Made after the freeze and before any prediction; not part of the frozen hashes. Two large-format '
                    'TCD pages are shrunk for Windows OCR only, because they exceed its image size limit.',
            'file': 'exp_s_final_big.py',
            'sha256': sha(Path(__file__).resolve().parent / 'exp_s_final_big.py')}}, indent=1)


if __name__ == '__main__':
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    OUT = Path(__file__).resolve().parents[1] / 'results'
    OUT.mkdir(exist_ok=True)
    results = Path(sys.argv[1])
    res = load(results / 'results_S.json')
    test_counts(res)
    dev_counts(load(results / 'dev_s.json'))
    freeze(results, res)
