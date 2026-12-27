"""Write the public derived files in ../results from the private result files of the project.

    python export_public_counts.py RESULTS_DIR

RESULTS_DIR holds results_EXT_*.json and freeze_i8.json, which are not part of the public repository (they were
produced from timetables that are not distributed here). Only integer counts, model numbers and source hashes are
written: no file name, no text read from a timetable, no reference string and no training pair.
"""
import json
import sys
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / 'results'
SETS = {'bahria2026': ('results_EXT_bahria2026_i8.json', 'results_EXT_e1a_bahria.json', 'b'),
        'tarumt202601': ('results_EXT_tarumt202601_i8.json', 'results_EXT_e1a_tarumt.json', 't')}
CONDITIONS = ('normal', 'lowres', 'occlude')


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def write(name, data, indent=None):
    text = json.dumps(data, indent=indent, separators=None if indent else (',', ':'))
    (OUT / name).write_text(text + '\n', encoding='utf-8', newline='\n')
    print('wrote', name, len(text), 'characters')


def counts(results):
    for set_name, (as_run, given, prefix) in SETS.items():
        runs = {'as_run': load(results / as_run), 'layout_given': load(results / given)}
        # one neutral id per timetable, shared by all runs, conditions and variants
        keys = sorted({k for d in runs.values() for c in CONDITIONS for t in d[c]['timetables'].values() for k in t})
        ids = {k: f'{prefix}{n:03d}' for n, k in enumerate(keys, 1)}
        out = {'set': set_name,
               'fields': {'correct': 'accepted events equal to the reference in all five fields (TP)',
                          'wrong': 'accepted events that are not (FP)',
                          'reference': 'reference events (TP + FN)'},
               'conditions': {'normal': 'standard condition: clean, blur, jpeg40 and half pooled',
                              'lowres': 'low resolution', 'occlude': 'partly occluded'}}
        if prefix == 'b':  # which timetables share a source file, without naming the file
            files = sorted({k.rsplit(':', 1)[0] for k in keys})
            number = {f: f'f{n:02d}' for n, f in enumerate(files, 1)}
            out['file_of_timetable'] = {ids[k]: number[k.rsplit(':', 1)[0]] for k in keys}
        for mode, data in runs.items():
            out[mode] = {}
            for cond in CONDITIONS:
                out[mode][cond] = {}
                for arm, table in data[cond]['timetables'].items():
                    rows = {ids[k]: {'correct': v['TP'], 'wrong': v['FP'], 'reference': v['TP'] + v['FN']}
                            for k, v in sorted(table.items())}
                    pooled = data[cond]['arms'][arm]['all']
                    total = {n: sum(r[n] for r in rows.values()) for n in ('correct', 'wrong', 'reference')}
                    assert (total['correct'], total['wrong'], total['reference']) == \
                        (pooled['TP'], pooled['FP'], pooled['ref']), (set_name, mode, cond, arm)
                    out[mode][cond][arm] = rows
        write(f'counts_{set_name}.json', out)


def feature_names(readers, use_a, use_b):
    """Names of the gate features, in the order built by stairauto/arms.py and arms2.py."""
    fields = ('course', 'venue')
    recognisers = [r for r in readers if r.startswith('rec_')]
    names = []
    for f in fields:
        names += [f'{f}_reads_equal_key', f'{f}_reads_equal_string', f'{f}_distinct_reads', f'{f}_nonempty_reads']
        names += [f'{f}_confidence_{r}' for r in recognisers]
        names += [f'{f}_confusable_characters', f'{f}_length', f'{f}_has_roman_tail']
    names += ['agree_start', 'agree_end', 'agree_day', 'page_sharpness', 'cell_sharpness', 'line_height']
    if use_b:
        names += ['axis_support', 'day_support', 'time_changed', 'gap_to_neighbour']
    for f in fields:
        names += [f'{f}_share_reads_equal', f'{f}_mean_read_distance', f'{f}_share_reads_longer',
                  f'{f}_share_reads_shorter']
    if use_a:
        for f in fields:
            names += [f'{f}_posterior', f'{f}_posterior_margin', f'{f}_log_support', f'{f}_own_share',
                      f'{f}_candidates']
        names += ['course_repaired', 'venue_repaired', 'course_completed']
    if use_b:
        names += ['room_agree', 'room_conflict', 'room_used_once', 'room_used_three_or_more']
    return names + ['unclaimed_line_count', 'unclaimed_line_width', 'prefix_support', 'cut_tail']


def r1_feature_names(readers):
    """The round-1 control arm R1-M4 uses arms.features with a vocabulary and none of the later features."""
    fields = ('course', 'venue')
    recognisers = [r for r in readers if r.startswith('rec_')]
    names = []
    for f in fields:
        names += [f'{f}_reads_equal_key', f'{f}_reads_equal_string', f'{f}_distinct_reads', f'{f}_nonempty_reads']
        names += [f'{f}_confidence_{r}' for r in recognisers]
        names += [f'{f}_confusable_characters', f'{f}_length', f'{f}_has_roman_tail']
    names += ['agree_start', 'agree_end', 'agree_day', 'page_sharpness', 'cell_sharpness', 'line_height']
    for f in fields:
        names += [f'{f}_vocabulary_support', f'{f}_vocabulary_rare', f'{f}_nearest_distance',
                  f'{f}_nearest_support', f'{f}_own_over_nearest', f'{f}_repaired']
    return names + ['axis_support', 'day_support', 'time_changed', 'gap_to_neighbour']


def model_summary(results):
    freeze = load(results / 'freeze_i8.json')
    model = freeze['model']
    gates = {}
    for arm, gate in model['gates'].items():
        if arm.startswith('R1-'):
            names = r1_feature_names(model['r1_order'])
        else:
            names = feature_names(model['readers'], use_a=arm != 'M4-noA', use_b=arm != 'M4-noB')
        assert len(names) == len(gate['mu']) == len(gate['sd']) == len(gate['w']) - 1, (arm, len(names), len(gate['mu']))
        gates[arm] = {'intercept': gate['w'][0],
                      'features': {n: {'weight': w, 'mean': m, 'sd': s}
                                   for n, w, m, s in zip(names, gate['w'][1:], gate['mu'], gate['sd'])}}
    keep = ('order', 'weights', 'r1_order', 'r1_weights', 'reader_F1', 'params', 'readers', 'min_height')
    write('model_summary.json', {
        'note': 'Numbers of the frozen round-8 model. The channel training pairs are not included (they hold text '
                'read from timetables).',
        'margin': freeze['margin'], 'thresholds': freeze['thresholds'],
        **{k: model[k] for k in keep}, 'gates': gates,
        'sources_sha256': freeze['sources'], 'analysis_sources_sha256': freeze['analysis_sources']}, indent=1)


if __name__ == '__main__':
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    OUT.mkdir(exist_ok=True)
    counts(Path(sys.argv[1]))
    model_summary(Path(sys.argv[1]))
