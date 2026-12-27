"""Collect every number the paper may use into numbers.json and numbers.tex.

Read only. Values come from the result JSON files in stair-auto/results. A value that exists in no JSON file is taken
from rounds.md, a log or the README by regular expression and is marked with "only_in": <file type>. Every value that
also appears in rounds.md is compared with it; differences are written to numbers.json["mismatches"].

Run:  python make_numbers.py      (needs pymupdf for the reference counts of Fig. 7)
"""
import csv
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SA = ROOT / 'stair-auto'
RES = SA / 'results'
ROUNDS = (RES / 'rounds.md').read_text(encoding='utf-8').splitlines()

LABELS = ('prespecified', 'exploratory', 'diagnostic', 'comparison', 'post hoc', 'descriptive')
NUMS = {}
CHECKS = {'compared': 0, 'ids': set()}
MISMATCHES = []
_cache = {}


def load(name):
    if name not in _cache:
        _cache[name] = json.loads((RES / name).read_text(encoding='utf-8'))
    return _cache[name]


def add(nid, value, unit, source, key, label, cond, only_in=None, derived=None):
    assert label in LABELS, label
    assert nid not in NUMS, nid
    NUMS[nid] = {'value': value, 'unit': unit, 'source': source, 'key': key, 'label': label, 'conditions': cond}
    if only_in:
        NUMS[nid]['only_in'] = only_in
    if derived:
        NUMS[nid]['derived'] = derived


def pick(obj, path):
    for p in path:
        obj = obj[p]
    return obj


def key_text(path):
    return '/'.join(str(p) for p in path)


PCT = ('F1', 'coverage', 'selective_risk', 'marginal_risk')
COUNTS = ('TP', 'FP', 'FN', 'ref', 'accepted')
FIELDS = ('course', 'weekday', 'start', 'end', 'venue')


def add_scores(prefix, fname, path, label, cond, counts=False, fields=False):
    """One score dictionary (F1, coverage, risks, counts, field accuracy) of one arm and condition."""
    d = pick(load(fname), path)
    src = 'stair-auto/results/' + fname
    for m in PCT:
        v = d.get(m)
        add(f'{prefix}.{m}', None if v is None else 100 * v, '%', src, key_text(path + [m]), label, cond)
    if counts:
        for m in COUNTS:
            if m in d:
                add(f'{prefix}.{m}', d[m], 'events', src, key_text(path + [m]), label, cond)
    if fields and d.get('field_accuracy'):
        for f in FIELDS:
            add(f'{prefix}.field_{f}', 100 * d['field_accuracy'][f], '%', src, key_text(path + ['field_accuracy', f]),
                label, cond)


def add_diff(prefix, fname, path, label, cond):
    d = pick(load(fname), path)
    src = 'stair-auto/results/' + fname
    for k in ('diff', 'low', 'high'):
        add(f'{prefix}.{k}', 100 * d[k], 'pp', src, key_text(path + [k]), label, cond)


def cond(**kw):
    return kw


# ------------------------------------------------------------------ round 8, external tests
ARMS_ALL = ['M0', 'M1', 'M2', 'M2b', 'M3', 'M4', 'M4-noA', 'M4-noB', 'M2-1page', 'M3-1page', 'M4-1page', 'R1-M2',
            'R1-M3', 'R1-M4', 'M4-noprefix', 'M4-nofrag', 'M4-nocheck', 'M4-noshape']
MAIN_ARMS = ['M0', 'M1', 'M2', 'M2b', 'M3', 'M4']
NORMAL_PARTS = ['all', 'clean', 'blur', 'jpeg40', 'half']


def external_i8():
    sets = {'tarumt_new': ('results_EXT_tarumt202601_i8.json', 'TAR UMT 202601 (seen school, later session)',
                           'prespecified'),
            'bahria': ('results_EXT_bahria2026_i8.json', 'Bahria 2026 (unseen school), whole session one batch',
                       'prespecified'),
            'bahria_perfile': ('results_EXT_bahria2026_i8_perfile.json',
                               'Bahria 2026, secondary analysis, one batch per PDF', 'prespecified')}
    for name, (fname, what, label) in sets.items():
        d = load(fname)
        for part in ('normal', 'lowres', 'occlude'):
            for arm in ARMS_ALL:
                if arm not in d[part]['arms']:
                    continue
                degradations = NORMAL_PARTS if part == 'normal' else ['all']
                for deg in degradations:
                    shown = ('normal' if deg == 'all' else deg) if part == 'normal' else part
                    pooled = deg == 'all'
                    add_scores(f'{name}.{shown}.{arm}', fname, [part, 'arms', arm, deg],
                               label if pooled else 'exploratory',
                               cond(set=what, degradation=shown, arm=arm, method='round 8 (freeze_i8)'),
                               counts=pooled, fields=pooled or deg == 'clean')
            if 'images' in d[part]:
                add(f'{name}.{part}.images', d[part]['images'], 'images', 'stair-auto/results/' + fname,
                    f'{part}/images', 'descriptive', cond(set=what, degradation=part))
        if name != 'bahria_perfile':
            for b in ('M4-M0', 'M4-M1', 'M4-M3'):
                if f'{b} F1' in d['normal']['bootstrap']:
                    add_diff(f'{name}.normal.boot.{b}', fname, ['normal', 'bootstrap', f'{b} F1'], 'prespecified',
                             cond(set=what, degradation='normal', comparison=f'{b} F1', method='round 8'))
        else:
            for part in ('normal', 'lowres', 'occlude'):
                add(f'{name}.{part}.withheld_files', len(d[part]['withheld_files']), 'files',
                    'stair-auto/results/' + fname, f'len({part}/withheld_files)', 'prespecified',
                    cond(set=what, degradation=part))


# ------------------------------------------------------------------ E1, layout given
def e1():
    names = {'bahria': 'Bahria 2026', 'tarumt': 'TAR UMT 202601', 'dsu': 'DSU'}
    for version in ('a', 'b'):
        for school, what in names.items():
            fname = f'results_EXT_e1{version}_{school}.json'
            given = 'cell boxes and field roles from the reference' + (
                ', weekday and times from the reference too' if version == 'b' else '; weekday and times read')
            d = load(fname)
            for part in ('normal', 'lowres', 'occlude'):
                for arm in MAIN_ARMS:
                    degradations = NORMAL_PARTS if part == 'normal' else ['all']
                    for deg in degradations:
                        shown = ('normal' if deg == 'all' else deg) if part == 'normal' else part
                        add_scores(f'eone{version}_{school}.{shown}.{arm}', fname, [part, 'arms', arm, deg],
                                   'diagnostic', cond(set=what, degradation=shown, arm=arm, given=given,
                                                      method='round 8 (freeze_i8)'),
                                   counts=deg == 'all', fields=deg in ('all', 'clean'))


# ------------------------------------------------------------------ A and B tests
def ab_tests():
    files = {'bahria': 'ab_i8_bahria2026.json', 'tarumt_new': 'ab_i8_tarumt202601.json',
             'eonea_bahria': 'ab_i8_e1a_bahria.json', 'eonea_tarumt': 'ab_i8_e1a_tarumt.json',
             'eoneb_bahria': 'ab_i8_e1b_bahria.json', 'eoneb_tarumt': 'ab_i8_e1b_tarumt.json',
             'dev': 'ab_i8_dev.json', 'devstress': 'ab_i8_dev_stress.json'}
    for name, fname in files.items():
        for key, block in load(fname).items():
            tail = key.rsplit(': ', 1)[1].split()       # "normal" or "normal dev2"
            part = tail[0]
            sub = name if len(tail) == 1 else f'{name}_{tail[1]}'
            confirm = name in ('bahria', 'tarumt_new') and part == 'normal'
            label = 'prespecified' if confirm else 'exploratory'
            add(f'ab.{sub}.{part}.timetables', block['timetables'], 'timetables', 'stair-auto/results/' + fname,
                f'{key}/timetables', 'descriptive', cond(set=sub, degradation=part))
            for cmp_name in ('M3-M2', 'M3-M2b', 'M4-M4-noA', 'M4-M4-noB'):
                if cmp_name in block:
                    add_diff(f'ab.{sub}.{part}.{cmp_name}', fname, [key, cmp_name], label,
                             cond(set=sub, degradation=part, comparison=cmp_name, unit_of_resampling='timetable',
                                  interval='95% paired bootstrap, 10000 resamples'))


# ------------------------------------------------------------------ development data, round 8
def development():
    sets = ['dev2', 'dev26', 'dsu', 'devT', 'devT_202305', 'devT_202205']
    for fname, parts in (('i8_iter2.json', ['normal']), ('i8_iter2_stress.json', ['lowres', 'occlude'])):
        d = load(fname)
        for part in parts:
            for s in sets:
                for arm in MAIN_ARMS + ['M4-noA', 'M4-noB']:
                    deg = 'all'
                    add_scores(f'dev_{s}.{part}.{arm}', fname, [part, s, 'arms', arm, deg], 'exploratory',
                               cond(set=s + ' (development data)', degradation=part, arm=arm,
                                    method='round 8, iteration 2'), counts=True)


# ------------------------------------------------------------------ history of external tests
def history():
    for tag, fname, label, note in (
            ('ttwo_frozen', 'results_R_round2b_T2.json', 'prespecified', 'frozen run'),
            ('ttwo_corrected', 'results_R_round2b_T2_corrected.json', 'post hoc',
             'after a label error in cal was corrected')):
        for arm in ('M0', 'M1', 'M2', 'M3', 'M4', 'M4-noA', 'M4-noB'):
            add_scores(f'{tag}.{arm}', fname, ['group@0.05', 'arms', arm, 'all'], label,
                       cond(set='COMSATS 2024 held-out split T2', degradation='normal', arm=arm, note=note,
                            method='round 2 (freeze_R_round2b)'), counts=True)
    for tag, ext, what in (('dsu_unchanged', 'E1', 'DSU, no change to the method'),
                           ('dsu_adapter', 'E2', 'DSU, with a hand-written layout adapter')):
        for arm in ('M0', 'M1', 'M4'):
            add_scores(f'{tag}.{arm}', 'results_EXT_DSU.json', [ext, 'normal', 'arms', arm, 'all'], 'prespecified',
                       cond(set=what, degradation='normal', arm=arm, method='round 2 (freeze_R_round2b)'), counts=True)
    for arm in ('M0', 'M1', 'M4', 'M4-noA', 'M4-noB'):
        add_scores(f'comsats_new.{arm}', 'results_EXT_comsats2026.json', ['normal', 'arms', arm, 'all'],
                   'prespecified', cond(set='COMSATS 2026', degradation='normal', arm=arm,
                                         method='round 6 (freeze_i6)'), counts=True)
    for b in ('M0', 'M1'):      # these two intervals are in no result file
        for k, pat in (('diff', rf'M4-{b} F1 \+(\d+\.\d+)'), ('low', rf'M4-{b} F1 \+\d+\.\d+ \[(\d+\.\d+)'),
                       ('high', rf'M4-{b} F1 \+\d+\.\d+ \[\d+\.\d+, (\d+\.\d+)')):
            from_rounds(f'comsats_new.boot.M4-{b}.{k}', 'Confirmation test: results (one run per file', pat, 'pp',
                        'prespecified', cond(set='COMSATS 2026', comparison=f'M4-{b} F1', method='round 6'))
    for tag, session in (('tarumt_new', '202601'), ('tarumt_mid', '202305'), ('tarumt_old', '202205')):
        fname = f'results_EXT_tarumt{session}.json'
        d = load(fname)
        src = 'stair-auto/results/' + fname
        for part in ('normal', 'lowres', 'occlude'):
            assert d[part]['withheld'] and 'arms' not in d[part]
            add(f'rseven_{tag}.{part}.withheld', 1, 'flag', src, f'{part}/withheld', 'prespecified',
                cond(set=f'TAR UMT {session}', degradation=part, method='round 7 (freeze_i7)'))
            add(f'rseven_{tag}.{part}.coverage', 0.0, '%', src, f'{part}/withheld (no events emitted)',
                'prespecified', cond(set=f'TAR UMT {session}', degradation=part, method='round 7 (freeze_i7)'),
                derived='withheld batch emits no event, so coverage is 0 and F1 and risk are not defined')


# ------------------------------------------------------------------ E2 and E3 baselines
def baselines():
    for school, what in (('bahria', 'Bahria 2026, all 115 clean pages'),
                         ('tarumt', 'TAR UMT 202601, 60 clean pages drawn with seed 0')):
        fname = f'results_EXT_e2_{school}.json'
        src = 'stair-auto/results/' + fname
        base = cond(set=what, degradation='clean')
        for arm in ('VLM', 'M0', 'M4'):
            add_scores(f'etwo_{school}.{arm}', fname, ['arms', arm], 'comparison',
                       cond(**base, arm='Qwen2.5-VL-3B' if arm == 'VLM' else arm, fields='all five'),
                       counts=True, fields=True)
        add_diff(f'etwo_{school}.boot.M4-VLM', fname, ['bootstrap', 'M4-VLM F1'], 'comparison', base)
        add_diff(f'etwo_{school}.boot.M0-VLM', fname, ['bootstrap', 'M0-VLM F1'], 'comparison', base)
        for k, unit in (('pages', 'pages'), ('no_event_pages', 'pages'), ('truncated_pages', 'pages'),
                        ('mean_seconds', 's'), ('peak_vram_gb', 'GB')):
            add(f'etwo_{school}.output.{k}', load(fname)['output'][k], unit, src, f'output/{k}', 'comparison', base)
        fname = f'results_EXT_e3_{school}.json'
        src = 'stair-auto/results/' + fname
        for block, tag, flds in (('all_fields', 'full', 'all five'),
                                 ('without_room', 'noroom', 'course, weekday, start, end (room ignored)')):
            for arm in ('trivia', 'qwen', 'M0', 'M4'):
                add_scores(f'ethree_{school}.{tag}.{arm}', fname, [block, 'arms', arm], 'comparison',
                           cond(**base, arm=arm, fields=flds), counts=True, fields=True)
            for b in ('M0-trivia', 'M0-qwen', 'M4-trivia', 'M4-qwen'):
                add_diff(f'ethree_{school}.{tag}.boot.{b}', fname, [block, 'bootstrap', f'{b} F1'], 'comparison',
                         cond(**base, comparison=f'{b} F1', fields=flds))
        for model in ('trivia', 'qwen'):
            for k, unit in (('pages', 'pages'), ('no_event_pages', 'pages'), ('truncated_pages', 'pages'),
                            ('mean_seconds', 's'), ('peak_vram_gb', 'GB')):
                add(f'ethree_{school}.output.{model}.{k}', load(fname)['output'][model][k], unit, src,
                    f'output/{model}/{k}', 'comparison', cond(**base, arm=model))


# ------------------------------------------------------------------ error analysis
def errors():
    for school, fname, what in (('bahria', 'err_i8_bahria2026.json', 'Bahria 2026'),
                                ('tarumt', 'err_i8_tarumt202601.json', 'TAR UMT 202601')):
        d = load(fname)
        src = 'stair-auto/results/' + fname
        for part in ('normal', 'lowres', 'occlude'):
            c = cond(set=what, degradation=part, arm='M4', method='round 8')
            for group in ('pooled', 'accepted_wrong_by_field', 'accepted_wrong_by_field_combination',
                          'course_error_kinds', 'venue_error_kinds'):
                for k, v in d[part][group].items():
                    add(f'err_{school}.{part}.{group}.{k}', v, 'events', src, f'{part}/{group}/{k}', 'post hoc', c)
            add(f'err_{school}.{part}.cells_without_template', d[part]['cells_without_template'], 'cells', src,
                f'{part}/cells_without_template', 'post hoc', c)


# ------------------------------------------------------------------ rounds-only and log-only values
def section(title, start=0):
    """Lines of the rounds.md section whose heading contains title -> [(line number, text)]."""
    for i in range(start, len(ROUNDS)):
        head = re.match(r'(#{2,}) ', ROUNDS[i])
        if head and title in ROUNDS[i]:
            out = [(i + 1, ROUNDS[i])]
            for j in range(i + 1, len(ROUNDS)):
                nxt = re.match(r'(#{2,}) ', ROUNDS[j])
                if nxt and len(nxt[1]) <= len(head[1]):
                    break
                out.append((j + 1, ROUNDS[j]))
            return out
    raise KeyError(title)


def from_rounds(nid, title, pattern, unit, label, c, cast=float):
    for n, line in section(title):
        m = re.search(pattern, line)
        if m:
            add(nid, cast(m[1].replace(',', '')), unit, 'stair-auto/results/rounds.md', f'line {n}: {pattern}', label,
                c, only_in='rounds.md')
            return
    raise KeyError(f'{nid}: {pattern} not found in "{title}"')


def file_counts():
    for tag, n, src, key in (('comsats_old', 1, 'stair-auto/stairauto/config.py', 'REAL_PDF (one file)'),
                             ('dsu', 2, 'stair-auto/stairauto/realtruth_dsu.py', 'FILES'),
                             ('nust', 1, 'stair-auto/results/results_EXT_nust.json', 'len(pdfs)')):
        add(f'data.{tag}.pdfs', n, 'files', src, key, 'descriptive', cond(set=tag))
    from_rounds('data.tarumt_sample.empty_pages', 'E3 results (frozen configurations',
                r'the (\d+) pages without output from either baseline', 'pages', 'descriptive',
                cond(set='TAR UMT 202601, the 60 pages of E2 and E3'), int)


def datasets():
    def put(nid, value, unit, fname, key, c, derived=None):
        add(nid, value, unit, 'stair-auto/results/' + fname, key, 'descriptive', c, derived=derived)

    r1 = load('results_R_round1.json')['data']
    for k in ('pages_total', 'pages_with_events'):
        put(f'data.comsats_old.{k}', r1[k], 'pages', 'results_R_round1.json', f'data/{k}', cond(set='COMSATS 2024'))
    for split, v in r1['splits'].items():
        put(f'data.comsats_old_{split}.groups', v['groups'], 'groups', 'results_R_round1.json',
            f'data/splits/{split}/groups', cond(set=f'COMSATS 2024 {split}'))
        put(f'data.comsats_old_{split}.pages', v['pages'], 'pages', 'results_R_round1.json',
            f'data/splits/{split}/pages', cond(set=f'COMSATS 2024 {split}'))
    t = 'reference correction (round-1 false exclusions)'
    for split in ('dev', 'cal', 'T1', 'T2'):
        from_rounds(f'data.comsats_old_{split}.events', t, rf'^\| {split}[^|]*\| \d+ -> (\d+)', 'events',
                    'descriptive', cond(set=f'COMSATS 2024 {split}', reference='round 2 (corrected)'), int)
    from_rounds('data.comsats_old_dev.excluded', t, r'^\| dev \|[^|]*\|[^|]*\| (\d+) incomplete', 'cells',
                'descriptive', cond(set='COMSATS 2024 dev'), int)
    from_rounds('data.comsats_old_cal.excluded', t, r'^\| cal \|[^|]*\|[^|]*\| (\d+) incomplete', 'cells',
                'descriptive', cond(set='COMSATS 2024 cal', note='incomplete source; one more cell is ambiguous'), int)
    from_rounds('data.comsats_old_cal.ambiguous', t, r'^\| cal \|.*, (\d+) ambiguous', 'cells', 'descriptive',
                cond(set='COMSATS 2024 cal'), int)
    from_rounds('data.comsats_old_T1.excluded', t, r'^\| T1 \|[^|]*\|[^|]*\| (\d+)', 'cells', 'descriptive',
                cond(set='COMSATS 2024 T1'), int)
    from_rounds('data.comsats_old_T2.excluded', t, r'^\| T2 .*\| (\d+) incomplete', 'cells', 'descriptive',
                cond(set='COMSATS 2024 T2'), int)

    dsu = load('results_EXT_DSU.json')
    put('data.dsu.pages', dsu['pool_pages'], 'pages', 'results_EXT_DSU.json', 'pool_pages', cond(set='DSU'))
    put('data.dsu.test_pages', dsu['test_pages'], 'pages', 'results_EXT_DSU.json', 'test_pages', cond(set='DSU'))
    put('data.dsu.test_events', dsu['test_reference_events'], 'events', 'results_EXT_DSU.json',
        'test_reference_events', cond(set='DSU test pages'))
    put('data.dsu.groups', len(dsu['groups']), 'groups', 'results_EXT_DSU.json', 'len(groups)', cond(set='DSU'))
    d8 = load('i8_iter2.json')['normal']
    t8 = load('i8_iter2_timetables.json')['normal']
    for tag, s in (('dsu', 'dsu'), ('devTwo', 'dev2'), ('comsats_new_dev', 'dev26'),
                   ('tarumt_mid_devT', 'devT_202305'), ('tarumt_old_devT', 'devT_202205')):
        put(f'data.{tag}.events' if tag != 'dsu' else 'data.dsu.events', d8[s]['arms']['M4']['all']['ref'] // 4,
            'events', 'i8_iter2.json', f'normal/{s}/arms/M4/all/ref', cond(set=s), derived='ref / 4 degradations')
        put(f'data.{tag}.timetables', len(t8[s]['M4']), 'timetables', 'i8_iter2_timetables.json',
            f'len(normal/{s}/M4)', cond(set=s))
    from_rounds('data.dsu.excluded', 'External-school test (DSU)',
                r'173 events, (\d+) excluded cells', 'cells', 'descriptive', cond(set='DSU'), int)

    c26 = load('results_EXT_comsats2026.json')
    put('data.comsats_new.pages', c26['normal']['images'] // 4, 'pages', 'results_EXT_comsats2026.json',
        'normal/images', cond(set='COMSATS 2026'), derived='images / 4 degradations')
    put('data.comsats_new.events', c26['normal']['arms']['M4']['all']['ref'] // 4, 'events',
        'results_EXT_comsats2026.json', 'normal/arms/M4/all/ref', cond(set='COMSATS 2026'), derived='ref / 4')
    put('data.comsats_new.pdfs', len(c26['pdfs']), 'files', 'results_EXT_comsats2026.json', 'len(pdfs)',
        cond(set='COMSATS 2026'))
    t = 'files and references, fixed before any prediction'
    from_rounds('data.comsats_new.pages_with_events', t, r'270 pages, (\d+) with events', 'pages', 'descriptive',
                cond(set='COMSATS 2026'), int)
    from_rounds('data.comsats_new.excluded', t, r'(\d+) cells\s*$', 'cells', 'descriptive', cond(set='COMSATS 2026'),
                int)
    from_rounds('data.comsats_new.groups', t, r'(\d+) groups, \d+ with events', 'groups', 'descriptive',
                cond(set='COMSATS 2026'), int)
    put('data.comsats_new_cal.events',
        NUMS['data.comsats_new.events']['value'] - NUMS['data.comsats_new_dev.events']['value'], 'events',
        'i8_iter2.json', 'total minus dev26', cond(set='cal26 (thresholds only)'),
        derived='data.comsats_new.events - data.comsats_new_dev.events')
    from_rounds('data.nust.pages', t, r'%PDF-1\.7, (\d+) pages', 'pages', 'descriptive', cond(set='NUST'), int)
    from_rounds('data.nust.events', t, r'^- (\d+) events \(16', 'events', 'descriptive', cond(set='NUST'), int)

    t = 'TAR UMT reference fixed (before any prediction)'
    for tag, session in (('tarumt_new', '202601'), ('tarumt_mid', '202305'), ('tarumt_old', '202205')):
        fname = f'results_EXT_tarumt{session}.json'
        d = load(fname)
        c = cond(set=f'TAR UMT {session}')
        put(f'data.{tag}.pdfs', len(d['pdfs']), 'files', fname, 'len(pdfs)', c)
        put(f'data.{tag}.pages', d['normal']['images'] // 4, 'pages', fname, 'normal/images', c,
            derived='images / 4 degradations')
        from_rounds(f'data.{tag}.events', t, rf'^\| {session} \|(?:[^|]*\|){{3}} (\d+)', 'events', 'descriptive', c,
                    int)
        from_rounds(f'data.{tag}.excluded', t, rf'^\| {session} \|(?:[^|]*\|){{4}} (\d+)', 'cells', 'descriptive', c,
                    int)
    from_rounds('data.tarumt_new.empty_pages', 'TAR UMT confirmation runs', r'202601 has (\d+) pages without events',
                'pages', 'descriptive', cond(set='TAR UMT 202601'), int)
    for tag, session in (('tarumt_mid', '202305'), ('tarumt_old', '202205')):
        from_rounds(f'data.{tag}.empty_pages', t, rf'^\| {session} \|[^|]*\|[^|]*\| (\d+)', 'pages', 'descriptive',
                    cond(set=f'TAR UMT {session}'), int)
    for tag, session, s in (('tarumt_mid', '202305', 'devT_202305'), ('tarumt_old', '202205', 'devT_202205')):
        put(f'data.{tag}_calT.events',
            NUMS[f'data.{tag}.events']['value'] - NUMS[f'data.{tag}_devT.events']['value'], 'events', 'i8_iter2.json',
            'session total minus devT', cond(set=f'calT part of {session} (thresholds only)'),
            derived=f'data.{tag}.events - data.{tag}_devT.events')

    bah = load('results_EXT_bahria2026_i8.json')
    c = cond(set='Bahria 2026')
    put('data.bahria.pdfs', len(bah['pdfs']), 'files', 'results_EXT_bahria2026_i8.json', 'len(pdfs)', c)
    put('data.bahria.pages', bah['normal']['images'] // 4, 'pages', 'results_EXT_bahria2026_i8.json', 'normal/images',
        c, derived='images / 4 degradations')
    put('data.bahria.events', bah['normal']['arms']['M4']['all']['ref'] // 4, 'events',
        'results_EXT_bahria2026_i8.json', 'normal/arms/M4/all/ref', c, derived='ref / 4')
    put('data.bahria.timetables', load('ab_i8_bahria2026.json')['results_EXT_bahria2026_i8.json: normal']['timetables'],
        'timetables', 'ab_i8_bahria2026.json', 'normal/timetables', c)
    from_rounds('data.bahria.excluded', 'Bahria reference built', r'1123 events, (\d+) cells excluded', 'cells',
                'descriptive', c, int)
    with open(ROOT / 'external-bahria2026' / 'manifest.csv', encoding='utf-8-sig') as f:
        rows = list(csv.DictReader(f))
    add('data.bahria.pdfs_downloaded', len(rows), 'files', 'external-bahria2026/manifest.csv', 'row count',
        'descriptive', c)
    from_rounds('data.bahria.pages_downloaded', 'Unseen school found', r'16 PDFs linked there, (\d+) pages', 'pages',
                'descriptive', c, int)
    put('data.tarumt_new.timetables',
        load('ab_i8_tarumt202601.json')['results_EXT_tarumt202601_i8.json: normal']['timetables'], 'timetables',
        'ab_i8_tarumt202601.json', 'normal/timetables', cond(set='TAR UMT 202601'))


def rounds_only():
    c = cond(set='C1 search for a further unseen school')
    from_rounds('cone.roundone.logged', 'C1 OUTCOME', r'^(\d+) candidates logged', 'candidates', 'descriptive', c, int)
    from_rounds('cone.roundtwo.last_place', 'C1 round 2, places 66 onwards', r'places 41-(\d+) used', 'candidates',
                'descriptive', c, int)
    add('cone.logged', NUMS['cone.roundtwo.last_place']['value'], 'candidates', 'stair-auto/results/rounds.md',
        'places 1-72 (round 1: 1-40, round 2: 41-72)', 'descriptive', c, only_in='rounds.md')
    text = '\n'.join(ROUNDS)
    dup = set(re.findall(r'candidates (42) \(Excelsior\) and (44)', text)[0]) | \
        set(re.findall(r'Also: no\. (47) \(BUET\)|no\. (47) \(BUET\) repeats', text)[0]) - {''}
    add('cone.duplicates', len(dup), 'candidates', 'stair-auto/results/rounds.md', 'duplicate notes: nos. 42, 44, 47',
        'descriptive', c, only_in='rounds.md')
    add('cone.distinct', NUMS['cone.logged']['value'] - len(dup), 'candidates', 'stair-auto/results/rounds.md',
        'logged minus duplicates', 'descriptive', c, only_in='rounds.md')
    add('cone.rounds', 2, 'rounds', 'stair-auto/results/rounds.md', 'C1 candidate log; C1 round 2 log', 'descriptive',
        c, only_in='rounds.md')
    add('cone.eligible', 0, 'schools', 'stair-auto/results/rounds.md', 'C1 ROUND 2 OUTCOME (final)', 'descriptive', c,
        only_in='rounds.md')

    t = 'TAR UMT 202601 with the round-8 freeze: RESULT'
    c = cond(set='TAR UMT 202601', degradation='blur', arm='M4')
    from_rounds('err_tarumt.blur.header_columns_found', t, r'only (\d+) of 28', 'columns', 'post hoc', c, int)
    add('err_tarumt.blur.header_columns_total', 28, 'columns', 'stair-auto/results/rounds.md', '15 of 28 time columns',
        'post hoc', c, only_in='rounds.md')
    from_rounds('err_tarumt.blur.header_cut_wrong', t, r'cut header: (\d+) of the 1083', 'events', 'post hoc', c, int)

    t = 'E3 results (frozen configurations'
    c = cond(set='Bahria 2026', degradation='clean', arm='trivia')
    from_rounds('ethree_bahria.trivia_empty_converter', t, r'^- Bahria: .*On (\d+) of them', 'pages', 'post hoc', c,
                int)
    for tag, pat in (('qwen', r'Bahria Qwen (\d+\.\d+),'), ('mfour', r'Bahria Qwen \d+\.\d+, M4 (\d+\.\d+)'),
                     ('trivia', r'M4 43\.29, TRivia (\d+\.\d+)')):
        from_rounds(f'ethree_bahria.loose_no_times.{tag}', t, pat, '%', 'post hoc',
                    cond(set='Bahria 2026', degradation='clean', scoring='loose text match, start and end ignored'))
    for tag, pat in (('qwen', r'TAR UMT Qwen (\d+\.\d+)'), ('mfour', r'TAR UMT Qwen \d+\.\d+, M4 (\d+\.\d+)'),
                     ('trivia', r'M4 98\.44, TRivia (\d+\.\d+)')):
        from_rounds(f'ethree_tarumt.loose_no_times.{tag}', t, pat, '%', 'post hoc',
                    cond(set='TAR UMT 202601', degradation='clean', scoring='loose text match, start and end ignored'))
    from_rounds('ethree_bahria.loose_no_end.qwen', t, r'Ignoring the end only, Bahria Qwen (\d+\.\d+)', '%',
                'post hoc', cond(set='Bahria 2026', degradation='clean', scoring='loose text match, end ignored'))
    t = 'E2: independent check'
    for nid, pat, school in (('course_day_only', r'course and day only \(merged\) (\d+\.\d+)', 'Bahria 2026'),
                             ('course_day_only_tarumt', r'course and day only \(merged\) \d+\.\d+ / (\d+\.\d+)',
                              'TAR UMT 202601')):
        from_rounds(f'etwo.loose.{nid}', t, pat, '%', 'post hoc',
                    cond(set=school, arm='Qwen2.5-VL-3B', scoring='course and day only, adjacent slots merged'))


def environment():
    readme = (SA / 'README.md').read_text(encoding='utf-8')
    m = re.search(r'RTX (\d{4}) (\d+)GB', readme)
    add('hw.gpu_model', int(m[1]), 'RTX model number', 'stair-auto/README.md', m[0], 'descriptive',
        cond(note='one consumer PC, NVIDIA GeForce RTX 3060'), only_in='README.md')
    add('hw.gpu_memory', int(m[2]), 'GB', 'stair-auto/README.md', m[0], 'descriptive', cond(), only_in='README.md')
    for tag, fname in (('bahria', 'run_EXT_bahria2026_i8.log'), ('tarumt', 'run_EXT_tarumt202601_i8.log')):
        lines = (RES / fname).read_text(encoding='utf-8', errors='replace').splitlines()
        images = load({'bahria': 'results_EXT_bahria2026_i8.json',
                       'tarumt': 'results_EXT_tarumt202601_i8.json'}[tag])['normal']['images']
        timing = next(x for x in lines if 'normal timing' in x)
        parts = {k: float(v) for k, v in re.findall(r"'(cpu_cut|gpu_rec|win_ocr)': ([\d.]+)", timing)}
        total = float(re.search(r'\[\s*([\d.]+)s\]', [x for x in lines if 'written' in x][-1])[1])
        c = cond(set=tag, note='GPU shared with another program during the run; from the run log, not a benchmark')
        add(f'time.{tag}.observe_seconds_per_image', sum(parts.values()) / images, 's', f'stair-auto/results/{fname}',
            'normal timing: (cpu_cut + gpu_rec + win_ocr) / normal images', 'descriptive', c, only_in='log',
            derived='image analysis and reading only; decoding, roles and gate not included')
        add(f'time.{tag}.run_seconds', total, 's', f'stair-auto/results/{fname}', 'time stamp of last written line',
            'descriptive', c, only_in='log', derived='whole run: normal, lowres, occlude and scoring')


def protocol():
    """Fixed settings."""
    f = load('freeze_i8.json')
    src = 'stair-auto/results/freeze_i8.json'
    add('setting.withhold_margin', f['margin'], 'score', src, 'margin', 'descriptive', cond())
    for k in ('M4',):
        add(f'setting.threshold.{k}', f['thresholds'][k], 'logit', src, f'thresholds/{k}', 'descriptive', cond(arm=k))
    add('setting.alpha', 100 * 0.05, '%', 'stair-auto/stairauto/pipeline.py', 'ALPHA', 'descriptive',
        cond(note='target marginal risk of conformal risk control'))
    add('setting.min_coverage', 85.0, '%', 'stair-auto/results/rounds.md', 'pass criteria', 'prespecified',
        cond(note='pass criterion fixed in a local log before the test (not a public registry)'), only_in='rounds.md')


# ------------------------------------------------------------------ pages shown in Fig. 7
def failure_pages():
    """Counts for the four Bahria pages of Fig. 7, from the saved predictions and the reference parser (text layer of
    the public PDFs; no OCR, no model). Only counts, times and no text of the pages are stored."""
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(SA))
    from stairauto import ref_bahria
    pdfs = [str((SA / p).resolve()) for p in load('results_EXT_bahria2026_i8.json')['pdfs']]
    parsed = ref_bahria.parse(pdfs)
    preds_file = 'preds_i8/ext_i8/bahria2026_i8/preds_normal.json'
    preds = load(preds_file)['M4']
    plain = lambda t: ''.join(str(t).lower().split())
    fields = ('course', 'weekday', 'start', 'end', 'venue')
    src = 'stair-auto/results/' + preds_file

    def put(nid, value, unit, pid, what):
        add(nid, value, unit, src, f'M4/{pid}|0|clean', 'post hoc',
            cond(set='Bahria 2026', degradation='clean', arm='M4', page_index=pid), derived=what)

    for tag, pid in (('a', 10), ('b', 37), ('c', 47), ('d', 83)):
        ref = parsed[pid]['events']
        events = preds.get(f'{pid}|0|clean', [])
        accepted = [e for e in events if e['eligible']]
        right = sum(any(all(plain(e[f]) == plain(r[f]) for f in fields) for r in ref) for e in accepted)
        put(f'figseven.{tag}.reference', len(ref), 'events', pid, 'reference events of the page')
        put(f'figseven.{tag}.accepted', len(accepted), 'events', pid, 'accepted events')
        put(f'figseven.{tag}.correct', right, 'events', pid, 'accepted events equal to a reference event')
        if tag == 'b':
            n = sum(any(plain(e['venue']) == plain(r['course']) for r in ref) for e in accepted)
            put('figseven.b.room_is_course', n, 'events', pid, 'accepted events whose room is a reference course')
        if tag == 'c':
            n = sum(plain(e['venue']).startswith('bee') for e in accepted)
            put('figseven.c.room_is_class_code', n, 'events', pid, 'accepted events whose room is the class code')
        if tag == 'd':
            r = next(x for x in ref if 'time_in_cell' in x['flags'] and x['start'] == '08:30')
            e = next(x for x in accepted if x['weekday'] == r['weekday'] and plain(x['course']) == plain(r['course']))
            for k, value in (('printed_start', r['start']), ('printed_end', r['end']), ('output_start', e['start']),
                             ('output_end', e['end'])):
                put(f'figseven.d.{k}', value, 'time', pid, 'first cell with a printed time')


# ------------------------------------------------------------------ comparison with rounds.md
def numbers_in(text):
    text = re.sub(r'\b(M\d[a-z]?(-[A-Za-z0-9]+)?|F1|E1[ab]?|jpeg40)\b', ' ', text)     # names that carry digits
    return [(float(x), len(x.split('.')[1]) if '.' in x else 0) for x in re.findall(r'[-+]?\d+(?:\.\d+)?', text)]


def compare(ids, title, pattern, skip_cell=True, scale=1.0, nth=0, after=None):
    """The numbers of the matching line (table rows: without the first cell) against the ids, in order.

    ids: list of value ids; None skips a number. scale: factor from the printed unit to the stored unit."""
    lines = section(title)
    if after:
        start = next(i for i, (_, x) in enumerate(lines) if re.search(after, x))
        lines = lines[start:]
    hits = [(n, x) for n, x in lines if re.search(pattern, x)]
    n, line = hits[nth]
    body = line
    if skip_cell and line.startswith('|'):
        body = '|'.join(line.split('|')[2:])
    else:
        m = re.search(pattern, line)
        body = line[m.end():]
    found = numbers_in(body)
    assert len(found) >= len(ids), (title, pattern, line, ids)
    for nid, (v, decimals) in zip(ids, found):
        if nid is None:
            continue
        CHECKS['compared'] += 1
        CHECKS['ids'].add(nid)
        mine = NUMS[nid]['value']
        printed = v * scale
        tolerance = 0.5 * 10 ** -decimals * abs(scale) + 1e-9
        if mine is None or abs(mine - printed) > tolerance:
            MISMATCHES.append({'id': nid, 'json': mine, 'rounds': printed, 'line': n, 'text': line.strip()[:160]})


def three(prefix):
    return [f'{prefix}.F1', f'{prefix}.coverage', f'{prefix}.selective_risk']


def diff3(prefix):
    return [f'{prefix}.diff', f'{prefix}.low', f'{prefix}.high']


def checks():
    t = 'TAR UMT 202601 with the round-8 freeze: RESULT'
    for arm in ('M0', 'M1', 'M2', 'M2b', 'M3', 'M4', 'M4-noA', 'M4-noB', 'M4-1page', 'M4-nocheck'):
        compare(sum((three(f'tarumt_new.{p}.{arm}') for p in ('normal', 'lowres', 'occlude')), []), t,
                rf'^\| {re.escape(arm)}( =[^|]*)? \|')
    for deg in ('clean', 'jpeg40', 'half', 'blur'):
        compare(three(f'tarumt_new.{deg}.M4'), t, rf'\b{deg} (?=\d)')
    compare([f'tarumt_new.normal.M4.{k}' for k in ('TP', 'FP', 'FN')], t, r'^M4 pooled counts, normal:')
    t = 'MAIN analysis: RESULT - FAILED'
    for arm in ('M0', 'M1', 'M2', 'M2b', 'M3', 'M4', 'M4-noA', 'M4-noB', 'M4-1page', 'M4-nocheck'):
        compare(sum((three(f'bahria.{p}.{arm}') for p in ('normal', 'lowres', 'occlude')), []), t,
                rf'^\| {re.escape(arm)}( =[^|]*)? \|')
    for deg in ('clean', 'jpeg40', 'half', 'blur'):
        compare(three(f'bahria.{deg}.M4'), t, rf'\b{deg} (?=\d)')
    compare([f'bahria.normal.M4.{k}' for k in ('TP', 'FP', 'FN')], t, r'M4 counts')
    compare(diff3('ab.bahria.normal.M3-M2') + diff3('ab.bahria.normal.M3-M2b'), t, r'^A\+B test \(unit = page\)[^:]*: normal')
    compare(diff3('ab.bahria.lowres.M3-M2') + diff3('ab.bahria.lowres.M3-M2b'), t, r'lowres(?= \+12)')
    t = 'SECONDARY analysis (one batch per PDF'
    for arm in ('M0', 'M1', 'M2', 'M2b', 'M3', 'M4'):
        compare(sum((three(f'bahria_perfile.{p}.{arm}') for p in ('normal', 'lowres', 'occlude')), []), t,
                rf'^\| {arm} \|')
    for version in ('E1 Bahria RESULT', 'E1 TAR UMT 202601 RESULT'):
        school = 'bahria' if 'Bahria' in version else 'tarumt'
        for arm in ('M0', 'M1', 'M2', 'M2b', 'M3', 'M4'):
            compare(sum((three(f'eone{v}_{school}.{p}.{arm}') for v in 'ab' for p in ('normal', 'lowres', 'occlude')),
                        []), version, rf'^\| {arm}( \([AB+]+\))? \|')
        for v in 'ab':
            for p in ('normal', 'lowres', 'occlude'):
                compare(diff3(f'ab.eone{v}_{school}.{p}.M3-M2') + diff3(f'ab.eone{v}_{school}.{p}.M3-M2b'), version,
                        rf'^- E1{v} {p}')
    t = 'E2 RESULT'
    for school, pats in (('bahria', (r'\| Bahria, 115 pages \| VLM', r'\| Bahria, same pages \| M0',
                                     r'\| Bahria, same pages \| M4')),
                         ('tarumt', (r'\| TAR UMT 202601, 60 pages', r'\| TAR UMT, same pages \| M0',
                                     r'\| TAR UMT, same pages \| M4'))):
        for arm, pat in zip(('VLM', 'M0', 'M4'), pats):
            ids = three(f'etwo_{school}.{arm}') + [f'etwo_{school}.{arm}.field_{f}' for f in FIELDS]
            line = next(x for _, x in section(t) if re.search(pat, x))
            cells = '|' + '|'.join(line.split('|')[3:])
            for nid, (v, d) in zip(ids, numbers_in(cells)):
                CHECKS['compared'] += 1
                CHECKS['ids'].add(nid)
                if abs(NUMS[nid]['value'] - v) > 0.5 * 10 ** -d + 1e-9:
                    MISMATCHES.append({'id': nid, 'json': NUMS[nid]['value'], 'rounds': v, 'text': line.strip()})
    compare(diff3('etwo_bahria.boot.M0-VLM') + diff3('etwo_bahria.boot.M4-VLM'), t,
            r'^F1 difference against the VLM[^:]*: Bahria M0')
    t = 'E3 results (frozen configurations'
    for school in ('bahria', 'tarumt'):
        for tag, block in (('full', 'all_fields'), ('noroom', 'without_room')):
            head = rf'^{school}, {block}'
            for arm in ('trivia', 'qwen', 'M0', 'M4'):
                compare(three(f'ethree_{school}.{tag}.{arm}') +
                        [f'ethree_{school}.{tag}.{arm}.field_{f}' for f in FIELDS], t, rf'^\| {arm} \|', after=head)
            line = next(x for _, x in section(t)[next(i for i, (_, y) in enumerate(section(t)) if re.search(head, y)):]
                        if x.startswith('F1 difference'))
            for b in ('M0-trivia', 'M0-qwen', 'M4-trivia', 'M4-qwen'):
                compare(diff3(f'ethree_{school}.{tag}.boot.{b}'), t, rf'{b} (?=-?\d)', after=head)
        for model in ('trivia', 'qwen'):
            keys = ('no_event_pages', 'pages', 'truncated_pages', 'mean_seconds', 'peak_vram_gb')
            idx = 0 if school == 'bahria' else 1
            compare([f'ethree_{school}.output.{model}.{k}' for k in keys], t, rf'^- {model}: no-event pages', nth=idx)

    t = 'Confirmation test: results (one run per file'
    compare(three('comsats_new.M0') + three('comsats_new.M1') + three('comsats_new.M4'), t,
            r'x 4 conditions\): M0 F1 ')
    compare(three('comsats_new.M4-noA') + three('comsats_new.M4-noB'), t, r'^  M4-noA (?=40\.)')
    t = 'Post-hoc label correction'
    line_ids = ['ttwo_corrected.M4.F1', 'ttwo_corrected.M4.coverage', 'ttwo_corrected.M4.selective_risk',
                'ttwo_frozen.M4.F1', 'ttwo_frozen.M4.coverage', 'ttwo_frozen.M4.selective_risk']
    compare(line_ids, t, r'^- M4(?= 0\.9436)', scale=100)
    compare(['ttwo_frozen.M4.F1', 'ttwo_frozen.M4.coverage', 'ttwo_frozen.M4.selective_risk'], t,
            r'^Primary arm M4, group@0\.05:', scale=100)
    t = 'External test (DSU): results'
    compare(three('dsu_adapter.M0') + three('dsu_adapter.M1'), t, r'^- E2 clean\+blur\+jpeg40\+half[^:]*: M0', after=None)
    compare(three('dsu_adapter.M4'), t, r'M4 (?=93\.02)')
    t = 'Round 8, iterations 1 and 2 (results)'
    for s, pat in (('dev2', r'dev2 '), ('dev26', r'dev26 '), ('dsu', r'DSU '), ('devT', r'devT ')):
        compare(three(f'dev_{s}.normal.M4'), t, rf'iteration 2: .*?{pat}(?=\d)')


# ------------------------------------------------------------------ reader-facing names
ARM_NAMES = {'0': 'Single OCR', '1': 'Vote', '2': 'A', '2b': 'B', '3': 'A+B', '4': 'Full'}
SET_NAMES = {'dsu': 'DSU dev', 'tarumt': 'TAR UMT 202601', 'bahria': 'Bahria 2026', 'tarumt_new': 'TAR UMT 202601',
             'VLM': 'Qwen2.5-VL-3B', 'trivia': 'TRivia-3B', 'qwen': 'Qwen3.5-9B'}
WORDS = (('devT_202305', 'TAR UMT dev 202305'), ('devT_202205', 'TAR UMT dev 202205'), ('devT', 'TAR UMT dev'),
         ('dev26', 'COMSATS 2026 dev'), ('dev2', 'COMSATS 2024 dev'), ('cal26', 'COMSATS 2026 calibration part'),
         ('calT', 'TAR UMT calibration'), ('cal', 'calibration part'), ('T1', 'second development part'),
         ('T2', 'held-out part'), ('E2 and E3', 'the baseline comparison'), ('E1a', 'layout given'),
         ('E1b', 'layout and times given'), ('E2', 'baseline comparison'), ('E3', 'baseline comparison'),
         ('normal', 'standard'), ('lowres', 'low resolution'), ('occlude', 'occluded'))


def arm_name(m):
    suffix = m[3] or ''
    name = ARM_NAMES[m[2]] + (', one page' if suffix == '-1page' else suffix.replace('-no', ' w/o '))
    return name + (' (R1)' if m[1] else '')


def reader_text(t):
    t = re.sub(r'(?<!R1)-(?=M\d)', ' minus ', t)
    t = re.sub(r'(R1-)?\bM(2b|[0-4])(-no[A-Za-z]+|-1page)?(?![A-Za-z0-9])', arm_name, t)
    t = re.sub(r'\beone([ab])_(tarumt|bahria)(_new)?\b', lambda m: SET_NAMES[m[2]] + ', layout '
               + ('given' if m[1] == 'a' else 'and times given'), t)
    t = re.sub(r'-(trivia|qwen)\b', lambda m: ' minus ' + SET_NAMES[m[1]], t)
    t = re.sub(r'\bdev(?:stress)?_(devT_20230\d|devT_20220\d|devT|dev26|dev2|dsu)\b',
               lambda m: 'DSU dev' if m[1] == 'dsu' else m[1], t)
    for old, new in (('comsats_old', 'COMSATS 2024'), ('nust', 'NUST'), ('dsu (development data)', 'DSU dev (development data)'),
                     ('calT part', 'TAR UMT calibration part'), ('held-out split T2', 'held-out part'),
                     ('jpeg40', 'JPEG 40'), ('C1 search', 'search')):
        t = t.replace(old, new)
    if t == 'half':
        return 'half resolution'
    for old, new in WORDS:
        t = re.sub(rf'(?<![A-Za-z0-9_]){old}(?![A-Za-z0-9_])', new, t)
    return t


def reader_names():
    """Conditions use the names of the paper; ids and macro names keep the internal codes."""
    for rec in NUMS.values():
        old = rec['conditions']
        new = {k: reader_text(SET_NAMES.get(x, x)) if isinstance(x, str) else x for k, x in old.items()}
        if 'arm' in old:
            new['arm_code'] = old['arm']
        rec['conditions'] = new


# ------------------------------------------------------------------ output
DIGITS = ('Zero', 'One', 'Two', 'Three', 'Four', 'Five', 'Six', 'Seven', 'Eight', 'Nine')
SPECIAL = {'M2b': 'MTwoB', 'F1': 'FOne'}


def macro(nid):
    out = ['N']
    for tok in re.split(r'[^A-Za-z0-9]+', nid):
        if not tok:
            continue
        tok = SPECIAL.get(tok, tok)
        tok = ''.join(DIGITS[int(ch)] if ch.isdigit() else ch for ch in tok)
        out.append(tok[0].upper() + tok[1:])
    return ''.join(out)


def show(v, unit):
    if v is None:
        return '--'
    if unit == 'time':
        return v
    if unit in ('%', 'pp'):
        s = f'{v:.2f}'
        if s == '-0.00':
            s = '0.00'
        return s
    if unit in ('s', 'GB'):
        return f'{v:.1f}'
    if isinstance(v, float) and not v.is_integer():
        return f'{v:.2f}'
    return str(int(v))


def main():
    external_i8()
    e1()
    ab_tests()
    development()
    history()
    baselines()
    errors()
    datasets()
    file_counts()
    rounds_only()
    environment()
    protocol()
    failure_pages()
    checks()
    reader_names()
    seen = {}
    for nid, rec in NUMS.items():
        name = macro(nid)
        assert re.fullmatch(r'[A-Za-z]+', name), (nid, name)
        assert name not in seen, (nid, seen[name])
        seen[name] = nid
        rec['macro'] = '\\' + name
        rec['display'] = show(rec['value'], rec['unit'])
    out = {'about': 'Every number the paper may use. Percentages are in %, differences in percentage points (pp). '
                    'standard = clean, blur, JPEG 40 and half resolution pooled. Conditions use the paper names; '
                    'ids and macro names keep internal codes (M0 Single OCR, M1 Vote, M2 A, M2b B, M3 A+B, M4 Full).',
           'rounds_md_comparison': {'values_compared': CHECKS['compared'], 'distinct_ids': len(CHECKS['ids']),
                                    'mismatches': len(MISMATCHES)},
           'mismatches': MISMATCHES, 'numbers': NUMS}
    (HERE / 'numbers.json').write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding='utf-8')
    tex = ['% generated by make_numbers.py; do not edit. -- means not defined (no accepted event).']
    tex += [f'\\newcommand{{{r["macro"]}}}{{{r["display"]}}}' for r in NUMS.values()]
    (HERE / 'numbers.tex').write_text('\n'.join(tex) + '\n', encoding='utf-8')
    print(f'numbers: {len(NUMS)}; compared with rounds.md: {CHECKS["compared"]} values '
          f'({len(CHECKS["ids"])} distinct); mismatches: {len(MISMATCHES)}')
    for m in MISMATCHES:
        print('  MISMATCH', m)


if __name__ == '__main__':
    sys.exit(main())
