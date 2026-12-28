"""Numbers of the follow-up round (round 9: Hybrid, AUCSE) -> paper/data/round9.json.

    set STAIR_AUTO_CACHE=<cache folder>
    stair-auto\\.venv-gpu\\Scripts\\python paper\\data\\make_round9.py

Test results are copied from stair-auto/results/results_H_*.json. The post hoc arms and the mechanism counts at AUCSE
are recomputed from the cached round-9 observations. No image is read and no OCR or model is run. The script writes
round9.json only. It holds no teacher name.
"""
import collections
import json
import os
import sys
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
AUTO = ROOT / 'stair-auto'
os.environ.setdefault('STAIR_AUTO_CACHE', str(ROOT / 'stair-auto-cache'))
os.chdir(AUTO)                       # the frozen code uses paths relative to stair-auto
sys.path.insert(0, str(AUTO))

import ab_test                                                   # noqa: E402
import exp_h_final as F                                          # noqa: E402
import pymupdf                                                   # noqa: E402
from stairauto import (arms2, config, experiment, metrics, obs_i8, pipeline, ref_aucse, roles_i8, roman,  # noqa: E402
                       units)
from stairauto.channel import Channel                            # noqa: E402

numbers = {}


def put(key, value, source, label, unit=''):
    assert key not in numbers, key
    numbers[key] = {'value': value, 'unit': unit, 'source': source, 'label': label}


def pc(x):
    return round(100 * x, 2)


def load(name):
    return json.loads((config.RESULTS / name).read_text(encoding='utf-8'))


def put_arm(prefix, r, source, label):
    for k in ('TP', 'FP', 'FN'):
        put(f'{prefix}.{k}', r[k], source, label)
    for k in ('F1', 'coverage', 'selective_risk'):
        put(f'{prefix}.{k}', pc(r[k]), source, label, '%')
    for f, v in r['field_accuracy'].items():
        put(f'{prefix}.field.{f}', pc(v), source, label, '%')


def put_diff(prefix, d, source, label):
    for k in ('diff', 'low', 'high'):
        put(f'{prefix}.{k}', pc(d[k]), source, label, 'points')


# ---------------------------------------------------------------- 1. the test results as saved
LABEL = {'aucse': 'prespecified', 'bahria': 'exploratory', 'tarumt': 'exploratory'}
NAMES = {'M0': 'single', 'M4': 'full', 'qwen': 'qwen', 'H': 'hybrid', 'H-agree-1.0': 'hybrid_agree'}
for school, label in LABEL.items():
    r = load(f'results_H_{school}.json')
    source = f'stair-auto/results/results_H_{school}.json'
    part = r['all_pages']
    for k in ('pages', 'reference_events', 'units'):
        put(f'{school}.{k}', part[k], source, 'descriptive')
    for arm, name in NAMES.items():
        put_arm(f'{school}.{name}', part['arms'][arm], source, label)
    for pair, d in part['bootstrap'].items():
        put_diff(f'{school}.{pair}', d, source, label)
    for pair, d in r['pages_with_events']['bootstrap'].items():
        put_diff(f'{school}.pages_with_events.{pair}', d, source, label)
    a = r['H_detail']
    put(f'{school}.hybrid.pages_without_grid', a['pages_without_grid'], source, 'descriptive')
    for k in ('cells', 'cells_with_roles', 'cells_without_output'):
        put(f'{school}.hybrid.{k}', a[k], source, 'descriptive')
    for k in ('course', 'venue'):
        put(f'{school}.hybrid.role_audit.{k}', pc(a['role_audit'][k]), source, 'post hoc', '%')

# ---------------------------------------------------------------- 2. development pairs, Hybrid and full pipeline
dev = load('dev_h.json')
sessions = load('dev_h_sessions.json')
chosen = load('freeze_h.json')['config_name']
for s in ('dev2', 'dev26', 'dsu'):
    src = 'stair-auto/results/dev_h.json'
    put(f'dev.{s}.hybrid.F1', pc(dev['sets'][s]['H'][chosen]['F1']), src, 'exploratory', '%')
    put(f'dev.{s}.full.F1', pc(dev['sets'][s]['arms']['M4']['F1']), src, 'exploratory', '%')
    put(f'dev.{s}.pages', len(dev['pages'][s]), src, 'descriptive')
for s, v in sessions['sessions'].items():
    src = 'stair-auto/results/dev_h_sessions.json'
    put(f'dev.tarumt{s}.hybrid.F1', pc(v['arms'][chosen]['F1']), src, 'exploratory', '%')
    put(f'dev.tarumt{s}.full.F1', pc(v['arms']['M4']['F1']), src, 'exploratory', '%')
    put(f'dev.tarumt{s}.hybrid_pages', v['scored_pages'], src, 'descriptive')
    put(f'dev.tarumt{s}.full_batch_pages', v['batch_pages'], src, 'descriptive')
put('dev.hybrid.mean_F1', pc(sessions['table'][chosen]['mean_F1']), 'stair-auto/results/dev_h_sessions.json',
    'exploratory', '%')
freeze = load('freeze_h.json')['config']
put('hybrid.similarity', freeze['tau'], 'stair-auto/results/freeze_h.json', 'descriptive')
put('hybrid.min_share', freeze['min_share'], 'stair-auto/results/freeze_h.json', 'descriptive')

# ---------------------------------------------------------------- 3. AUCSE post hoc arms
frozen = F.setup()
base = F.base_of('aucse')
ARMS = ('M0', 'M2', 'M2b', 'M3', 'M4')
NAME = {'M0': 'single', 'M2': 'A', 'M2b': 'B', 'M3': 'AB', 'M4': 'full'}


def run(raw):
    composed, info = roles_i8.compose(raw, frozen['margin'])
    assert not info['withheld']
    obs_i8.mark_shapes(composed, raw)
    for o in composed:
        o['vocab_group'] = 'batch'
    obs = roman.apply(composed)
    teachers = arms2.teacher_strings(obs)
    preds = pipeline.apply(frozen['model'], obs, teachers)
    for n in pipeline.GATED_ALL:
        for events in preds[n].values():
            pipeline.accept(events, frozen['thresholds'][n])
    return preds, obs, teachers, info


preds, obs, teachers, info = run(base['raw'])
tr, unit = F.reference('aucse', base)
keys = [(p, 0, 'clean') for p in base['pages']]
preds = {a: {k: preds[a][k] for k in keys} for a in ARMS}
POST = 'stair-auto-cache/h_final/aucse/base.pkl (make_round9.py)'
table = {a: experiment.table_for(preds[a], tr, None, unit, ('clean',))[0]['all'] for a in ARMS}
EXPECT = {'M0': 96.32, 'M2': 85.79, 'M2b': 96.32, 'M3': 85.79, 'M4': 85.79}
assert {a: pc(table[a]['F1']) for a in ARMS} == EXPECT
for a in ARMS:
    put_arm(f'aucse.posthoc.{NAME[a]}', table[a], POST, 'post hoc')
for a in ('M0', 'M4'):                # the clean batch gives the counts of the prespecified run
    saved = load('results_H_aucse.json')['all_pages']['arms'][a]
    assert all(saved[k] == table[a][k] for k in ('TP', 'FP', 'FN'))
# the same arms with the protocol batch (four standard versions), scored on the clean pages: a check only
protocol_raw = json.loads((config.CACHE / 'auto_i8' / 'ext_h_aucse' / 'raw_normal.json').read_text(encoding='utf-8'))
protocol = run(protocol_raw)[0]
for a in ARMS:
    r = experiment.table_for({k: protocol[a][k] for k in keys}, tr, None, unit, ('clean',))[0]['all']
    put(f'aucse.protocol_batch.{NAME[a]}.F1', pc(r['F1']), 'raw_normal.json (make_round9.py)', 'post hoc', '%')
counts = units.timetable_counts(preds, tr, unit, ('clean',))
put_diff('aucse.posthoc.full-single', ab_test.difference(counts['M4'], counts['M0']), POST, 'post hoc')
put('aucse.teacher_strings', len(teachers), POST, 'descriptive')

# ---------------------------------------------------------------- 4. mechanism of component A at AUCSE
right_to_wrong = collections.Counter()
wrong_to_right = 0
for k in keys:
    t = tr[f'{k[0]}/{k[1]}']
    before, after = preds['M0'][k], preds['M2'][k]
    for x, y, was, now in zip(before, after, metrics.label(before, t), metrics.label(after, t)):
        assert x['box'] == y['box']
        if not was and now:
            assert x['venue'] == y['venue']
            right_to_wrong[x['course'], y['course']] += 1
        wrong_to_right += bool(was) and not now
assert dict(right_to_wrong) == {('Engineering Mathematics I', 'Engineering'): 8,
                                ('Engineering Mathematics II', 'Engineering'): 8,
                                ('C Programming', 'C Programmin g'): 4}, right_to_wrong
put('mech.right_to_wrong', sum(right_to_wrong.values()), POST, 'post hoc')
put('mech.wrong_to_right', wrong_to_right, POST, 'post hoc')
put('mech.engineering_I', 8, POST, 'post hoc')
put('mech.engineering_II', 8, POST, 'post hoc')
put('mech.c_programming', 4, POST, 'post hoc')

# cells whose course line was put in the teacher position and so entered the teacher strings
source_cells = [(o['inst'], n) for o in obs for n, c in enumerate(o['events'])
                if any(text == 'Mathematics I' and centred for text, centred in c.get('other', []))]
assert arms2.bare('Mathematics I') in teachers
assert arms2.is_teacher('Mathematics II', teachers) and arms2.bare('Mathematics II') not in teachers
put('mech.short_cells_course_as_teacher', len(source_cells), POST, 'post hoc')

# readings of the 20 cells before and after the teacher-name removal (the first step of A)
page = {tuple(k): arms2.Page(o, list(frozen['model']['weights']['course']), teachers)
        for o in obs for k in [(o['inst'], o['page'], o['condition'])]}
votes = arms2.Run(obs, frozen['model']['weights'], frozen['model']['order'][0], None, votes=True, use_a=False,
                  use_b=False, teachers=teachers)
cut = unread = 0
spaced_cells, plain_cells = 0, 0
for k in keys:
    for x, y, e in zip(preds['M0'][k], preds['M2'][k], votes.pages[k]):
        readings = e['raw']['clean'].values()
        if y['course'] == 'Engineering' and x['course'] != y['course']:
            cut += all(v == 'Engineering' for v in readings)
        if y['course'] == 'C Programmin g' and x['course'] != y['course']:
            plain_cells += all(v == 'C Programming' for v in e['raw']['course'].values())
        if any(v == 'C Programmin g' for v in readings):
            spaced_cells += 1
put('mech.cut_cells_all_readings_engineering', cut, POST, 'post hoc')
put('mech.c_programming_cells_all_readings_right', plain_cells, POST, 'post hoc')
put('mech.cells_read_with_gap', spaced_cells, POST, 'post hoc')
put('mech.readers', len(frozen['model']['weights']['course']), POST, 'descriptive')

# A with the teacher-name removal switched off (names no teacher list): what the removal step accounts for
a_run = arms2.Run(obs, frozen['model']['weights'], frozen['model']['order'][0], Channel(frozen['model']['pairs']),
                  votes=True, use_a=True, use_b=False, teachers=set())
a_run.decode(frozen['model']['params']['M2'])
no_removal = experiment.table_for(a_run.pages, tr, None, unit, ('clean',))[0]['all']
for k in ('TP', 'FP', 'FN'):
    put(f'mech.A_without_removal.{k}', no_removal[k], POST, 'post hoc')
put('mech.A_without_removal.F1', pc(no_removal['F1']), POST, 'post hoc', '%')

# ---------------------------------------------------------------- 5. venue strings of the model at AUCSE
saved = json.loads((config.RESULTS / 'preds_h' / 'aucse' / 'preds.json').read_text(encoding='utf-8'))['qwen']
venues = [' '.join(str(e['venue']).split()) for events in saved.values() for e in events]
other = [v for v in venues if not ref_aucse.ROOM.fullmatch(v)]
course_names = {e['course'].casefold() for events in tr.values() for e in events}
src = 'stair-auto/results/preds_h/aucse/preds.json (make_round9.py)'
put('qwen_venue.total', len(venues), src, 'post hoc')
put('qwen_venue.not_room_code', len(other), src, 'post hoc')
put('qwen_venue.empty', sum(not v for v in other), src, 'post hoc')
put('qwen_venue.course_name', sum(v.casefold() in course_names for v in other), src, 'post hoc')
put('qwen_venue.rule', r'not a full match of AU\d[- ]?\d{3,4}[A-Z]? after collapsing white space',
    'stair-auto/stairauto/ref_aucse.py ROOM', 'descriptive')

# ---------------------------------------------------------------- 6. the reference
pdf = F.AUCSE_PDF
extracted = ref_aucse.extract([pdf])
src = 'external-aucse PDF text layer (make_round9.py, stairauto/ref_aucse.py)'
titles = {p: r['title'] for p, r in extracted.items()}
with_events = [p for p, r in extracted.items() if r['events']]
programme = lambda p: titles[p].rsplit(', Week', 1)[0]
put('ref.pages', len(extracted), src, 'descriptive')
put('ref.pages_with_events', len(with_events), src, 'descriptive')
put('ref.events', sum(len(r['events']) for r in extracted.values()), src, 'descriptive')
put('ref.excluded_no_room', sum(why == 'no_room' for r in extracted.values() for why, *_ in r['excluded']), src,
    'descriptive')
put('ref.programmes', len({programme(p) for p in extracted}), src, 'descriptive')
put('ref.programmes_with_events', len({programme(p) for p in with_events}), src, 'descriptive')
with pymupdf.open(pdf) as doc:
    rooms = sum(bool(ref_aucse.ROOM.fullmatch(' '.join(line.split()))) for p in doc
                for line in p.get_text().splitlines())
put('ref.room_strings', rooms, src, 'descriptive')
put('ref.room_strings_in_page_headers', rooms - numbers['ref.events']['value'], src, 'descriptive')
put('search.min_events', 300, 'stair-auto/results/rounds.md (candidate rules of the confirmatory search)', 'descriptive')
put('chula.not_whole_columns_cells', 6, 'stair-auto/results/rounds.md (round 9, stage 1)', 'descriptive')
put('chula.cells', 118, 'stair-auto/results/rounds.md (round 9, stage 1)', 'descriptive')
put('chula.share', round(100 * 6 / 118, 2), 'stair-auto/results/rounds.md (round 9, stage 1)', 'descriptive', '%')

(HERE / 'round9.json').write_text(json.dumps({'about': __doc__.split('\n')[0], 'numbers': numbers}, indent=1),
                                  encoding='utf-8')
for k, v in numbers.items():
    if k.startswith(('aucse.posthoc', 'aucse.protocol', 'mech', 'qwen_venue', 'ref.', 'aucse.teacher')) \
            and '.field.' not in k:
        print(k, v['value'])
print(len(numbers), 'values written')
