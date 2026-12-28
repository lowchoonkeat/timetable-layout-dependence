"""Numbers of round 10 and of the v4 corrections -> paper/data/round10.json.

    set STAIR_AUTO_CACHE=<cache folder>
    stair-auto\\.venv\\Scripts\\python paper\\data\\make_round10.py

Test and development values are copied from stair-auto/results. Post hoc values (field subsets of the whole-page
model, where each page stops, Bahria intervals by source file, the vote on TAR UMT 202601, the calibration
timetables without events) are recomputed from saved predictions, cached observations and the page images of the
cache. No OCR and no model is run. The script writes round10.json only. It holds no personal name.
"""
import collections
import json
import os
import sys
from pathlib import Path

sys.dont_write_bytecode = True
os.environ['CUDA_VISIBLE_DEVICES'] = ''
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
AUTO = ROOT / 'stair-auto'
os.environ.setdefault('STAIR_AUTO_CACHE', str(ROOT / 'stair-auto-cache'))
os.chdir(AUTO)                       # the frozen code uses paths relative to stair-auto
sys.path.insert(0, str(AUTO))

import cv2                                                       # noqa: E402
import numpy as np                                               # noqa: E402

import ab_test                                                   # noqa: E402
import exp_h                                                     # noqa: E402
import exp_h_final as F                                          # noqa: E402
import exp_s_final as E                                          # noqa: E402
import run_i8                                                    # noqa: E402
from stairauto import (arms2, config, data8, experiment, layout, layout_auto, layout_i8, layout_real2,  # noqa: E402
                       pipeline, roles_i8, roles_vlm, roman)

numbers = {}
CACHE = config.CACHE
SCHOOLS = ('excelsior', 'tcd', 'laikipia')


def put(key, value, source, label, unit=''):
    assert key not in numbers, key
    numbers[key] = {'value': value, 'unit': unit, 'source': source, 'label': label}


def pc(x):
    return None if x is None else round(100 * x, 2)


def load(name):
    return json.loads((config.RESULTS / name).read_text(encoding='utf-8'))


def put_diff(prefix, d, source, label):
    for k in ('diff', 'low', 'high'):
        put(f'{prefix}.{k}', pc(d[k]), source, label, 'points')


def norm(e, fields):
    """The paper's exact comparison: collapsed white space, dashes unified."""
    return tuple(' '.join(str(e[f] if e[f] is not None else '').replace('–', '-').replace('—', '-').split())
                 for f in fields)


# ---------------------------------------------------------------- a. the test as saved
res = load('results_S.json')
SRC = 'stair-auto/results/results_S.json'
ARMS = ('M0', 'M2b', 'M4', 'M0_no_adapter', 'M4_no_adapter', 'H', 'S', 'S_without_repair', 'qwen',
        'qwen_no_empty_room', 'best_of_M4_H')
for s in SCHOOLS:
    part = res['schools'][s]
    for k in ('pages', 'reference_events', 'units'):
        put(f's.{s}.{k}', part[k], SRC, 'descriptive')
    for a in ARMS:
        r = part['arms'][a]
        for k in ('TP', 'FP', 'FN'):
            put(f's.{s}.{a}.{k}', r[k], SRC, 'prespecified')
        for k in ('F1', 'coverage', 'selective_risk'):
            put(f's.{s}.{a}.{k}', pc(r[k]), SRC, 'prespecified', '%')
        for f, v in (r['field_accuracy'] or {}).items():
            put(f's.{s}.{a}.field.{f}', pc(v), SRC, 'post hoc', '%')
    for pair, d in part['bootstrap'].items():
        put_diff(f's.{s}.{pair}', d, SRC, 'prespecified')
for key, name in (('pooled', 'pooled'), ('sensitivity_without_excelsior', 'without_excelsior')):
    part = res[key]
    for a, v in part['mean_F1'].items():
        put(f's.{name}.{a}.F1', pc(v), SRC, 'prespecified', '%')
    for pair, d in part['difference'].items():
        put_diff(f's.{name}.{pair}', d, SRC, 'prespecified')
    for h, v in part['hypotheses'].items():
        put(f's.{name}.{h}', v, SRC, 'prespecified')
put('s.total_reference_events', sum(res['schools'][s]['reference_events'] for s in SCHOOLS), SRC, 'descriptive')
put('s.total_pages', sum(res['schools'][s]['pages'] for s in SCHOOLS), SRC, 'descriptive')
s_accept = sum(res['schools'][s]['arms']['S']['TP'] + res['schools'][s]['arms']['S']['FP'] for s in SCHOOLS)
put('s.S_accepted', s_accept, SRC, 'prespecified')
put('s.S_accepted_correct', sum(res['schools'][s]['arms']['S']['TP'] for s in SCHOOLS), SRC, 'prespecified')

# ---------------------------------------------------------------- b. whole-page model on subsets of the fields
SUBSETS = {'course': ('course',), 'course_room': ('course', 'venue'),
           'course_room_day': ('course', 'venue', 'weekday'), 'day_time': ('weekday', 'start', 'end'),
           'all': ('course', 'weekday', 'start', 'end', 'venue')}
SRC_B = 'stair-auto/results/preds_s/*/preds.json + external-r10-*/reference.json (make_round10.py)'
mean = collections.defaultdict(float)
for s in SCHOOLS:
    ref = json.loads((ROOT / f'external-r10-{s}' / 'reference.json').read_text(encoding='utf-8'))
    preds = json.loads((config.RESULTS / 'preds_s' / s / 'preds.json').read_text(encoding='utf-8'))['qwen']
    for name, fields in SUBSETS.items():
        tp = n_pred = n_ref = 0
        for pid, page in ref['pages'].items():
            key = f'{pid}|0|clean'
            if key not in preds:
                continue
            got = [e for e in preds[key] if e.get('eligible', True)]
            tp += sum((collections.Counter(norm(e, fields) for e in got)
                       & collections.Counter(norm(e, fields) for e in page['events'])).values())
            n_pred += len(got)
            n_ref += len(page['events'])
        f1 = 200 * tp / (n_pred + n_ref)
        put(f'qwen_fields.{s}.{name}', round(f1, 2), SRC_B, 'post hoc', '%')
        mean[name] += f1 / len(SCHOOLS)
    assert numbers[f'qwen_fields.{s}.all']['value'] == numbers[f's.{s}.qwen.F1']['value'], s
for name, v in mean.items():
    put(f'qwen_fields.mean.{name}', round(v, 2), SRC_B, 'post hoc', '%')

# ---------------------------------------------------------------- c. development table of S
dev = load('dev_s.json')
SRC_C = 'stair-auto/results/dev_s.json'
DEV = ('COMSATS', 'DSU', 'TARUMT', 'Bahria', 'AUCSE')
for a in ('M0', 'M2b', 'M4', 'H', 'S', 'S_without_repair', 'best_of_M4_H'):
    x = dev['arms'][a]
    for s in DEV:
        put(f'dev.{a}.{s}', pc(x['schools'][s]['F1']), SRC_C, 'exploratory', '%')
    put(f'dev.{a}.mean', pc(x['mean_F1_schools']), SRC_C, 'exploratory', '%')
for s in DEV:
    put(f'dev.loso.{s}', pc(dev['loso'][s]['held_out']['F1']), SRC_C, 'exploratory', '%')
put('dev.loso.mean', pc(dev['loso_mean_F1']['held_out']), SRC_C, 'exploratory', '%')
put('dev.loso.mean_without_repair', pc(dev['loso_mean_F1']['held_out_without_repair']), SRC_C, 'exploratory', '%')
put('dev.configurations', len(dev['configs']), SRC_C, 'descriptive')
put('dev.selected', dev['selected'], SRC_C, 'descriptive')
group = dev['choices']['3/bahria']['groups'][0]
put('dev.bahria.score_H', round(group['score']['H'], 3), SRC_C, 'exploratory')
put('dev.bahria.score_M4', round(group['score']['M4'], 3), SRC_C, 'exploratory')
assert group['chosen'] == 'H'
loso_bahria = [dev['configs'][c]['schools'] for c in dev['configs']]
others = lambda x: sum(x[s]['F1'] for s in DEV if s != 'Bahria') / 4
top = max(others(x) for x in loso_bahria)
tied = [x for x in loso_bahria if others(x) >= top - 0.002]
put('dev.bahria.tied_configurations', len(tied), SRC_C, 'exploratory')
put('dev.bahria.tied_low', pc(min(x['Bahria']['F1'] for x in tied)), SRC_C, 'exploratory', '%')
put('dev.bahria.tied_high', pc(max(x['Bahria']['F1'] for x in tied)), SRC_C, 'exploratory', '%')

# ---------------------------------------------------------------- d. where each page of the three schools stops
SRC_D = 'stair-auto-cache/s10/final (make_round10.py, image-only grid stage) and results/preds_s'


def why_no_grid(gray):
    """layout_i8.grid with the condition that returned None. -> (reason, details of the header candidates)."""
    h, w = gray.shape
    unit = layout_i8.text_unit(gray)
    horiz, vert = layout_real2._ruling(gray)
    mask = cv2.dilate(((horiz | vert) * 255).astype(np.uint8), np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return 'no ruling', []
    tx, ty, tw, th = cv2.boundingRect(max(contours, key=lambda c: cv2.boundingRect(c)[2] * cv2.boundingRect(c)[3]))
    if tw < w * 0.5 or th < h * 0.4:
        return 'table too small', []
    free = np.zeros_like(mask)
    free[ty:ty + th, tx:tx + tw] = 255 - mask[ty:ty + th, tx:tx + tw]
    n, _, stats, _ = cv2.connectedComponentsWithStats(free, connectivity=4)
    boxes = [(int(x) + 1, int(y) + 1, int(x + bw) - 1, int(y + bh) - 1) for x, y, bw, bh, area in stats[1:n]
             if bw > 1.2 * unit and bh > 1.2 * unit and area > 0.6 * bw * bh]
    if len(boxes) < 12:
        return 'fewer than 12 boxes', []
    inked = {b: layout_i8.labelled(gray, b, unit) for b in boxes}
    found = []
    for top in sorted({b[1] for b in boxes}):
        row = [b for b in boxes if 0 <= b[1] - top < 0.8 * unit]
        marked = [b for b in row if inked[b]]
        if len(marked) < 3:
            continue
        middle = float(np.median([b[2] - b[0] for b in marked]))
        regular = [b for b in row if abs(b[2] - b[0] - middle) < 0.15 * middle]
        good = [b for b in regular if inked[b]]
        if len(good) < 3 or len(good) < 0.6 * len(regular):
            continue
        below = [b for b in boxes if b[1] - top > -h * 0.02]
        left = min(b[0] for b in below)
        header = sorted(b for b in below if 0 <= b[1] - top < 0.8 * unit and b[0] - left > max(unit, w * 0.02))
        if len(header) < 3:
            continue
        bottom = float(np.median([b[3] for b in header]))
        days = sorted((b for b in below if b[0] - left < w * 0.02 and b[1] > bottom - unit), key=lambda b: b[1])
        if days:
            wide = float(np.median([b[2] - b[0] for b in days]))
            days = [b for b in days if abs(b[2] - b[0] - wide) < 0.2 * wide]
        # cells whose left edge lies just beyond the search strip of the day column
        shifted = [b for b in below if 0.02 * w <= b[0] - left < 0.05 * w and b[1] > bottom - unit]
        found.append({'header': len(header), 'days': len(days), 'shifted': len(shifted), 'left': left})
        if len(days) >= 3:
            return 'grid found', found
    return ('fewer than 3 day cells' if found else 'no accepted header row'), found


REASONS = ('table too small', 'fewer than 12 boxes', 'no accepted header row', 'fewer than 3 day cells')
frozen = F.setup()
for s in SCHOOLS:
    raw = json.loads((CACHE / 's10' / 'final' / s / 'raw_wide.json').read_text(encoding='utf-8'))
    preds = json.loads((config.RESULTS / 'preds_s' / s / 'preds.json').read_text(encoding='utf-8'))['S']
    reasons = collections.Counter()
    days, shifted, repaired = collections.Counter(), collections.Counter(), 0
    stop = collections.Counter()
    for o in raw:
        events = len(preds.get(f"{o['inst']}|0|clean", []))
        if o['layout_ok']:
            stop['events' if events else 'no_events'] += 1
            continue
        assert not events
        stop['no_grid'] += 1
        gray = layout.read_gray(o['path'])
        assert layout_i8.grid(gray) is None
        reason, found = why_no_grid(gray)
        assert reason in REASONS, reason
        reasons[reason] += 1
        if s == 'laikipia':
            days[found[0]['days']] += 1
            shifted[found[0]['shifted']] += 1
            # counterfactual, a diagnosis only: blank the light pixels of the day column (the coloured bar)
            clean = gray.copy()
            left = found[0]['left']
            strip = clean[:, left - 12:left + 111]
            strip[strip > 100] = 255
            again = layout_i8.grid(clean)
            repaired += again is not None and len(again[1]) == 5
    put(f'stop.{s}.no_grid', stop['no_grid'], SRC_D, 'post hoc')
    put(f'stop.{s}.no_events', stop['no_events'], SRC_D, 'post hoc')
    put(f'stop.{s}.events_pages', stop['events'], SRC_D, 'post hoc')
    put(f'stop.{s}.events', sum(map(len, preds.values())), SRC_D, 'post hoc')
    for r in REASONS:
        put(f'stop.{s}.reason.{r.replace(" ", "_")}', reasons[r], SRC_D, 'post hoc')
    if s == 'laikipia':
        assert set(days) == {1} and set(shifted) == {4}, (days, shifted)
        put('stop.laikipia.day_cells_found', 1, SRC_D, 'post hoc')
        put('stop.laikipia.day_cells_shifted', 4, SRC_D, 'post hoc')
        put('stop.laikipia.pages_with_five_days_without_bar', repaired, SRC_D, 'post hoc')
    records = layout_auto.cell_values(raw)
    put(f'stop.{s}.cells', len(records), SRC_D, 'post hoc')
    if not records:
        continue
    info = roles_i8.compose(raw, frozen['margin'])[1]
    put(f'stop.{s}.roles_withheld', bool(info['withheld']), SRC_D, 'post hoc')
    put(f'stop.{s}.roles_margin', round(info['margin'], 3), SRC_D, 'post hoc')
    put(f'stop.{s}.templates', len(info['templates']), SRC_D, 'post hoc')
    put(f'stop.{s}.template_positions', len(info['templates'][0]['slots']), SRC_D, 'post hoc')
    rows = [json.loads(x) for x in open(CACHE / 's10' / 'final' / s / 'qwen35_short_2000.jsonl', encoding='utf-8')]
    by_path = {r['path']: r for r in rows}
    from stairauto import vlm_events
    vlm = {(o['inst'], 0): vlm_events.from_json(by_path[o['path']]['text']) for o in raw}
    best, units = roles_vlm.decide(records, vlm, exp_h.CONFIGS[E.H_NAME])
    why = collections.Counter(u['why'] for u in units)
    put(f'stop.{s}.H_units', len(units), SRC_D, 'post hoc')
    for k, name in (('fewer than two slots', 'fewer_than_two_positions'), ('tie', 'tie'), ('support', 'support'),
                    (None, 'decided')):
        put(f'stop.{s}.H_units_{name}', why[k], SRC_D, 'post hoc')
    put(f'stop.{s}.H_cells', sum(x is not None for x in best), SRC_D, 'post hoc')

# ---------------------------------------------------------------- e. Bahria intervals by source file
SRC_E = 'saved per-page counts of stair-auto/results, summed by source file (make_round10.py)'


def by_file(counts):
    out = collections.defaultdict(lambda: {'TP': 0, 'FP': 0, 'FN': 0})
    for k, v in counts.items():
        v = v if isinstance(v, dict) else dict(zip(('TP', 'FP', 'FN'), v))
        f = k.rsplit(':', 1)[0]
        for x in ('TP', 'FP', 'FN'):
            out[f][x] += v[x]
    return dict(out)


def files_diff(key, a, b, label):
    a, b = by_file(a), by_file(b)
    put_diff(f'file.{key}', ab_test.difference(a, b), SRC_E, label)
    put(f'file.{key}.units', len(a), SRC_E, 'descriptive')


for run, fname in (('run', 'results_EXT_bahria2026_i8.json'), ('given', 'results_EXT_e1a_bahria.json'),
                   ('times', 'results_EXT_e1b_bahria.json')):
    d = load(fname)
    for cond in ('normal', 'lowres', 'occlude'):
        t = d[cond]['timetables']
        files_diff(f'{run}.{cond}.AB-A', t['M3'], t['M2'], 'exploratory')
        files_diff(f'{run}.{cond}.AB-B', t['M3'], t['M2b'], 'exploratory')
e2, e3 = load('results_EXT_e2_bahria.json')['timetables'], load('results_EXT_e3_bahria.json')['all_fields']
files_diff('full-qwen25', e2['M4'], e2['VLM'], 'exploratory')
files_diff('full-trivia', e3['timetables']['M4'], e3['timetables']['trivia'], 'exploratory')
files_diff('full-qwen35', e3['timetables']['M4'], e3['timetables']['qwen'], 'exploratory')
hb = load('results_H_bahria.json')
pdfs = load('results_EXT_bahria2026_i8.json')['pdfs']
from stairauto import ref_bahria                                 # noqa: E402
parsed = ref_bahria.parse(pdfs)


def pages_to_keys(counts):
    """{group of the reference: counts} -> the same; the group name starts with the source file."""
    return {(k if ':' in k else f'{k}:0'): v for k, v in counts.items()}


assert all(':' in k for k in hb['all_pages']['counts']['H']), list(hb['all_pages']['counts']['H'])[:3]
c = hb['all_pages']['counts']
files_diff('hybrid-full', c['H'], c['M4'], 'exploratory')
files_diff('hybrid-qwen', c['H'], c['qwen'], 'exploratory')
single = json.loads((HERE / 'intervals.json').read_text(encoding='utf-8'))['bahria_by_file']
for k in ('F1', 'coverage', 'risk'):
    for name, v in zip(('value', 'low', 'high'), single[k]):
        put(f'file.single.{k}.{name}', round(v, 2), 'paper/data/intervals.json (bahria_by_file)', 'descriptive', '%')

# ---------------------------------------------------------------- f. AUCSE without events that lack a room
base = F.base_of('aucse')
tr, unit = F.reference('aucse', base)
saved = json.loads((config.RESULTS / 'preds_h' / 'aucse' / 'preds.json').read_text(encoding='utf-8'))['qwen']
key = lambda k: (int(k.split('|')[0]), int(k.split('|')[1]), k.split('|')[2])
full = {key(k): v for k, v in saved.items()}
filtered = {k: [e for e in v if str(e['venue'] or '').strip()] for k, v in full.items()}
SRC_F = 'stair-auto/results/preds_h/aucse/preds.json (make_round10.py)'
for name, p in (('all', full), ('with_room', filtered)):
    r = experiment.table_for(p, tr, None, unit, ('clean',))[0]['all']
    for k in ('TP', 'FP', 'FN'):
        put(f'aucse.qwen_{name}.{k}', r[k], SRC_F, 'post hoc')
    for k in ('F1', 'coverage', 'selective_risk'):
        put(f'aucse.qwen_{name}.{k}', pc(r[k]), SRC_F, 'post hoc', '%')
assert numbers['aucse.qwen_all.F1']['value'] == pc(load('results_H_aucse.json')['all_pages']['arms']['qwen']['F1'])

# ---------------------------------------------------------------- g. the vote on TAR UMT 202601
SRC_G = 'preds_i8/ext_i8/tarumt202601_i8/preds_normal.json and cached readings (make_round10.py)'
pred = load('preds_i8/ext_i8/tarumt202601_i8/preds_normal.json')
raw = json.loads((CACHE / 'auto_i8' / 'ext_tarumt202601_i8' / 'raw_normal.json').read_text(encoding='utf-8'))
cells = {(o['inst'], o['page'], o['condition'], tuple(c['box'])): c for o in raw for c in o['events']}
squeeze = lambda x: ''.join(str(x).split())
diff = collections.Counter()
for k, events in pred['M0'].items():
    other = {tuple(e['box']): e for e in pred['M1'][k]}
    for e in events:
        f = other.get(tuple(e['box']))
        if f is None or ' '.join(e['venue'].split()) == ' '.join(f['venue'].split()):
            continue
        diff['differ'] += 1
        diff['space_only'] += squeeze(e['venue']) == squeeze(f['venue'])
for k, v in diff.items():
    put(f'vote.{k}', v, SRC_G, 'post hoc')
i8 = load('results_EXT_tarumt202601_i8.json')['normal']['arms']
for a, name in (('M0', 'single'), ('M1', 'vote')):
    for cond in ('clean', 'blur', 'jpeg40', 'half'):
        put(f'vote.room_accuracy.{name}.{cond}', pc(i8[a][cond]['field_accuracy']['venue']),
            'stair-auto/results/results_EXT_tarumt202601_i8.json', 'post hoc', '%')

# the 60 clean pages of the whole-page comparison: how many source files they cover
h_tar = load('results_H_tarumt.json')['all_pages']
put('tarumt60.files', h_tar['units'], 'stair-auto/results/results_H_tarumt.json', 'descriptive')

# ---------------------------------------------------------------- h. settings of the frozen method
fr = load('freeze_i8.json')
SRC_H = 'stair-auto/results/freeze_i8.json, stairauto/pipeline.py, confusion.py'
put('method.single_reader', fr['model']['order'][0], SRC_H, 'descriptive')
for k, v in fr['model']['reader_F1'].items():
    put(f'method.reader_F1.{k}', pc(v), SRC_H, 'descriptive', '%')
put('method.min_text_height', round(fr['model']['min_height'], 2), SRC_H, 'descriptive', 'px')
put('method.shape_height_factor', pipeline.ODD, SRC_H, 'descriptive')
put('method.shape_solid_share', pipeline.SOLID, SRC_H, 'descriptive')
put('method.threshold_logit', round(fr['thresholds']['M4'], 2), SRC_H, 'descriptive')
put('method.threshold_probability', round(1 / (1 + np.exp(-fr['thresholds']['M4'])), 3), SRC_H, 'descriptive')

# ---------------------------------------------------------------- i. COMSATS 2026 calibration without events
SRC_I = 'cached observations auto_i8/it2 and the frozen model (make_round10.py)'
run_i8.switch_on()
data = data8.Data8(lambda *a: None)
obs_raw = {n: json.loads((CACHE / 'auto_i8' / 'it2' / f'raw_{n}.json').read_text(encoding='utf-8'))
           for n in ('dev2', 'c26', 't202205', 't202305', 'cal')}
composed = {n: run_i8.build(o, n, False)[0] for n, o in obs_raw.items()}
seen = {}
obs = {n: roman.apply(o, seen.setdefault(n.split('_')[0], set())) for n, o in composed.items()}
pool = [o for n in run_i8.FIT_POOLS for o in obs[n]]
union = pool + obs['cal']
preds = pipeline.apply(fr['model'], union, arms2.teacher_strings(union))['M4']
cal26 = set(data.cal26)
preds = {k: v for k, v in preds.items() if k[0] in cal26}
tr26 = data.truth(sorted({k[0] for k in preds}))
unit26 = lambda p: data.group[p]
threshold = pipeline.threshold({'M4': preds}, tr26, unit26, 'M4')
assert abs(threshold - fr['thresholds']['M4']) < 1e-9, (threshold, fr['thresholds']['M4'])
ref, accepted = collections.Counter(), collections.Counter()
for k, v in preds.items():
    ref[unit26(k[0])] += len(tr26[f'{k[0]}/{k[1]}'])
    accepted[unit26(k[0])] += sum(e['eligible'] and e['score'] >= threshold for e in v)
empty = [u for u in ref if not ref[u]]
put('crc.timetables', len(ref), SRC_I, 'descriptive')
put('crc.empty_timetables', len(empty), SRC_I, 'descriptive')
put('crc.accepted_on_empty', sum(accepted[u] for u in empty), SRC_I, 'post hoc')
without = {k: v for k, v in preds.items() if ref[unit26(k[0])]}
t = pipeline.threshold({'M4': without}, tr26, unit26, 'M4')
put('crc.threshold_probability_without_empty', round(float(1 / (1 + np.exp(-t))), 3), SRC_I, 'post hoc')

# ---------------------------------------------------------------- j. data rows of the three schools; two more stops
for s in SCHOOLS:
    ref = json.loads((ROOT / f'external-r10-{s}' / 'reference.json').read_text(encoding='utf-8'))
    source = f'external-r10-{s}/reference.json'
    files = {p['file'] for p in ref['pages'].values()}
    excluded = sum(len(p.get('excluded', [])) for p in ref['pages'].values())
    put(f'data.{s}.files', len(files), source, 'descriptive')
    put(f'data.{s}.excluded_on_tested_pages', excluded, source, 'descriptive')
    reasons = collections.Counter(x[0] if isinstance(x, list) else x.get('why') for p in ref['pages'].values()
                                  for x in p.get('excluded', []))
    for why, n in sorted(reasons.items()):
        put(f'data.{s}.excluded.{why}', n, source, 'descriptive')

# Bahria and AUCSE, clean pages, full pipeline: pages without grid and pages with accepted events
SRC_J = 'h_final base.pkl and saved predictions (make_round10.py)'
for s in ('bahria', 'aucse'):
    b = F.base_of(s)
    got = [sum(e['eligible'] for e in b['preds']['M4'][p, 0, 'clean']) for p in b['pages']]
    no_grid = [not o['layout_ok'] for o in b['raw']]
    assert not any(g for g, x in zip(got, no_grid) if x)
    put(f'stop.{s}.pages', len(got), SRC_J, 'post hoc')
    put(f'stop.{s}.no_grid', sum(no_grid), SRC_J, 'post hoc')
    put(f'stop.{s}.no_events', sum(not g and not x for g, x in zip(got, no_grid)), SRC_J, 'post hoc')
    put(f'stop.{s}.events_pages', sum(g > 0 for g in got), SRC_J, 'post hoc')

# Laikipia: the pipeline reads hours below 8 as afternoon, also in the model output; the first slot starts 07:10
from stairauto import parse, vlm_events                          # noqa: E402
real = parse.parse_times
vlm_events.parse.parse_times = lambda text, pm_below=0: real(text, 7)
try:
    rows = [json.loads(x) for x in open(CACHE / 's10' / 'final' / 'laikipia' / 'qwen35_short_2000.jsonl',
                                        encoding='utf-8')]
    raw = json.loads((CACHE / 's10' / 'final' / 'laikipia' / 'raw_wide.json').read_text(encoding='utf-8'))
    by_path = {r['path']: r for r in rows}
    ref = json.loads((ROOT / 'external-r10-laikipia' / 'reference.json').read_text(encoding='utf-8'))
    tp = n_pred = n_ref = 0
    for o in raw:
        got = vlm_events.from_json(by_path[o['path']]['text'])
        truth = ref['pages'][str(o['inst'])]['events']
        fields = SUBSETS['all']
        tp += sum((collections.Counter(norm(e, fields) for e in got)
                   & collections.Counter(norm(e, fields) for e in truth)).values())
        n_pred += len(got)
        n_ref += len(truth)
    put('qwen_fields.laikipia.all_morning_from_7', round(200 * tp / (n_pred + n_ref), 2), SRC_B, 'post hoc', '%')
finally:
    vlm_events.parse.parse_times = real

(HERE / 'round10.json').write_text(json.dumps({'about': __doc__.split('\n')[0], 'numbers': numbers}, indent=1),
                                   encoding='utf-8')
for k, v in numbers.items():
    if not k.startswith('s.') or k.startswith(('s.pooled', 's.without')):
        print(k, v['value'])
print(len(numbers), 'values written')
