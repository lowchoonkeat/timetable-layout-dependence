"""E1, DIAGNOSTIC ONLY (uses the reference; never the method's performance): the frozen round-8 method with the
layout given.

    exp_layout_given.py {dsu|bahria|tarumt}

Taken from the reference (PDF text layer and ruling): the boxes of the header cells, day cells and event cells; and,
for every text line the frozen line cutter finds in an event cell, whether it belongs to course, venue or neither
(by overlap with the printed course and venue lines).
Still read from the page image: the text of every line, the header times and the weekday labels; lines are cut, and
M0..M4 decode, with the frozen code, model and thresholds.
E1a: time and day axis as read. E1b: weekday, start and end of every prediction replaced by the reference values of
its cell. Images are those of the normal run of the same set; readings are reused where the crop is identical.
Not a frozen source. Must run in .venv-gpu.
"""
import json
import os
import re
import sys
from pathlib import Path

import pymupdf

import run_ext_i8 as ext
import run_ext_new
from stairauto import (arms2, config, obs_i8, pipeline, realtruth, realtruth_dsu, ref_bahria, ref_tarumt, roles_i8,
                       roman, timeaxis, units)

log = run_ext_new.log
SETS = {'dsu': ('smoke_i8_dsu', 'ref_dsu_generic'), 'bahria': ('bahria2026_i8', 'ref_bahria'),
        'tarumt': ('tarumt202601_i8', 'ref_tarumt')}
_prepare = obs_i8.prepare


def prepare_given(args):
    """obs_i8.prepare with the grid of this image taken from the box file (runs in the worker processes)."""
    given = json.loads(Path(os.environ['E1_BOXES']).read_text(encoding='utf-8'))[args[0]]
    boxes = tuple([tuple(b) for b in given[k]] for k in ('header', 'days', 'events'))
    obs_i8.GRIDS['given'] = lambda gray: boxes
    return _prepare(args)


# ---------------------------------------------------------------- geometry from the reference (points)

def rects(lines):
    return [list(l['box']) for l in lines]


def header_boxes(page, centres_tops, first_y, x_edges, horiz):
    """One box per time column: between the column rulings around the label, from the ruling above it (or three
    label heights) down to the first day row."""
    out = []
    words = page.get_text('words')
    for cx, top, height in centres_tops:
        left = max(x for x in x_edges if x < cx)
        right = min(x for x in x_edges if x > cx)
        above = [y for y, a, b in horiz if a - 1 <= cx <= b + 1 and top - 4 * height <= y <= top + 0.5]
        if above:
            y0 = max(above)
        else:
            y0 = min([w[1] for w in words if left < (w[0] + w[2]) / 2 < right and top - 3 * height <= w[1] <= first_y]
                     + [top]) - 1
        out.append([left, y0, right, first_y])
    return out


def edges_of(vert, first_x, first_y, last_y, page_x1):
    xs = [x for x, a, b in vert if x >= first_x - 1 and b > first_y and a < last_y] + [first_x, page_x1]
    out = []
    for x in sorted(xs):
        if not out or x - out[-1] > 2:
            out.append(x)
    return out


def layout_bahria(page, name, record):
    horiz, vert = realtruth._segments(page)
    lines = ref_bahria.text_lines(page)
    days = [b for b, _ in record['days']]
    first_x, first_y = max(b[2] for b in days), min(b[1] for b in days)
    last_y = max(b[3] for b in days)
    labels = [(( l['box'][0] + l['box'][2]) / 2, l['box'][1], l['box'][3] - l['box'][1]) for l in lines
              if ref_bahria.RANGE.fullmatch(ref_bahria.tidy(l['text'])) and l['box'][3] <= first_y + 1]
    right = max(x for x, _, _ in vert + [(b, 0, 0) for _, _, b in horiz])
    header = header_boxes(page, sorted(labels), first_y, edges_of(vert, first_x, first_y, last_y, right), horiz)
    layout = ref_bahria.LAYOUT.get(name[:8], 'room_top')
    cells = [(e['box'], e) for e in record['events']] + [(b, None) for _, b, _ in record['excluded'] if b]
    out, used = [], set()
    for box, event in sorted(cells, key=lambda c: ((c[0][2] - c[0][0]) * (c[0][3] - c[0][1]), c[0][1], c[0][0])):
        got = [l for l in lines if ref_bahria.centre_in(box, l) and id(l) not in used]
        used.update(id(l) for l in got)
        kept, timed = [], set()
        for l in sorted(got, key=lambda l: (round(l['box'][1]), l['box'][0])):
            text = ref_bahria.tidy(l['text'])
            if ref_bahria.INLINE.search(text):
                text = ref_bahria.INLINE.sub('', text).strip()
                if not text:
                    continue
                found = page.search_for(text, clip=pymupdf.Rect(l['box']))     # the line without its time
                l = {**l, 'text': text, 'box': tuple(found[0]) if found else l['box']}
            kept.append(l)
        course, venue, _ = ref_bahria.split_cell(kept, box, layout)
        out.append({'box': list(box), 'course': rects(course), 'venue': rects(venue), 'event': event})
    return header, days, out


def layout_tarumt(page, name, record):
    horiz, vert = realtruth._segments(page)
    spans = ref_tarumt.spans_of(page)
    days = [b for b, _ in record['days']]
    first_x, first_y = max(b[2] for b in days), min(b[1] for b in days)
    last_y = max(b[3] for b in days)
    labels = [((s['bbox'][0] + s['bbox'][2]) / 2, s['bbox'][1], s['bbox'][3] - s['bbox'][1]) for s in spans
              if ref_tarumt._LABEL.fullmatch(s['text'].strip())]
    right = max(x for x, _, _ in vert)
    header = header_boxes(page, sorted(labels), first_y, edges_of(vert, first_x, first_y, last_y, right), horiz)
    cells = [(e['box'], e) for e in record['events']] + [(b, None) for _, b, _ in record['excluded'] if b]
    out, used = [], set()
    for box, event in sorted(cells, key=lambda c: ((c[0][2] - c[0][0]) * (c[0][3] - c[0][1]), c[0][1], c[0][0])):
        got = [s for s in ref_tarumt.inside(spans, box) if id(s) not in used]
        used.update(id(s) for s in got)
        flat = [s for l in ref_tarumt.lines_of(got) for s in l] if got else []
        course, venue = [], []
        if flat:
            texts = [[s['text'] for s in l] for l in ref_tarumt.lines_of(got)]
            c, v = ref_tarumt.split_cell(texts)[:2]
            joined = re.sub(r'\s', '', c)
            for s in flat:
                t = ref_tarumt.tidy(s['text'])
                if t and v and t in v:
                    venue.append(list(s['bbox']))
                elif t and re.sub(r'\s', '', t) in joined:
                    course.append(list(s['bbox']))
        out.append({'box': list(box), 'course': course, 'venue': venue, 'event': event})
    return header, days, out


def layout_dsu(page, name, record):
    spans = [s for b in page.get_text('dict')['blocks'] for l in b.get('lines', []) for s in l['spans']
             if s['text'].strip()]
    cells = [(e['box'], e) for e in record['events']] + [(b, None) for _, b, _ in record['excluded'] if b]
    out = []
    for box, event in cells:
        got = [s for s in spans if box[0] <= (s['bbox'][0] + s['bbox'][2]) / 2 <= box[2]
               and box[1] <= (s['bbox'][1] + s['bbox'][3]) / 2 <= box[3]]
        room = [s for s in got if s['bbox'][1] - box[1] < 10 and s['bbox'][0] - box[0] < 14]
        teacher = [s for s in got if s not in room and box[3] - s['bbox'][3] < 10 and box[2] - s['bbox'][2] < 14]
        course = [s for s in got if s not in room and s not in teacher]
        out.append({'box': list(box), 'course': [list(s['bbox']) for s in course],
                    'venue': [list(s['bbox']) for s in room], 'event': event})
    return [list(s[0]) for s in record['slots']], [b for b, _ in record['days']], out


def reference_layout(school, pdfs):
    """{page id: (page width, header boxes, day boxes, cells)}"""
    out, pid = {}, 0
    records = None
    if school == 'bahria':
        records = ref_bahria.extract(pdfs)
    elif school == 'tarumt':
        records = ref_tarumt.extract(pdfs)
    for path in pdfs:
        with pymupdf.open(path) as doc:
            for page in doc:
                record = records[pid] if records else realtruth_dsu.parse_page(page)
                if page.rotation:
                    page.remove_rotation()
                if record['days']:
                    fn = {'dsu': layout_dsu, 'bahria': layout_bahria, 'tarumt': layout_tarumt}[school]
                    header, days, cells = fn(page, os.path.basename(path), record)
                else:
                    header, days, cells = [], [], []
                out[pid] = (page.rect.width, header, days, cells)
                pid += 1
    return out


def pixels(box, scale):
    """Interior of a ruled box on an image of `scale` pixels per point (the ruling itself left out)."""
    inset = max(2, round(1.0 * scale))
    return [int(round(box[0] * scale)) + inset, int(round(box[1] * scale)) + inset,
            int(round(box[2] * scale)) - inset, int(round(box[3] * scale)) - inset]


# ---------------------------------------------------------------- roles from the reference

def field_of(line, cell):
    """'C', 'V' or 'T' for a cut line (points): the printed course or venue line it overlaps most."""
    cx, cy = (line[0] + line[2]) / 2, (line[1] + line[3]) / 2
    best, share = 'T', 0.0
    for key, name in (('course', 'C'), ('venue', 'V')):
        for r in cell[key]:
            w = min(line[2], r[2]) - max(line[0], r[0])
            h = min(line[3], r[3]) - max(line[1], r[1])
            area = max(0.0, w) * max(0.0, h)
            hit = area + (1e-6 if r[0] - 1.5 <= cx <= r[2] + 1.5 and r[1] - 1.5 <= cy <= r[3] + 1.5 else 0.0)
            if hit > share:
                best, share = name, hit
    return best


def compose_given(raw, geometry, lookup):
    records = []
    for o in raw:
        scale = o['width'] / geometry[o['inst']][0]
        for c in o['events']:
            cell = lookup[o['inst'], o['condition'], tuple(c['box'])]
            slots = {'C': [], 'V': [], 'T': []}
            for i in sorted(range(len(c['lines'])), key=lambda i: (round(c['lines'][i][1] / 8), c['lines'][i][0])):
                slots[field_of([v / scale for v in c['lines'][i]], cell)].append(i)
            records.append({'slots': slots})
    best = {'course': 'C', 'venue': 'V', 'teacher': ['T']}
    return roles_i8.apply_roles(raw, records, [best] * len(records), roles_i8.ranged(raw))


def main(school):
    source, _ = SETS[school]
    out_files = {v: config.RESULTS / f'results_EXT_{v}_{school}.json' for v in ('e1a', 'e1b')}
    for f in out_files.values():
        if f.exists():
            raise SystemExit(f'{f} exists; results are never overwritten')
    run = json.loads((config.RESULTS / f'results_EXT_{source}.json').read_text(encoding='utf-8'))
    pdfs = run['pdfs']
    frozen = ext.load_frozen(run['frozen'])
    pipeline.shape_on()
    arms2.AXIS = timeaxis.apply
    images = config.CACHE / 'ext_i8' / source / 'images'
    geometry = reference_layout(school, pdfs)

    items = {part: [] for part, _ in ext.PARTS}
    for pid in sorted(geometry):
        for part, conditions in ext.PARTS:
            for c in conditions:
                path = images / f'{pid:03d}_0_{c}.{"jpg" if c in ("jpeg40", "lowres") else "png"}'
                if path.exists():
                    items[part].append((pid, 0, c, str(path)))
    from PIL import Image
    given, lookup = {}, {}
    for part, found in items.items():
        for pid, _, cond, path in found:
            width, header, days, cells = geometry[pid]
            with Image.open(path) as img:
                scale = img.width / width
            boxes = [(pixels(c['box'], scale), c) for c in cells]
            given[path] = {'header': sorted(pixels(b, scale) for b in header),
                           'days': sorted((pixels(b, scale) for b in days), key=lambda b: b[1]),
                           'events': sorted((b for b, _ in boxes), key=lambda b: (b[1], b[0]))}
            for b, c in boxes:
                lookup[pid, cond, tuple(b)] = c
    work = config.CACHE / 'e1' / school
    work.mkdir(parents=True, exist_ok=True)
    (work / 'boxes.json').write_text(json.dumps(given), encoding='utf-8')
    os.environ['E1_BOXES'] = str(work / 'boxes.json')
    obs_i8.prepare = prepare_given

    reports = {v: {'pdfs': pdfs, 'frozen': run['frozen'], 'diagnostic': f'E1 layout given ({v})'} for v in out_files}
    tr = {f'{p}/0': [{f: c['event'][f] for f in config.FIELDS} for c in cells if c['event']]
          for p, (_, _, _, cells) in geometry.items()}
    parsed = __import__(f'stairauto.{SETS[school][1]}', fromlist=['parse']).parse(pdfs)
    assert all(len(parsed[p]['events']) == len(tr[f'{p}/0']) for p in parsed), 'cells and reference events differ'
    unit = lambda p: parsed[p]['group']
    for part, conditions in ext.PARTS:
        if not items[part]:
            continue
        raw = obs_i8.observe(items[part], part, f'e1_{school}', log, grid='given')
        composed = compose_given(raw, geometry, lookup)
        obs_i8.mark_shapes(composed, raw)
        for o in composed:
            o['vocab_group'] = 'batch'
        obs = roman.apply(composed)
        preds = pipeline.apply(frozen['model'], obs, arms2.teacher_strings(obs))
        for n in pipeline.GATED_ALL:
            for events in preds[n].values():
                pipeline.accept(events, frozen['thresholds'][n])
        lines = sum(len(c['lines']) for o in raw for c in o['events'])
        for v in ('e1a', 'e1b'):
            if v == 'e1b':
                for pages in preds.values():
                    for key, events in pages.items():
                        for e in events:
                            cell = lookup.get((key[0], key[2], tuple(e['box'])))
                            if cell and cell['event']:
                                e.update({f: cell['event'][f] for f in ('weekday', 'start', 'end')})
            pipeline.dump(preds, work / f'preds_{v}_{part}.json')
            table = run_ext_new.load_preds(work / f'preds_{v}_{part}.json')
            results, boot, repairs = pipeline.report(table, tr, unit, conditions)
            reports[v][part] = {'images': len(items[part]), 'withheld': False, 'cut_lines': lines, 'arms': results,
                                'bootstrap': boot, 'repairs': repairs,
                                'timetables': units.timetable_counts(table, tr, unit, conditions)}
            for a in ('M0', 'M1', 'M2', 'M2b', 'M3', 'M4'):
                x = results[a]['all']
                log(v, part, a, f"F1={100 * x['F1']:.2f} cov={100 * x['coverage']:.2f}",
                    'risk=-' if x['selective_risk'] is None else f"risk={100 * x['selective_risk']:.2f}")
    for v, f in out_files.items():
        f.write_text(json.dumps(reports[v], indent=1), encoding='utf-8')
        log('written', f)


if __name__ == '__main__':
    main(sys.argv[1])
