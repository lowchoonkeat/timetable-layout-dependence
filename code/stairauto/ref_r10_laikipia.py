"""Evaluation side only (round 10): Laikipia University, teaching timetable 2026/27 semester 1 (aSc Timetables, one
class per page). PDF text layer and ruling only. NOT verified gold.

Weekday rows 'Mo'..'Fr' (split into sub-rows for parallel classes), period columns with start and end printed. Cell:
course in large type, room in small type, lecturer in italics (not scored). Course = the large-type text as printed;
venue = the small-type upright text. A cell without a room is excluded and counted. Start/end = first and last column
covered. The single glyphs 'k' / 'e' (teaching-week icons) are ignored.
"""
import os
import re

import pymupdf

from . import realtruth
from . import ref_r10_common as c

TIME = re.compile(r'(\d{1,2}):(\d\d)')
TITLE = re.compile(r'^(Prof|Dr|Mr|Ms|Mrs)\b')
TOL = 2.5


def spans_of(page):
    out = []
    for b in page.get_text('dict')['blocks']:
        for l in b.get('lines', []):
            for s in l['spans']:
                if s['text'].strip():
                    out.append({'box': s['bbox'], 'text': c.tidy(s['text']), 'size': s['size'], 'font': s['font']})
    return out


def parse_page(page):
    out = c.new_page()
    spans = spans_of(page)
    horiz, vert = realtruth._segments(page)
    cells = realtruth.regions(horiz, vert)
    days = [(s, c.DAYS[s['text'].lower()]) for s in spans
            if s['text'].lower() in c.DAYS and s['size'] > 12 and s['box'][0] < 90]
    if not days:
        return out
    day_boxes = []
    for s, d in days:
        got = [b for b in cells if c.inside(b, s)]
        if got:
            day_boxes.append((min(got, key=lambda b: (b[2] - b[0]) * (b[3] - b[1])), d))
    top = min(b[1] for b, _ in day_boxes)
    left = max(b[2] for b, _ in day_boxes)
    last_y = max(b[3] for b, _ in day_boxes)
    head = sorted((s for s in spans if TIME.fullmatch(s['text']) and s['box'][3] <= top + 2 and s['box'][0] > left),
                  key=lambda s: (s['box'][0], s['box'][1]))
    columns = []
    for s in head:
        x = (s['box'][0] + s['box'][2]) / 2
        if columns and abs(columns[-1][0] - x) < 20:
            columns[-1][1].append(s)
        else:
            columns.append([x, [s]])
    value = lambda s: int(TIME.fullmatch(s['text'])[1]) * 60 + int(TIME.fullmatch(s['text'])[2])
    slots = [(x, value(min(g, key=lambda s: s['box'][1])), value(max(g, key=lambda s: s['box'][1])))
             for x, g in columns if len(g) == 2]
    out['title'] = ' '.join(s['text'] for s in spans if 60 < s['box'][1] < 100 and s['size'] > 14)
    hy = (head[0]['box'][1] + head[0]['box'][3]) / 2
    edges = sorted({round(x, 1) for x, a, b in vert if a - 3 <= hy <= b + 3})
    used = set()
    for box in sorted(cells, key=lambda b: ((b[2] - b[0]) * (b[3] - b[1]), b[1], b[0])):
        if box[0] < left - TOL or box[1] < top - TOL or box[3] > last_y + TOL:
            continue
        got = sorted((s for s in spans if c.inside(box, s) and id(s) not in used),
                     key=lambda s: (round(s['box'][1]), s['box'][0]))
        if not got:
            continue
        used.update(id(s) for s in got)
        got = [s for s in got if not (s['text'] in ('k', 'e') and s['size'] < 6)]
        if not got:
            continue
        out['cells'] += 1
        full = ' | '.join(s['text'] for s in got)
        notes = []
        teacher = [s for s in got if s['font'].endswith('F5') or TITLE.match(s['text'])]
        rest = [s for s in got if s not in teacher]
        room = [s for s in rest if s['size'] < 9.5 or re.fullmatch(r'TBA \d+', s['text'])]
        course = [s for s in rest if s not in room]
        day = [d for b, d in day_boxes if b[1] - TOL <= (box[1] + box[3]) / 2 <= b[3] + TOL]
        cols = [s for s in slots if box[0] - 1 <= s[0] <= box[2] + 1]
        if len(day) != 1 or not cols:
            out['excluded'].append(('no_day_or_column', list(box), full))
            continue
        if not all(any(abs(x - e) <= TOL for e in edges) for x in (box[0], box[2])):
            out['break4'] += 1
            notes.append('not_whole_columns')
        if len(room) > 1 or len({round(s['box'][1] / 6) for s in course}) > 2:
            out['break6'] += 1
            notes.append('several_events')
        if len(course) > 1:
            notes.append('course_in_parts')
        course = c.tidy(' '.join(s['text'] for s in course))
        venue = c.tidy(' '.join(s['text'] for s in room))
        if not venue or not course:
            out['excluded'].append(('no_room' if not venue else 'no_course', list(box), full))
            continue
        out['events'].append(c.event(course, venue, day[0], cols[0][1], cols[-1][2], list(box), notes))
    out['events'].sort(key=lambda e: (e['weekday'], e['start'], e['box'][1], e['box'][0]))
    for s in spans:
        x, y = (s['box'][0] + s['box'][2]) / 2, (s['box'][1] + s['box'][3]) / 2
        if left < x and top < y < last_y and id(s) not in used:
            out['notes'].append(('unassigned', list(s['box']), s['text']))
    return out


def extract(pdf_paths, cap=120):
    records = []
    for name in pdf_paths:
        with pymupdf.open(name) as doc:
            for n, page in enumerate(doc):
                records.append((os.path.basename(name), n, page.get_text(), parse_page(page)))
    return c.finish(records, cap)


def unit_of(record):
    return f"{record['file']}:{record['page']}"      # one page = one class timetable (the school is one file)


def parse(pdf_paths):
    return {p: {'events': r['events'], 'group': unit_of(r), 'file': r['file'], 'page': r['page']}
            for p, r in extract(pdf_paths)[0].items()}
