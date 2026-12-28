"""Evaluation side only (round 9): shared grid walk for the references of the two new schools, from the PDF text
layer and ruling (NOT verified gold). No OCR, no method output, no method code (layout/grid modules are not used).

One timetable per page: weekday rows x time columns, the column time printed in the header. A school module gives the
ruling segments, the day-label test and `split(lines, box, page_info) -> (course lines, room lines, flags)`.
Rules (as for Bahria): venue as printed; a cell without a printed room is excluded and counted; start/end = first and
last column covered; teachers are not scored. Every event cell is also checked against C1 conditions (4) and (6).
"""
import os
import re

import pymupdf

from . import ref_bahria, realtruth
from .ref_comsats2026 import hhmm

RANGE = re.compile(r'(\d{1,2})[:.](\d\d)\s*[-\u2013]\s*(\d{1,2})[:.](\d\d)')
TOL = 2.5          # points: a cell edge is "on" a column edge


def clock(hour, minute):
    """1-7 o'clock without am/pm is afternoon (C1 condition 2)."""
    return (int(hour) + (12 if 0 < int(hour) < 8 else 0)) * 60 + int(minute)


def text_lines(page):
    out = []
    for b in page.get_text('dict')['blocks']:
        for l in b.get('lines', []):
            spans = [s for s in l['spans'] if s['text'].strip()]
            if spans:
                out.append({'box': l['bbox'], 'spans': spans, 'size': max(s['size'] for s in spans),
                            'text': ''.join(s['text'] for s in spans)})
    return out


def parse_page(page, segments, day_of, split):
    if page.rotation:
        page.remove_rotation()           # in memory only: text, ruling and rendering then share one frame
    out = {'title': '', 'events': [], 'excluded': [], 'notes': [], 'slots': [], 'days': [], 'cells': 0,
           'break4': 0, 'break6': 0}
    lines = text_lines(page)
    horiz, vert = segments(page)
    if not horiz or not vert or not lines:
        out['excluded'].append(('page_no_grid', None, ''))
        return out
    cells = realtruth.regions(horiz, vert)
    for box in cells:
        got = [l for l in lines if ref_bahria.centre_in(box, l)]
        if len(got) == 1 and day_of(got[0]['text']) and box[0] < 60:
            out['days'].append((box, day_of(got[0]['text'])))
    out['days'].sort(key=lambda d: d[0][1])
    if len(out['days']) < 5:
        out['excluded'].append(('page_no_day_rows', None, ''))
        return out
    days = out['days']
    first_x = max(b[2] for b, _ in days)
    first_y = min(b[1] for b, _ in days)
    last_y = max(b[3] for b, _ in days)
    labels = sorted((l for l in lines if RANGE.fullmatch(' '.join(l['text'].split())) and l['box'][3] <= first_y + 1),
                    key=lambda l: l['box'][0])
    for l in labels:
        m = RANGE.fullmatch(' '.join(l['text'].split()))
        out['slots'].append(((l['box'][0] + l['box'][2]) / 2, clock(m[1], m[2]), clock(m[3], m[4]),
                             ' '.join(l['text'].split())))
    out['title'] = ' '.join(' '.join(l['text'].split()) for l in lines
                            if l['box'][3] <= min(l['box'][1] for l in labels) - 3)
    # column edges: the vertical rulings of the header row
    ys = [(l['box'][1] + l['box'][3]) / 2 for l in labels]       # ... taken where they cross the header labels
    edges = sorted({round(x, 1) for x, a, b in vert if x > first_x - TOL and any(a - 1 <= y <= b + 1 for y in ys)})
    on_edge = lambda x: any(abs(x - e) <= TOL for e in edges)
    used = set()
    for box in sorted(cells, key=lambda c: ((c[2] - c[0]) * (c[3] - c[1]), c[1], c[0])):
        if box[0] < first_x - TOL or box[1] < first_y - TOL or box[3] > last_y + TOL:
            continue
        got = [l for l in lines if ref_bahria.centre_in(box, l) and id(l) not in used]
        if not got:
            continue
        used.update(id(l) for l in got)
        got.sort(key=lambda l: (round(l['box'][1]), l['box'][0]))
        full = ' | '.join(' '.join(l['text'].split()) for l in got)
        out['cells'] += 1
        day = [(b, d) for b, d in days if b[1] - TOL <= (box[1] + box[3]) / 2 <= b[3] + TOL]
        continued = False
        if not day:                                  # an unlabelled sub-row belongs to the weekday above it
            day, continued = [x for x in days if x[0][1] <= (box[1] + box[3]) / 2][-1:], True
        cols = [s for s in out['slots'] if box[0] - 1 <= s[0] <= box[2] + 1]
        if len(day) != 1 or not cols:
            out['excluded'].append(('no_day_or_column', box, full))
            continue
        notes = ['day_row_unlabelled'] if continued else []
        if not (on_edge(box[0]) and on_edge(box[2])):
            notes.append('not_whole_columns')
        if any(RANGE.search(l['text']) for l in got):
            notes.append('time_in_cell')
        if 'not_whole_columns' in notes:
            out['edges'] = [edges, [box[0], box[2]]]
        if 'not_whole_columns' in notes or 'time_in_cell' in notes:
            out['break4'] += 1
        course_lines, room_lines, flags = split(got, box, page)
        notes += flags
        if 'several_events' in flags:
            out['break6'] += 1
        course = ref_bahria.join_wrapped(course_lines, notes)
        venue = ref_bahria.join_wrapped(room_lines, notes)
        height = day[0][0][3] - day[0][0][1]
        half = None
        if box[3] - box[1] < 0.75 * height:
            half = f's{round(4 * (box[1] - day[0][0][1]) / height)}'
            notes.append('part_height')
        for n in notes:
            out['notes'].append((n, box, full))
        if not venue or not course:
            out['excluded'].append(('no_room' if not venue else 'no_course', box, full))
            continue
        out['events'].append({'course': course, 'weekday': day[0][1], 'start': hhmm(cols[0][1]),
                              'end': hhmm(cols[-1][2]), 'venue': venue, 'half': half, 'box': box,
                              'columns': len(cols), 'flags': notes})
    out['events'].sort(key=lambda e: (e['weekday'], e['start'], e['box'][1], e['box'][0]))
    for l in lines:                                  # text in the grid area that no cell holds
        x, y = (l['box'][0] + l['box'][2]) / 2, (l['box'][1] + l['box'][3]) / 2
        if first_x < x and first_y < y < last_y and id(l) not in used:
            out['notes'].append(('unassigned', l['box'], l['text']))
    return out


def extract(pdf_paths, segments, day_of, split):
    """{page id (0.. in file order): page record with 'file' and 'page'}"""
    for name in pdf_paths:                           # words printed whole, for re-joining broken words
        with pymupdf.open(name) as doc:
            for page in doc:
                ref_bahria.WORDS.update(w[4].strip('()').lower() for w in page.get_text('words'))
    out, pid = {}, 0
    for name in pdf_paths:
        with pymupdf.open(name) as doc:
            for n, page in enumerate(doc):
                record = parse_page(page, segments, day_of, split)
                out[pid] = {**record, 'file': os.path.basename(name), 'page': n}
                pid += 1
    return out
