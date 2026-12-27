"""Evaluation side only: NUST SINES reference from the PDF text layer and ruling (NOT verified gold).

This export is NOT a weekday x time grid (one page per weekday; columns are rooms, rows are times), so it is
registered as not applicable; the events below only serve to record what the system does on it.
Cell layout: room top right, course centred, teacher bottom left.
"""
import re

import pymupdf

from . import realtruth
from .ref_comsats2026 import hhmm, inside, join, spans_of

DAYS = ('Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday')
_SLOT = re.compile(r'(\d{1,2}:\d{2})\s*-\s*(\d{1,2}:\d{2})')
_TEACHER = re.compile(r'^(Dr\.|Mr\.|Ms\.|Mrs\.|Prof\.|Engr\.|Unknown)')


def parse_page(page):
    if page.rotation:
        page.remove_rotation()
    spans = spans_of(page)
    horiz, vert = realtruth._segments(page)
    cells = realtruth.regions(horiz, vert)
    title = join([s for s in spans if s['bbox'][3] < 66])
    day = next((i + 1 for i, d in enumerate(DAYS) if d in title), None)
    rows, cols = [], []
    for box in cells:
        text = join(inside(spans, box))
        m = _SLOT.fullmatch(text)
        if m and box[0] < 40:
            rows.append((box, realtruth._minutes(m[1]), realtruth._minutes(m[2])))
    rows.sort(key=lambda r: r[0][1])
    out = {'title': title, 'rows': rows, 'cols': cols, 'events': [], 'excluded': [], 'notes': []}
    if not rows or day is None:
        out['excluded'].append(('no_grid_or_headers', None, ''))
        return out
    first_x, first_y = rows[0][0][2], rows[0][0][1]
    for box in cells:
        if box[3] <= first_y + 1 and box[0] >= first_x - 1 and box[1] > 50:
            text = join(inside(spans, box))
            if text:
                cols.append((box, text))
    for box in cells:
        if box[0] < first_x - 1 or box[1] < first_y - 1:
            continue
        got = inside(spans, box)
        if not got or 'Break' in join(got):
            continue
        full = ' | '.join(s['text'].strip() for s in got)
        used = [i for i, (b, _, _) in enumerate(rows) if box[1] - 1 <= (b[1] + b[3]) / 2 <= box[3] + 1]
        column = [t for b, t in cols if b[0] - 1 <= (box[0] + box[2]) / 2 <= b[2] + 1]
        if not used or len(column) != 1:
            out['excluded'].append(('no_row_or_column', box, full))
            continue
        room = [s for s in got if s['bbox'][1] - box[1] < 10 and box[2] - s['bbox'][2] < 9]
        rest = [s for s in got if s not in room]
        first_teacher = next((i for i, s in enumerate(rest) if _TEACHER.match(s['text'].strip())), None)
        course = rest if first_teacher is None else rest[:first_teacher]
        if not room or not course:
            out['excluded'].append(('incomplete_source', box, full))
            continue
        venue = join(room)
        if venue != column[0]:
            out['notes'].append(('room_differs_from_column', venue, column[0]))
        if first_teacher is None:
            out['notes'].append(('no_teacher', box, full))
        out['events'].append({'course': join(course), 'weekday': day, 'start': hhmm(rows[used[0]][1]),
                              'end': hhmm(rows[used[-1]][2]), 'venue': venue, 'half': None, 'box': box,
                              'teacher': '' if first_teacher is None else join(rest[first_teacher:])})
    return out


def extract(pdf_paths):
    out, pid = {}, 0
    for name in pdf_paths:
        with pymupdf.open(name) as doc:
            for page in doc:
                out[pid] = parse_page(page)
                pid += 1
    return out


def parse(pdf_paths):
    return {p: {'events': r['events'], 'group': f'day-{p}'} for p, r in extract(pdf_paths).items()}
