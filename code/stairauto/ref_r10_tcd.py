"""Evaluation side only (round 10): Trinity College Dublin, School of Engineering semester 1 timetables 2026/27.
PDF text layer and ruling (thin filled rectangles) only. NOT verified gold.

One page per programme-year: weekdays down the left (with Lecture/Tutorial/Lab sub-rows in most files), hour columns
along the top ('9' or '0900 - 1000'). Cell: course lines, then the venue in square brackets. Course = the lines before
the bracket as printed (class words such as 'Tutorial' kept). Venue = the text inside the bracket(s), brackets removed.
A cell without a room bracket has a room only if its last line is a venue bracketed elsewhere in these files, a room
code (E3LF nn.nnn, XXXLAB, AP n.nn) or a '(ROOM wks ...)' note. Brackets holding only weeks, 'Office Hours', 'venue TBC' or
'See schedule' are not rooms.
Start/end = first and last column covered (bare hour 'h': h:00 to the next label, the last one +1 h). Two different
module codes in one cell break the one-event condition. 'Group and venue TBC', lab-schedule notes: no room, excluded.
"""
import os
import re

import pymupdf

from . import realtruth
from . import ref_r10_common as c

RANGE = re.compile(r'(\d\d)(\d\d)\s*-\s*(\d\d)(\d\d)')
CODE = re.compile(r'\b(?=[A-Z0-9]*\d)(?=[A-Z0-9]*[A-Z])[A-Z0-9]{3,10}\b')
TOL = 2.5
NOTROOM = re.compile(r'^Wks?\b[\s\d,&-]*$|^Office Hours$|venue[^\]]*\bTBC\b|weeks TBC|^TBC$|schedule|portal', re.I)
ROOMLIKE = re.compile(r'^(E3LF\s*)?\d\d\.\d{3}$|^[A-Z]{2,}LAB$|^AP ?\d\.\d+$')


def segments(page):
    horiz, vert = [], []
    for d in page.get_drawings():
        if d.get('fill') is None or max(d['fill']) > 0.3:
            continue
        for it in d['items']:
            if it[0] in ('re', 'qu'):
                r = it[1] if it[0] == 're' else it[1].rect
                if r.height < 2 and r.width >= 2:
                    horiz.append(((r.y0 + r.y1) / 2, r.x0, r.x1))
                elif r.width < 2 and r.height >= 2:
                    vert.append(((r.x0 + r.x1) / 2, r.y0, r.y1))
            elif it[0] == 'l':
                a, b = it[1], it[2]
                if abs(a.y - b.y) < 0.5:
                    horiz.append((a.y, min(a.x, b.x), max(a.x, b.x)))
                elif abs(a.x - b.x) < 0.5:
                    vert.append((a.x, min(a.y, b.y), max(a.y, b.y)))
    return horiz, vert


def parse_page(page, vocabulary):
    if page.rotation:
        page.remove_rotation()
    out = c.new_page()
    lines = c.text_lines(page)
    out['title'] = next((c.tidy(l['text']) for l in lines if re.search(r'20\d\d/\d\d', l['text'])), '')
    days = [(l, c.day_of(l['text'])) for l in lines if c.day_of(l['text']) and len(c.tidy(l['text'])) > 5]
    if len(days) < 5:
        return out
    top = min(l['box'][1] for l, _ in days)
    header = [l for l in lines if l['box'][3] < top and (RANGE.fullmatch(c.tidy(l['text']))
                                                        or re.fullmatch(r'\d{1,2}', c.tidy(l['text'])))]
    header.sort(key=lambda l: l['box'][0])
    if not header:
        return out
    slots = []
    for l in header:
        t = c.tidy(l['text'])
        m = RANGE.fullmatch(t)
        start = int(m[1]) * 60 + int(m[2]) if m else (int(t) + (12 if int(t) < 8 else 0)) * 60
        end = int(m[3]) * 60 + int(m[4]) if m else start + 60
        slots.append(((l['box'][0] + l['box'][2]) / 2, start, end))
    horiz, vert = segments(page)
    cells = realtruth.regions(horiz, vert)
    hy = (header[0]['box'][1] + header[0]['box'][3]) / 2
    edges = sorted({round(x, 1) for x, a, b in vert if a - 3 <= hy <= b + 3})
    left = max((e for e in edges if e < slots[0][0]), default=0)
    day_boxes = []
    for l, d in days:
        got = [b for b in cells if c.inside(b, l)]
        if got:
            day_boxes.append((got[0], d))
    if not day_boxes:
        return out
    last_y = max(b[3] for b, _ in day_boxes)
    used = set()
    for box in sorted(cells, key=lambda b: ((b[2] - b[0]) * (b[3] - b[1]), b[1], b[0])):
        if box[0] < left - TOL or box[1] < hy + 2 or box[3] > last_y + TOL:
            continue
        got = sorted((l for l in lines if c.inside(box, l) and id(l) not in used),
                     key=lambda l: (round(l['box'][1]), l['box'][0]))
        if not got:
            continue
        used.update(id(l) for l in got)
        out['cells'] += 1
        texts = [c.tidy(l['text']) for l in got]
        full = ' | '.join(texts)
        notes = []
        cy = (box[1] + box[3]) / 2
        day = [d for b, d in day_boxes if b[1] - TOL <= cy <= b[3] + TOL]
        cols = [s for s in slots if box[0] - 1 <= s[0] <= box[2] + 1]
        if not cols:                                     # a cell narrower than a column
            cols = [min(slots, key=lambda s: abs(s[0] - (box[0] + box[2]) / 2))]
        if len(day) != 1:
            out['excluded'].append(('no_day_or_column', list(box), full))
            continue
        if not all(any(abs(x - e) <= TOL for e in edges) for x in (box[0], box[2])):
            out['break4'] += 1
            notes.append('not_whole_columns')
        if re.search(r'\bto \d{1,2} ?pm\b', full):       # the cell prints an end the columns do not show
            out['break4'] += 1
            notes.append('end_printed_in_cell')
        first = next((i for i, t in enumerate(texts) if t.startswith('[')), None)
        venue, course_lines = '', texts
        if first is not None:
            course_lines = texts[:first]
            rest = ' '.join(texts[first:])
            rest = re.sub(r'(\d\d\.\d) (\d\d)(?=\])', r'\1\2', rest)          # room number broken by the line wrap
            venue = ', '.join(c.tidy(v) for v in re.findall(r'\[([^\]]*)\]', rest) if not NOTROOM.search(c.tidy(v)))
            if c.tidy(rest.rsplit(']', 1)[-1]):
                notes.append('text_after_room')
        elif '[' in full:                                # bracket opening in the middle of a line
            m = re.search(r'^(.*?)\[([^\]]*)\]', ' '.join(texts))
            if m and not NOTROOM.search(c.tidy(m[2])):
                course_lines, venue = [m[1]], c.tidy(m[2])
        if not venue and len(course_lines) > 1 and not NOTROOM.search(course_lines[-1]):  # no square brackets
            last = course_lines[-1]
            inner = last[1:-1] if last.startswith('(') and last.endswith(')') else ''
            if inner and inner.split()[0].lower() in vocabulary:
                venue, course_lines = inner, course_lines[:-1]
                notes.append('room_without_bracket')
            elif last.lower().replace(' ', '') in vocabulary or ROOMLIKE.search(last):
                venue, course_lines = last, course_lines[:-1]
                notes.append('room_without_bracket')
        course = c.tidy(' '.join(course_lines))
        codes = [set(CODE.findall(t)) for t in course_lines]
        if len({x for s in codes for x in s if len(x) >= 3}) > 1 and sum(1 for s in codes if s) > 1:
            out['break6'] += 1
            notes.append('several_events')
        if not venue or not course:
            out['excluded'].append(('no_room' if not venue else 'no_course', list(box), full))
            continue
        out['events'].append(c.event(course, venue, day[0], cols[0][1], cols[-1][2], list(box), notes))
    out['events'].sort(key=lambda e: (e['weekday'], e['start'], e['box'][1], e['box'][0]))
    for l in lines:
        x, y = (l['box'][0] + l['box'][2]) / 2, (l['box'][1] + l['box'][3]) / 2
        if left < x and hy + 5 < y < last_y and id(l) not in used:
            out['notes'].append(('unassigned', list(l['box']), l['text']))
    return out


def extract(pdf_paths, cap=120):
    vocabulary = set()
    for name in pdf_paths:
        with pymupdf.open(name) as doc:
            for page in doc:
                vocabulary.update(c.tidy(v).lower().replace(' ', '') for v in re.findall(r'\[([^\]\n]*)\]', page.get_text()))
    records = []
    for name in pdf_paths:
        with pymupdf.open(name) as doc:
            for n, page in enumerate(doc):
                if page.rotation:
                    page.remove_rotation()
                records.append((os.path.basename(name), n, page.get_text(), parse_page(page, vocabulary)))
    return c.finish(records, cap)


def unit_of(record):
    return record['file']            # one file = one programme-year timetable


def parse(pdf_paths):
    return {p: {'events': r['events'], 'group': unit_of(r), 'file': r['file'], 'page': r['page']}
            for p, r in extract(pdf_paths)[0].items()}
