"""Evaluation side only: TAR UMT (aSc Timetables export) reference from the PDF text layer and ruling (NOT verified gold).

One group per page, weekday rows x half-hour columns. The header prints one range with am/pm per column; the second,
12-hour line of some sessions is not used. Cell layouts:
  wide    course (centred) / venue bottom left, teacher bottom right (the bottom line holds two items);
  narrow  course top / teacher middle / venue bottom (every line centred).
The course is the code with its type suffix as printed; a code that wraps is joined without a space, and the two codes
of a combined class as printed ('A/B(L)', or 'A B(L)' where no '/' is printed). The venue is taken
from its position and must also look like a room: a bottom line that does not (a teacher's name) means no venue is
printed, and the cell is excluded and counted. The teacher is kept only for error analysis and is not scored.
"""
import os
import re

import pymupdf

from . import realtruth
from .ref_comsats2026 import hhmm, inside, spans_of

DAYS = ('Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sa', 'Su')
_LABEL = re.compile(r'(\d{1,2})(?:\.(\d\d))?\s?-\s?(\d{1,2})(?:\.(\d\d))?\s?(am|pm|noon)')
VENUE = re.compile(r'(DK ?[A-Z]{1,3}( ?\d)?|DK ?\d|[A-Z]{1,2} ?\d{3}[A-Z]?|FOCS Online \d|\dG Lab|'
                   r'CC\d{3}( ?\(COE( lab\))?)?|TA\d{3}---\d{3})')
_VENUE_TAIL = re.compile(r'lab\)|\(\d+ pax\)')          # second line of a venue that wraps
_WRAPPED = re.compile(r'\d{0,2}(P\d)?\s?\([LTPB/|]+\)')  # second line of a course code that wraps
CODE = re.compile(r'[A-Z]{3,4}[- ]?\d{2}(\d|P\d)\d?')


def tidy(text):
    return ' '.join(text.split())


def lines_of(got):
    """Spans of one cell grouped into printed lines, top to bottom, each left to right."""
    lines = []
    for s in sorted(got, key=lambda s: (s['bbox'][1], s['bbox'][0])):
        if lines and s['bbox'][1] - lines[-1][-1]['bbox'][1] < 3:
            lines[-1].append(s)
        else:
            lines.append([s])
    return [sorted(l, key=lambda s: s['bbox'][0]) for l in lines]


def split_cell(texts):
    """[[items of line 1], ...] -> (course, venue, teacher, layout, flags); '' where not printed."""
    flags = []
    if len(texts[-1]) == 2:                    # wide: venue left, teacher right
        layout, head = 'wide', [' '.join(l) for l in texts[:-1]]
        venue, teacher = tidy(texts[-1][0]), tidy(texts[-1][1])
        if not VENUE.fullmatch(venue):
            flags.append('left_item_not_a_room')
            venue = ''
    else:
        layout = 'narrow'
        rows = [' '.join(l) for l in texts]
        if any(len(l) > 1 for l in texts):
            flags.append('two_items_above_bottom')
        venue_rows = []
        if len(rows) > 1 and _VENUE_TAIL.fullmatch(tidy(rows[-1])):
            venue_rows.insert(0, rows.pop())
            flags.append('venue_wraps')
        if len(rows) > 1 and VENUE.fullmatch(tidy(rows[-1])):
            venue_rows.insert(0, rows.pop())
        elif venue_rows:
            flags.append('wrapped_venue_not_a_room')
        venue = tidy(' '.join(venue_rows))
        head, teacher = rows, None
    n, course = 1, head[0].strip() if head else ''
    while n < len(head):
        previous, line = head[n - 1].strip(), head[n].strip()
        if _WRAPPED.fullmatch(tidy(line)) or previous.endswith('/'):
            course += line
        elif CODE.fullmatch(previous) and CODE.match(line):   # two codes of a combined class, printed without '/'
            course += ' ' + line
        else:
            break
        n += 1
    if n > 1:
        flags.append('course_wraps')
    course = tidy(course)
    rest = [tidy(h) for h in head[n:]]
    if teacher is None:
        teacher = ' '.join(rest)
    elif rest:
        flags.append('text_between_course_and_bottom_line')
    if not CODE.match(course):
        flags.append('course_not_a_code')
    if len(CODE.findall(course)) > 1:
        flags.append('combined_class')
    if any(CODE.search(r) for r in rest):
        flags.append('second_course_in_cell')
    return course, venue, teacher, layout, flags


def parse_page(page):
    if page.rotation:
        page.remove_rotation()  # in memory only: text, ruling and rendering then share one frame
    spans = spans_of(page)
    horiz, vert = realtruth._segments(page)
    cells = realtruth.regions(horiz, vert)
    out = {'title': tidy(' '.join(s['text'] for s in spans if s['bbox'][3] < 60)), 'events': [], 'excluded': [],
           'notes': [], 'slots': [], 'days': []}
    labels = sorted((s for s in spans if _LABEL.fullmatch(s['text'].strip())), key=lambda s: s['bbox'][0])
    for i, s in enumerate(labels):
        m = _LABEL.fullmatch(s['text'].strip())
        hour, minute = int(m[1]), int(m[2] or 0)
        start = hour * 60 + minute
        while out['slots'] and start <= out['slots'][-1][1]:     # am/pm names the end: column starts only move on
            start += 720
        if start != 480 + 30 * i:
            raise ValueError(f'header label {s["text"]!r} is not column {i}')
        out['slots'].append(((s['bbox'][0] + s['bbox'][2]) / 2, start, start + 30))
    for box in cells:
        got = inside(spans, box)
        if len(got) == 1 and got[0]['text'].strip() in DAYS and box[0] < 40:
            out['days'].append((box, DAYS.index(got[0]['text'].strip()) + 1))
    if len(labels) < 8 or len(out['days']) < 5:
        out['excluded'].append(('no_grid_or_headers', None, ''))
        return out
    days = out['days']
    first_x = max(b[2] for b, _ in days)
    first_y = min(b[1] for b, _ in days)
    last_y = max(b[3] for b, _ in days)
    used = set()
    # smallest cells first: where lessons overlap, the bounding box of a larger region must not collect their text
    for box in sorted(cells, key=lambda c: ((c[2] - c[0]) * (c[3] - c[1]), c[1], c[0])):
        if box[0] < first_x - 1 or box[1] < first_y - 1 or box[3] > last_y + 1:
            continue
        got = [s for s in inside(spans, box) if id(s) not in used]
        if not got:
            continue
        used.update(id(s) for s in got)
        lines = lines_of(got)
        texts = [[s['text'] for s in l] for l in lines]
        full = ' | '.join(' + '.join(tidy(t) for t in l) for l in texts)
        day = [(b, d) for b, d in days if b[1] - 1 <= (box[1] + box[3]) / 2 <= b[3] + 1]
        cols = [i for i, (x, _, _) in enumerate(out['slots']) if box[0] - 1 <= x <= box[2] + 1]
        if len(day) != 1 or not cols:
            out['excluded'].append(('no_day_or_slot', box, full))
            continue
        day_box, day_no = day[0]
        course, venue, teacher, layout, flags = split_cell(texts)
        half = None
        if box[3] - box[1] < 0.75 * (day_box[3] - day_box[1]):
            half = f's{round(4 * (box[1] - day_box[1]) / (day_box[3] - day_box[1]))}'
            flags.append('part_height')
        if box[3] - box[1] > 1.25 * (day_box[3] - day_box[1]):
            flags.append('spans_rows')
        for f in flags:
            out['notes'].append((f, box, full))
        if not venue or not CODE.match(course):
            out['excluded'].append(('no_venue' if not venue else 'no_course_code', box, full))
            continue
        out['events'].append({'course': course, 'weekday': day_no, 'start': hhmm(out['slots'][cols[0]][1]),
                              'end': hhmm(out['slots'][cols[-1]][2]), 'venue': venue, 'half': half, 'box': box,
                              'teacher': teacher, 'layout': layout, 'columns': len(cols), 'flags': flags})
    out['events'].sort(key=lambda e: (e['weekday'], e['start'], e['box'][1], e['box'][0]))
    for s in spans:  # text in the grid area that no cell holds
        x, y = (s['bbox'][0] + s['bbox'][2]) / 2, (s['bbox'][1] + s['bbox'][3]) / 2
        if first_x < x and first_y < y < last_y and id(s) not in used:
            out['notes'].append(('unassigned', s['bbox'], s['text']))
    return out


def extract(pdf_paths):
    """{page id (0.. in file order): page record with 'file' and 'page'}"""
    out, pid = {}, 0
    for name in pdf_paths:
        with pymupdf.open(name) as doc:
            for n, page in enumerate(doc):
                out[pid] = {**parse_page(page), 'file': os.path.basename(name), 'page': n}
                pid += 1
    return out


def parse(pdf_paths):
    """group = the PDF file (cohort), the bootstrap unit."""
    names = [os.path.basename(p) for p in pdf_paths]
    assert len(set(names)) == len(names), 'PDF file names must be unique within one batch'
    return {p: {'events': r['events'], 'group': r['file']} for p, r in extract(pdf_paths).items()}
