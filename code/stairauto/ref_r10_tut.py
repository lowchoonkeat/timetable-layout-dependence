"""Evaluation side only (round 10): Tshwane University of Technology, Faculty of Science group timetables (CELCAT PDF).
PDF text layer and ruling only. NOT verified gold.

Cell text: shaded title 'TYPE, hh:mmam-hh:mmpm', then 'Module:', 'Staff:', 'Room:' blocks. Course = the Module value as
printed (field label removed); venue = the Room value as printed (label removed, campus and seats kept). Lecturers are
not scored. Start/end = the time printed in the cell (it prints over the row labels, as for Bahria); it breaks the
whole-slot condition if start is not a row start or end not a row end (row end = next row label, last row +30 min).
A cell without a Module or a Room line, or with resources not printed, is excluded and counted. Weekday pages with
dates are calendar weeks. The unit is the group timetable: PAGE_1 / PAGE_2 files of one group share it.
"""
import os
import re

import pymupdf

from . import ref_r10_celcat as celcat
from . import ref_r10_common as c

LABEL = re.compile(r'^(Module|Staff|Room|Group|Notes?)\s*:\s*(.*)$')


def parse_page(page, words):
    if page.rotation:
        page.remove_rotation()
    out = c.new_page()
    lines = c.text_lines(page)
    head = sorted((l for l in lines if l['box'][3] < 60), key=lambda l: l['box'][1])
    out['title'] = c.tidy(' '.join(l['text'] for l in head))
    cols, rows, boxes, bars = celcat.grid(page, lines)
    timed = [r for r in rows if r[2]]
    starts = {r[2][0] for r in timed}
    ends = {b[2][0] for b in timed[1:]} | ({timed[-1][2][0] + 30} if timed else set())
    ends |= {s + 30 for s in starts}
    for box in sorted(boxes, key=lambda b: (b.x0, b.y0)):
        got = sorted((l for l in lines if c.inside(box, l, 1)), key=lambda l: (round(l['box'][1]), l['box'][0]))
        if not got:
            continue
        out['cells'] += 1
        notes = []
        full = c.tidy(' | '.join(l['text'] for l in got))
        day = celcat.column(cols, box)
        bar = [b for b in bars if box.x0 - 2 <= b.x0 and b.x1 <= box.x1 + 2 and box.y0 - 2 <= b.y0 <= box.y1]
        title = [l for l in got if any(c.inside(b, l, 1) for b in bar)] or got[:1]
        times = list(c.CLOCK.finditer(''.join(l['text'].strip() for l in title)))
        if len(times) < 2:                                   # title wrapped below the shaded bar
            times = list(c.CLOCK.finditer(''.join(l['text'].strip() for l in got[:2])))
            title = got[:2]
        if day is None or len(times) < 2:
            out['excluded'].append(('no_day_or_time', list(box), full))
            continue
        start, end = c.minutes(times[0]), c.minutes(times[1])
        if start not in starts or end not in ends:
            out['break4'] += 1
            notes.append('not_whole_rows')
        fields, label = {}, None
        for l in got:
            if l in title:
                continue
            m = LABEL.match(l['text'].strip())
            if m:
                label = m[1]
                fields.setdefault(label, []).append([])
                if m[2]:
                    fields[label][-1].append(m[2])
            elif label:
                fields[label][-1].append(l['text'].strip())
        course = [c.join(v, words, notes) for v in fields.get('Module', []) if v]
        venue = [c.join(v, words, notes) for v in fields.get('Room', []) if v]
        if len(course) > 1 or len(venue) > 1:
            out['break6'] += 1
            notes.append('several_events')
        course, venue = ', '.join(course), ', '.join(venue)
        if not course or not venue or 'resources not printed' in full:
            out['excluded'].append(('not_printed' if 'resources not printed' in full
                                    else 'no_room' if course else 'no_course', list(box), full))
            continue
        out['events'].append(c.event(course, venue, day, start, end, list(box), notes))
    out['events'].sort(key=lambda e: (e['weekday'], e['start'], e['box'][0]))
    return out


def extract(pdf_paths, cap=120):
    words = c.words_of(pdf_paths)
    records = []
    for name in pdf_paths:
        with pymupdf.open(name) as doc:
            for n, page in enumerate(doc):
                if page.rotation:
                    page.remove_rotation()
                records.append((os.path.basename(name), n, page.get_text(), parse_page(page, words)))
    return c.finish(records, cap)


def unit_of(record):
    return re.sub(r'_PAGE_?\d+', '', record['file'])


def parse(pdf_paths):
    return {p: {'events': r['events'], 'group': unit_of(r), 'file': r['file'], 'page': r['page']}
            for p, r in extract(pdf_paths)[0].items()}
