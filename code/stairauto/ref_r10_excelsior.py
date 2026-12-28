"""Evaluation side only (round 10): Excelsior Community College, Jamaica (CELCAT Web Publisher, group PDFs, 2026/27
semester 1). PDF text layer and ruling only. NOT verified gold.

Cell text is one wrapped string 'Course name (CODE); group codes...; lecturer...; room' under an optional shaded title.
Course = the first ';' item as printed (name and code). Venue = the last ';' item (preceded by any further items that are room names elsewhere, joined with '; '), unless it is a person ('Surname,
First') or a group code of the site's group list: then no room is printed (cell excluded and counted). Lecturers and
group codes are not scored. Start/end = the rows the box covers (row labels print start and end); a box edge off a row
line by more than 5 pt breaks the whole-slot condition. 'Event too large - resources not printed' cells are excluded.
"""
import os
import re
from collections import Counter

import pymupdf

from . import ref_r10_celcat as celcat
from . import ref_r10_common as c


def group_codes(folder):
    with open(os.path.join(folder, 'finder.xml'), encoding='utf-8-sig') as f:
        xml = f.read()
    names = re.findall(r'<resource [^>]*type="group"[^>]*>.*?<name>(.*?)</name>', xml, re.S)
    return {n.split(',')[0].strip().lower() for n in names}


def parse_page(page, groups, words, rooms=frozenset()):
    out = c.new_page()
    lines = c.text_lines(page)
    out['title'] = next((c.tidy(l['text']) for l in lines if l['text'].startswith('Group timetable')), '')
    cols, rows, boxes, bars = celcat.grid(page, lines)
    for box in sorted(boxes, key=lambda b: (b.x0, b.y0)):
        got = [l for l in lines if c.inside(box, l, 1)]
        if not got:
            continue
        out['cells'] += 1
        bar = [b for b in bars if box.x0 - 2 <= b.x0 and b.x1 <= box.x1 + 2 and box.y0 - 2 <= b.y0 <= box.y1]
        body = [l for l in got if not any(c.inside(b, l) for b in bar)]
        body.sort(key=lambda l: (round(l['box'][1]), l['box'][0]))
        merged = []                                     # spans of one visual line (hyperlinked group codes)
        for l in body:
            if merged and abs(merged[-1][0] - l['box'][1]) < 2:
                merged[-1][1] += l['text']
            else:
                merged.append([l['box'][1], l['text']])
        notes = []
        text = c.join([m[1] for m in merged], words, notes)
        single = [c.tidy(m[1]) for m in merged]
        full = c.tidy(' | '.join(l['text'] for l in got))
        day = celcat.column(cols, box)
        covered = [r for r in rows if r[0] < box.y1 - 3 and r[1] > box.y0 + 3]
        if day is None or not covered or not covered[0][2] or not covered[-1][2]:
            out['excluded'].append(('no_day_or_row', list(box), full))
            continue
        if abs(box.y0 - covered[0][0]) > celcat.SLACK or abs(box.y1 - covered[-1][1]) > celcat.SLACK:
            out['break4'] += 1
            notes.append('not_whole_rows')
        if 'Event too large' in text:
            out['excluded'].append(('not_printed', list(box), full))
            continue
        items = [i.strip() for i in text.split(';') if i.strip()]
        course = items[0] if items else ''
        venue = items[-1] if len(items) > 1 else ''
        if course and not any(course in t for t in single):
            notes.append('course_wrapped')
        if ',' in venue or venue.replace(' ', '').lower() in groups or re.search(r'\([A-Za-z]{3,} ?\d{3,}\)', venue):
            venue = ''
        if venue:                                       # several rooms: earlier items that are rooms elsewhere
            i = len(items) - 2
            while i > 0 and items[i].replace(' ', '') in rooms and items[i].replace(' ', '').lower() not in groups:
                venue, i = items[i] + '; ' + venue, i - 1
            if not all(any(v in t for t in single) for v in venue.split('; ')):
                notes.append('venue_wrapped')
        if len(re.findall(r'\([A-Za-z]{3,} ?\d{4}\)', text)) > 1:
            out['break6'] += 1
            notes.append('several_events')
        if not re.search(r'\([^)]*\d{3}[^)]*\)', course):
            notes.append('course_without_code')
        if not course or not venue:
            out['excluded'].append(('no_room' if course else 'no_course', list(box), full))
            continue
        out['events'].append(c.event(course, venue, day, covered[0][2][0], covered[-1][2][-1], list(box), notes))
    out['events'].sort(key=lambda e: (e['weekday'], e['start'], e['box'][0]))
    return out


def respell(records):
    """A field that wrapped over lines is written as the same characters are most often printed on one line (spaces
    ignored); a wrapped field never printed on one line keeps the joined form."""
    for field in ('course', 'venue'):
        whole = {}
        for *_, r in records:
            for e in r['events']:
                if field + '_wrapped' not in e['flags']:
                    whole.setdefault(e[field].replace(' ', ''), Counter())[e[field]] += 1
        for *_, r in records:
            for e in r['events']:
                key = e[field].replace(' ', '')
                if field + '_wrapped' in e['flags'] and key in whole:
                    e[field] = whole[key].most_common(1)[0][0]
    one = {}                            # each room of a several-room venue gets its usual one-line spelling
    for *_, r in records:
        for e in r['events']:
            if '; ' not in e['venue'] and 'venue_wrapped' not in e['flags']:
                one.setdefault(e['venue'].replace(' ', ''), Counter())[e['venue']] += 1
    for *_, r in records:
        for e in r['events']:
            e['venue'] = '; '.join(one[v.replace(' ', '')].most_common(1)[0][0] if v.replace(' ', '') in one else v
                                   for v in e['venue'].split('; '))


    for *_, r in records:               # 'Online' broken by the line wrap and never printed whole with that number
        for e in r['events']:
            e['venue'] = re.sub(r'(?i)\bo ?n ?l ?i ?n ?e\b', lambda m: m[0].replace(' ', ''), e['venue'])


def extract(pdf_paths, cap=120):
    """-> (pages {pid: record}, info)"""
    groups = group_codes(os.path.dirname(os.path.abspath(pdf_paths[0])))
    words = c.words_of(pdf_paths)
    rooms = frozenset()
    for _ in range(2):                  # pass 1 collects the room names (last items), pass 2 uses them
        records = []
        for name in pdf_paths:
            with pymupdf.open(name) as doc:
                for n, page in enumerate(doc):
                    records.append((os.path.basename(name), n, page.get_text(),
                                    parse_page(page, groups, words, rooms)))
        rooms = frozenset(e['venue'].replace(' ', '') for *_, r in records for e in r['events'])
    respell(records)
    return c.finish(records, cap)


def unit_of(record):
    return record['file']            # one file = one group timetable


def parse(pdf_paths):
    return {p: {'events': r['events'], 'group': unit_of(r), 'file': r['file'], 'page': r['page']}
            for p, r in extract(pdf_paths)[0].items()}
