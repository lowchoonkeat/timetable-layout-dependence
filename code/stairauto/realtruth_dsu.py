"""Reference events of the DSU (external school) exports from the PDF text layer and ruling.

Automatically derived, NOT verified gold. Evaluation side only; no method module may import it.
Cell layout (rules written from CS pages 0 and 10 only): room top left, course centred (possibly several lines),
teacher bottom right; slot header = number, start time, end time; vertical day names.
"""
import re

import pymupdf

from . import config, realtruth

DATA = config.ROOT.parent / 'external-dsu'
FILES = (('19-sepCS.pdf', 0), ('19-sepDATA-SCIENCE.pdf', 100))   # page id = offset + 0-based page number
ADAPT = (0, 10)
DAYS = ('Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday')
_TIME = re.compile(r'(\d{1,2}):(\d{2})\s*([AP]M)?')


def minutes(text):
    m = _TIME.fullmatch(text.strip())
    h, mark = int(m[1]), m[3]
    if mark:
        h = h % 12 + (12 if mark == 'PM' else 0)
    elif h < 8:
        h += 12
    return h * 60 + int(m[2])


def hhmm(v):
    return f'{v // 60:02d}:{v % 60:02d}'


def parse_page(page):
    """-> dict(title, slots [(box, start, end)], days, events, excluded [(reason, box, text)], notes)"""
    spans = [s for b in page.get_text('dict')['blocks'] for l in b.get('lines', []) for s in l['spans']
             if s['text'].strip()]
    horiz, vert = realtruth._segments(page)
    cells = realtruth.regions(horiz, vert)

    def inside(box):
        got = [s for s in spans if box[0] <= (s['bbox'][0] + s['bbox'][2]) / 2 <= box[2]
               and box[1] <= (s['bbox'][1] + s['bbox'][3]) / 2 <= box[3]]
        return sorted(got, key=lambda s: (round(s['bbox'][1]), s['bbox'][0]))

    title = next((s['text'].strip() for s in spans if s['size'] > 20 and s['text'].strip().startswith('BS')), '')
    slots, days = [], []
    for box in cells:
        got = inside(box)
        times = [s['text'] for s in got if _TIME.fullmatch(s['text'].strip())]
        if len(times) == 2:
            slots.append((box, minutes(times[0]), minutes(times[1])))
        texts = [s['text'].strip() for s in got]
        if len(texts) == 1 and texts[0] in DAYS:
            days.append((box, DAYS.index(texts[0]) + 1))
    slots.sort(key=lambda s: s[0][0])
    out = {'title': title, 'slots': slots, 'days': days, 'events': [], 'excluded': [], 'notes': []}
    if len(slots) < 2 or not days:
        out['excluded'].append(('no_grid_or_headers', None, ''))
        return out
    first_x, first_y = slots[0][0][0], slots[0][0][3]
    for box in cells:
        if box[0] < first_x - 1 or box[1] < first_y - 1:
            continue
        got = inside(box)
        if not got:
            continue
        full = ' | '.join(s['text'].strip() for s in got)
        day = [(b, d) for b, d in days if b[1] - 1 <= (box[1] + box[3]) / 2 <= b[3] + 1]
        cols = [i for i, (b, _, _) in enumerate(slots) if box[0] - 1 <= (b[0] + b[2]) / 2 <= box[2] + 1]
        if len(day) != 1 or not cols:
            out['excluded'].append(('no_day_or_slot', box, full))
            continue
        room = [s for s in got if s['bbox'][1] - box[1] < 10 and s['bbox'][0] - box[0] < 14]
        teacher = [s for s in got if s not in room and box[3] - s['bbox'][3] < 10 and box[2] - s['bbox'][2] < 14]
        course = [s for s in got if s not in room and s not in teacher]
        centre = (box[0] + box[2]) / 2
        if not room or not course:
            out['excluded'].append(('incomplete_source', box, full))
            continue
        if len(room) != 1 or any(abs((s['bbox'][0] + s['bbox'][2]) / 2 - centre) > 6 for s in course):
            out['excluded'].append(('ambiguous', box, full))
            continue
        if not teacher:
            out['notes'].append(('no_teacher', box, full))
        day_box, day_no = day[0]
        half = None
        if box[3] - box[1] < 0.75 * (day_box[3] - day_box[1]):
            half = f's{round(4 * (box[1] - day_box[1]) / (day_box[3] - day_box[1]))}'
        out['events'].append({
            'course': ' '.join(' '.join(s['text'].strip() for s in course).split()), 'weekday': day_no,
            'start': hhmm(slots[cols[0]][1]), 'end': hhmm(slots[cols[-1]][2]),
            'venue': ' '.join(room[0]['text'].split()), 'half': half, 'box': box,
            'course_lines': len(course), 'teacher': ' '.join(s['text'].strip() for s in teacher)})
    return out


def group_of(title, pid):
    """Programme + semester, e.g. 'BS-CS-3E' -> 'CS-3' (bootstrap unit)."""
    m = re.search(r'BS\W*([A-Z]+)\W*(\d+)', title)
    return f'{m[1]}-{m[2]}' if m else f'page-{pid}'


def extract(pages=None):
    """page id -> parse_page result."""
    out = {}
    for name, offset in FILES:
        with pymupdf.open(DATA / name) as doc:
            for i, page in enumerate(doc):
                if pages is None or offset + i in pages:
                    out[offset + i] = parse_page(page)
    return out


def invariants(parsed):
    """Violations over all pages; [] when the reference is consistent."""
    bad = []
    for pid, r in parsed.items():
        starts, ends = {s for _, s, _ in r['slots']}, {e for _, _, e in r['slots']}
        times = [(s, e) for _, s, e in r['slots']]
        if any(e <= s for s, e in times) or any(a[1] > b[0] for a, b in zip(times, times[1:])):
            bad.append((pid, 'slot table', times))
        for n, a in enumerate(r['events']):
            s, e = (int(a[k][:2]) * 60 + int(a[k][3:]) for k in ('start', 'end'))
            if e <= s or s not in starts or e not in ends:
                bad.append((pid, 'time', a['start'], a['end'], a['course']))
            if not (a['course'] and a['venue']):
                bad.append((pid, 'missing field', a))
            for b in r['events'][n + 1:]:
                if (a['weekday'] == b['weekday'] and max(a['start'], b['start']) < min(a['end'], b['end'])
                        and not (a['half'] and b['half'] and a['half'] != b['half'])):
                    bad.append((pid, 'overlap', a['course'], b['course'], a['weekday'], a['start']))
    return bad
