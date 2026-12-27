"""Reference events from the PDF text layer and vector ruling (automatically derived, NOT verified gold).

Only evaluation / labelling code may import this module.
"""
import re

import pymupdf

from . import config, parse


ROOM = re.compile(r'^[A-Z]{1,2}-\d{1,3}(-[A-Z])?$|^(PC|Che|ChE|Pharma\.D|Applied Physics) Lab|Lab-D$')
TEACHER = re.compile(r'^(Dr\.|Prof\.|(CS|ChE|MS|ECE|CIF|PHY|Chemistry|VF)-)')


def _cluster(values, tol=1.5):
    out = []
    for v in sorted(values):
        if not out or v - out[-1][-1] > tol:
            out.append([v])
        else:
            out[-1].append(v)
    return [sum(c) / len(c) for c in out]


def _segments(page):
    horiz, vert = [], []
    for d in page.get_drawings():
        for item in d['items']:
            if item[0] == 'l':
                a, b = item[1], item[2]
                if abs(a.y - b.y) < 0.5:
                    horiz.append((a.y, min(a.x, b.x), max(a.x, b.x)))
                elif abs(a.x - b.x) < 0.5:
                    vert.append((a.x, min(a.y, b.y), max(a.y, b.y)))
            elif item[0] == 're' and d['type'] != 'f':
                r = item[1]
                horiz += [(r.y0, r.x0, r.x1), (r.y1, r.x0, r.x1)]
                vert += [(r.x0, r.y0, r.y1), (r.x1, r.y0, r.y1)]
    return horiz, vert


def regions(horiz, vert):
    """Merge atomic rectangles that are not separated by a ruling segment."""
    xs = _cluster([v[0] for v in vert])
    ys = _cluster([h[0] for h in horiz])
    nx, ny = len(xs) - 1, len(ys) - 1
    parent = {(i, j): (i, j) for i in range(nx) for j in range(ny)}

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for i in range(nx):
        for j in range(ny):
            cx, cy = (xs[i] + xs[i + 1]) / 2, (ys[j] + ys[j + 1]) / 2
            if i + 1 < nx and not any(abs(x - xs[i + 1]) < 1.5 and a - 1 <= cy <= b + 1 for x, a, b in vert):
                parent[find((i, j))] = find((i + 1, j))
            if j + 1 < ny and not any(abs(y - ys[j + 1]) < 1.5 and a - 1 <= cx <= b + 1 for y, a, b in horiz):
                parent[find((i, j))] = find((i, j + 1))
    groups = {}
    for cell in parent:
        groups.setdefault(find(cell), []).append(cell)
    return [(xs[min(c[0] for c in g)], ys[min(c[1] for c in g)],
             xs[max(c[0] for c in g) + 1], ys[max(c[1] for c in g) + 1]) for g in groups.values()]


def _minutes(text):
    h, m = map(int, text.split(':'))
    if h < 8:
        h += 12
    return h * 60 + m


def parse_page(page):
    """-> (events, excluded) ; excluded = [(reason, box, text)]"""
    spans = [s for b in page.get_text('dict')['blocks'] for l in b.get('lines', []) for s in l['spans']
             if s['text'].strip()]
    horiz, vert = _segments(page)
    cells = regions(horiz, vert) if horiz and vert else []

    def inside(box):
        return [s for s in spans if box[0] <= (s['bbox'][0] + s['bbox'][2]) / 2 <= box[2]
                and box[1] <= (s['bbox'][1] + s['bbox'][3]) / 2 <= box[3]]

    slots, days = [], []
    for box in cells:
        text = ' '.join(s['text'] for s in inside(box))
        m = re.search(r'(\d{1,2}:\d{2})\s*-\s*(\d{1,2}:\d{2})', text)
        if m and box[1] < 130:
            start = _minutes(m[1])
            slots.append((box, start, parse.after_start(start, _minutes(m[2]))))
        for i, d in enumerate(('Mo', 'Tu', 'We', 'Th', 'Fr', 'Sa', 'Su')):
            if text.strip() == d and box[0] < 40:
                days.append((box, i + 1))
    events, excluded = [], []
    if len(slots) != 8 or len(days) < 5:
        return events, ([('no_grid_or_headers', None, '')] if len(spans) > 12 else [])
    slots.sort(key=lambda s: s[0][0])
    first_x, first_y = slots[0][0][0], slots[0][0][3]
    for box in cells:
        if box[0] < first_x - 1 or box[1] < first_y - 1:
            continue
        got = inside(box)
        if not got:
            continue
        full_text = ' | '.join(s['text'] for s in got)
        day = [(b, d) for b, d in days if b[1] - 1 <= (box[1] + box[3]) / 2 <= b[3] + 1]
        cols = [i for i, (b, _, _) in enumerate(slots) if box[0] - 1 <= (b[0] + b[2]) / 2 <= box[2] + 1]
        if len(day) != 1 or not cols:
            excluded.append(('no_day_or_slot', box, full_text))
            continue
        lines = []
        for s in sorted(got, key=lambda s: (s['bbox'][1], s['bbox'][0])):
            if lines and abs(s['bbox'][1] - lines[-1][0]['bbox'][1]) < 2:
                lines[-1].append(s)
            else:
                lines.append([s])
        for line in lines:
            line.sort(key=lambda s: s['bbox'][0])
        venue_span = lines[-1][-1]
        has_venue = box[2] - venue_span['bbox'][2] < 9 and box[3] - venue_span['bbox'][3] < 9
        if not has_venue and not any(ROOM.search(s['text'].strip()) for s in got):
            excluded.append(('incomplete_source', box, full_text))  # no room is printed in this cell
            continue
        first = lines[0][0]
        top_ok = first['bbox'][1] - box[1] < 9 and first['bbox'][0] - box[0] < 14
        if not has_venue or not top_ok or first is venue_span:
            excluded.append(('ambiguous', box, full_text))
            continue
        # course: the first span plus following lines that start at the same indentation, are tightly
        # spaced and are not a teacher line (the venue may share the baseline of the last of them)
        height = first['bbox'][3] - first['bbox'][1]
        course_spans, previous = [first], first
        for line in lines:
            head = line[0]
            if head is first:
                kept = [s for s in line if s is not venue_span]
            else:
                if (head is venue_span or abs(head['bbox'][0] - first['bbox'][0]) >= 1.0
                        or head['bbox'][1] - previous['bbox'][1] >= 1.3 * height or TEACHER.match(head['text'].strip())):
                    break
                kept = [s for s in line if s is not venue_span]
                course_spans.append(head)
                previous = head
            for s in kept[1:]:  # same-baseline pieces; anything overlapping (a teacher printed over) is skipped
                if -1.0 <= s['bbox'][0] - course_spans[-1]['bbox'][2] < 4.0:
                    course_spans.append(s)
        course = ' '.join(s['text'].strip() for s in course_spans)
        course = course.replace('\ufffd', '\u2013')  # en dash that the PDF's font map cannot name
        day_box, day_no = day[0]
        half = None
        if box[3] - box[1] < 0.75 * (day_box[3] - day_box[1]):
            half = 'top' if (box[1] + box[3]) / 2 < (day_box[1] + day_box[3]) / 2 else 'bottom'
        events.append({'course': ' '.join(course.split()), 'weekday': day_no,
                       'start': f'{slots[cols[0]][1] // 60:02d}:{slots[cols[0]][1] % 60:02d}',
                       'end': f'{slots[cols[-1]][2] // 60:02d}:{slots[cols[-1]][2] % 60:02d}',
                       'venue': ' '.join(venue_span['text'].split()), 'half': half, 'box': box})
    # a merged background region that only re-collects the text of parsed half cells is not a cell of its own
    def covered(s):
        cx, cy = (s['bbox'][0] + s['bbox'][2]) / 2, (s['bbox'][1] + s['bbox'][3]) / 2
        return any(e['box'][0] <= cx <= e['box'][2] and e['box'][1] <= cy <= e['box'][3] for e in events)
    excluded = [(r, b, t) for r, b, t in excluded if b is None or not all(covered(s) for s in inside(b))]
    return events, excluded


def extract():
    """page index -> (events, excluded)."""
    with pymupdf.open(config.REAL_PDF) as doc:
        return {i: parse_page(page) for i, page in enumerate(doc)}
