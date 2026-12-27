"""Evaluation side only: COMSATS Spring 2026 reference from the PDF text layer and ruling (NOT verified gold).

Cell layout: course top right and room bottom left, each possibly several lines; slot header = number, start, end;
day rows Mo..Su. A cell without a printed room is excluded (same rule as the 2024 reference); a short group tag printed bottom right
(G1, FIN, ...) is neither course nor venue.
"""
import re

import pymupdf

from . import parse as timeparse
from . import realtruth

DAYS = ('Mo', 'Tu', 'We', 'Th', 'Fr', 'Sa', 'Su')
_TIME = re.compile(r'\d{1,2}:\d{2}')


def hhmm(v):
    return f'{v // 60:02d}:{v % 60:02d}'


def spans_of(page):
    return [s for b in page.get_text('dict')['blocks'] for l in b.get('lines', []) for s in l['spans']
            if s['text'].strip()]


def inside(spans, box):
    got = [s for s in spans if box[0] <= (s['bbox'][0] + s['bbox'][2]) / 2 <= box[2]
           and box[1] <= (s['bbox'][1] + s['bbox'][3]) / 2 <= box[3]]
    return sorted(got, key=lambda s: (round(s['bbox'][1]), s['bbox'][0]))


def join(spans):
    return ' '.join(' '.join(s['text'].strip() for s in spans).split()).replace('\ufffd', '\u2013')


def stacks(got):
    """Spans (sorted by y) split where the vertical gap between lines exceeds one line height."""
    blocks = [[got[0]]]
    for s in got[1:]:
        last = blocks[-1][-1]['bbox']
        if s['bbox'][1] - last[3] > 0.8 * (last[3] - last[1]):
            blocks.append([])
        blocks[-1].append(s)
    return blocks


def parse_page(page):
    if page.rotation:
        page.remove_rotation()  # in memory only: text, ruling and rendering then share one frame
    spans = spans_of(page)
    horiz, vert = realtruth._segments(page)
    cells = realtruth.regions(horiz, vert)
    title = join([s for s in spans if s['bbox'][3] < 60])
    slots, days = [], []
    for box in cells:
        got = inside(spans, box)
        times = [s['text'].strip() for s in got if _TIME.fullmatch(s['text'].strip())]
        if len(times) == 2 and box[1] < 130:
            slots.append((box, *times))
        if len(got) == 1 and got[0]['text'].strip() in DAYS and box[0] < 40:
            days.append((box, DAYS.index(got[0]['text'].strip()) + 1))
    slots.sort(key=lambda s: s[0][0])
    out = {'title': title, 'slots': [], 'days': days, 'events': [], 'excluded': [], 'notes': []}
    previous = 0
    for box, a, b in slots:  # no AM/PM is printed: slot times only move forward (evening rule)
        start = realtruth._minutes(a)
        if start < previous:
            start += 720
        end = timeparse.after_start(start, realtruth._minutes(b))
        out['slots'].append((box, start, end))
        previous = end
    if len(slots) < 2 or not days:
        out['excluded'].append(('no_grid_or_headers', None, ''))
        return out
    slots = out['slots']
    first_x, first_y = slots[0][0][0], slots[0][0][3]
    used = set()
    # smallest cells first: the bounding box of an L-shaped background region must not re-collect the text of a cell
    for box in sorted(cells, key=lambda c: ((c[2] - c[0]) * (c[3] - c[1]), c[1], c[0])):
        if box[0] < first_x - 1 or box[1] < first_y - 1:
            continue
        got = [s for s in inside(spans, box) if id(s) not in used]
        tags = [s for s in got if box[3] - s['bbox'][3] < 10 and box[2] - s['bbox'][2] < 14
                and s['bbox'][0] - box[0] > 40 and len(s['text'].strip()) <= 4]  # group tag bottom right (G1, FIN)
        used.update(id(s) for s in tags)
        got = [s for s in got if id(s) not in used]
        if not got:
            continue
        used.update(id(s) for s in got)
        full = ' | '.join(s['text'].strip() for s in got)
        day = [(b, d) for b, d in days if b[1] - 1 <= (box[1] + box[3]) / 2 <= b[3] + 1]
        cols = [i for i, (b, _, _) in enumerate(slots) if box[0] - 1 <= (b[0] + b[2]) / 2 <= box[2] + 1]
        if len(day) != 1 or not cols:
            out['excluded'].append(('no_day_or_slot', box, full))
            continue
        blocks = stacks(got)  # course = the block hanging from the top, room = the block standing on the bottom
        if len(blocks) == 1:  # half-height cells: course and room lines nearly touch; split by the left edge
            left, n = got[-1]['bbox'][0], len(got) - 1
            while n > 0 and abs(got[n - 1]['bbox'][0] - left) <= 1.5:
                n -= 1
            if n and left - box[0] < 14:
                blocks = [got[:n], got[n:]]
        course = blocks[0] if blocks[0][0]['bbox'][1] - box[1] < 9 else []
        room = blocks[-1] if box[3] - max(s['bbox'][3] for s in blocks[-1]) < 10 else []
        if not room or not course or room is course:
            out['excluded'].append(('incomplete_source', box, full))
            continue
        if len(blocks) != 2:
            out['excluded'].append(('ambiguous', box, full))
            continue
        day_box, day_no = day[0]
        half = None
        if box[3] - box[1] < 0.75 * (day_box[3] - day_box[1]):
            half = f's{round(4 * (box[1] - day_box[1]) / (day_box[3] - day_box[1]))}'
        out['events'].append({'course': join(course), 'weekday': day_no, 'start': hhmm(slots[cols[0]][1]),
                              'end': hhmm(slots[cols[-1]][2]), 'venue': join(room), 'half': half, 'box': box, 'tag': join(tags)})
    out['events'].sort(key=lambda e: (e['weekday'], e['start'], e['box'][1], e['box'][0]))
    for s in spans:  # text in the grid area that no cell holds
        if s['bbox'][1] > first_y and s['bbox'][0] > first_x and s['bbox'][3] < cells_bottom(cells) and id(s) not in used:
            out['notes'].append(('unassigned', s['bbox'], s['text']))
    return out


def cells_bottom(cells):
    return max(c[3] for c in cells)


def group_of(title, pid):
    """Intake + programme with sections merged ('FA24-CHE-A (Semester 4)' -> 'FA24-CHE'); pages without an intake
    code (repeater and department pages) group by their title without the running numbers."""
    m = re.search(r'\b((?:FA|SP)\d{2})\s*-\s*([A-Za-z][A-Za-z0-9.]*)', title)
    if m:
        return f'{m[1]}-{m[2]}'
    rest = re.sub(r'^\d+\s+|\s+\d+$', '', title.split('1730')[-1].strip())
    return rest or f'page-{pid}'


def extract(pdf_paths):
    out, pid = {}, 0
    for name in pdf_paths:
        with pymupdf.open(name) as doc:
            for page in doc:
                out[pid] = parse_page(page)
                pid += 1
    return out


def parse(pdf_paths):
    return {p: {'events': r['events'], 'group': group_of(r['title'], p)} for p, r in extract(pdf_paths).items()}
