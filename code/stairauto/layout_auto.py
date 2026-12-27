"""School-independent layout (iteration 5): grid, position slots and field roles from unlabelled images only.

analyse(gray)   -> every text line of every cell (no roles yet); read by auto_obs with all readers.
compose(obs)    -> chooses the time/day lines, infers which position slot is course / venue / teacher from the whole
                   batch and returns observations in the form the arms expect.
No page size, school, vocabulary or room format is used.
"""
import copy
import itertools
import re
from collections import Counter, defaultdict

import cv2
import numpy as np

from . import arms, layout_real2, parse
from .confusion import distance, skeleton

ANCHOR = 1.8          # line heights
MIN_SLOT = 0.05
MIN_COVER = 0.6
MARGIN = 0.10
TERMS = ('a', 'b', 'c')
READERS = ('win_x2', 'win_x3sharp', 'win_bin', 'rec_ppv4', 'rec_env5')   # roles, times and days
_HONORIFIC = re.compile(r'(?i)(?<![a-z])(dr|mr|ms|mrs|prof|engr)(?![a-z])')
_ROOM_WORD = re.compile(r'(?i)(lab|room|hall|auditorium|studio|theatre)')


def union(segments):
    return (min(s[0] for s in segments), min(s[1] for s in segments),
            max(s[2] for s in segments), max(s[3] for s in segments))


# ---------------------------------------------------------------- grid and lines

def header_top(boxes, height):
    """y of the first row holding at least three boxes of equal width (the slot header)."""
    for y in sorted({b[1] for b in boxes}):
        widths = [b[2] - b[0] for b in boxes if 0 <= b[1] - y < height * 0.02]
        middle = float(np.median(widths))
        if sum(abs(v - middle) < 0.1 * middle for v in widths) >= 3:
            return y
    return None


def grid(gray):
    """(header boxes, day boxes, event candidate boxes) or None."""
    h, w = gray.shape
    horiz, vert = layout_real2._ruling(gray)
    mask = cv2.dilate(((horiz | vert) * 255).astype(np.uint8), np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    tx, ty, tw, th = cv2.boundingRect(max(contours, key=lambda c: cv2.boundingRect(c)[2] * cv2.boundingRect(c)[3]))
    if tw < w * 0.5 or th < h * 0.4:
        return None
    free = np.zeros_like(mask)
    free[ty:ty + th, tx:tx + tw] = 255 - mask[ty:ty + th, tx:tx + tw]
    n, _, stats, _ = cv2.connectedComponentsWithStats(free, connectivity=4)
    boxes = [(int(x) + 1, int(y) + 1, int(x + bw) - 1, int(y + bh) - 1) for x, y, bw, bh, area in stats[1:n]
             if bw > w * 0.03 and bh > h * 0.018 and area > 0.6 * bw * bh]
    if len(boxes) < 12:
        return None
    top = header_top(boxes, h)
    if top is None:
        return None
    boxes = [b for b in boxes if b[1] - top > -h * 0.02]
    left = min(b[0] for b in boxes)
    header = sorted(b for b in boxes if b[1] - top < h * 0.02 and b[0] - left > w * 0.03)
    days = sorted((b for b in boxes if b[0] - left < w * 0.02 and b[1] - top > h * 0.03), key=lambda b: b[1])
    if len(header) < 3 or len(days) < 3:
        return None
    events = [b for b in boxes if b not in header and b not in days and b[1] > header[0][1] + h * 0.02
              and b[0] > days[0][0] + w * 0.02]
    return header, days, events


def split_tail(gray, seg, box):
    """A centred string after a word gap on the line of a left-anchored string is its own segment."""
    if seg[0] - box[0] >= ANCHOR * (seg[3] - seg[1]):
        return [seg]
    head = layout_real2._cut_centred_tail(gray, seg, box)
    if head == seg:
        return [seg]
    start = min(x0 for x0, _ in layout_real2._words(gray, seg) if x0 >= head[2])
    return [head, (start, seg[1], seg[2], seg[3])]


def ink_rows(gray, box, segments):
    """Every segment cut to its own ink rows (segments side by side share one text band)."""
    x0, y0, x1, y1 = box
    crop = gray[y0:y1, x0:x1]
    ink = crop < np.percentile(crop, 90) - 80
    out = []
    for a, b, c, d in segments:
        rows = np.flatnonzero(ink[b - y0:d - y0, a - x0:c - x0].any(axis=1))
        out.append((a, b + int(rows[0]), c, b + int(rows[-1]) + 1) if len(rows) else (a, b, c, d))
    return out


def blocks_of(gray, box):
    """Text of one cell as blocks of aligned, adjacent lines: [{'lines': [...], 'h': H, 'v': V}]."""
    bands = [ink_rows(gray, box, [s for seg in band for s in split_tail(gray, seg, box)])
             for band in layout_real2._text_segments(gray, box)]
    blocks = []
    for n, band in enumerate(bands):
        for seg in band:
            height = seg[3] - seg[1]
            home = None
            for block in blocks:
                last, band_of_last = block['lines'][-1], block['band']
                tol = 0.35 * height
                if (band_of_last == n or not -2 <= seg[1] - last[3] <= 0.9 * max(height, last[3] - last[1])
                        or not 0.65 <= height / max(1, last[3] - last[1]) <= 1.55):
                    continue
                left = abs(seg[0] - last[0]) <= tol
                centre = abs(seg[0] + seg[2] - last[0] - last[2]) <= 2 * tol
                right = abs(seg[2] - last[2]) <= tol
                if not (left or centre or right):
                    continue
                if left and not centre and any(s != seg and box[2] - s[2] < ANCHOR * height and s[0] > seg[2]
                                               for s in band):
                    # something is right-anchored on this line: a wrapped line only if its first word did not fit
                    x0, x1 = layout_real2._words(gray, seg)[0]
                    if last[2] + 0.28 * height + (x1 - x0) <= box[2] - 0.5 * (last[0] - box[0]):
                        continue
                home = block
                break
            if home is None:
                blocks.append({'lines': [seg], 'band': n})
            else:
                home['lines'].append(seg)
                home['band'] = n
    for block in blocks:
        del block['band']
    return blocks


def anchor(lines, box, unit):
    """(horizontal, vertical) alignment; unit = 75th percentile text line height of the whole image."""
    x0, y0, x1, y1 = union(lines)
    size = float(np.median([s[3] - s[1] for s in lines]))
    tau = ANCHOR * max(size, unit)
    left, right = x0 - box[0], box[2] - x1
    near_l, near_r = left < tau, right < tau
    centred = abs(left - right) < max(0.6 * size, 0.06 * (box[2] - box[0]))
    h = 'C'
    if near_l and near_r:
        h = '?'                      # fills the width: decided by its own alignment or by the batch
        if len(lines) > 1:
            spread = [max(v) - min(v) for v in ([s[0] for s in lines], [(s[0] + s[2]) / 2 for s in lines])]
            h = 'L' if spread[0] < spread[1] else 'C'
    elif near_l and not centred:
        h = 'L'
    elif near_r and not centred:
        h = 'R'
    top, bottom = y0 - box[1], box[3] - y1
    near_t, near_b = top < tau, bottom < tau
    v = 'M'
    if len(lines) > 1 and abs(top - bottom) < 0.5 * size:
        pass                          # several lines, evenly spaced: vertically centred even if they fill the cell
    elif near_t and near_b:
        v = 'M' if abs(top - bottom) < 0.5 * size else 'T' if top < bottom else 'B'
    elif near_t:
        v = 'T'
    elif near_b:
        v = 'B'
    return h, v


def day_lines(gray, box):
    """Horizontal day label: one line. Vertical (taller than wide) label: the line under both rotations."""
    bands = layout_real2._text_segments(gray, box)
    if not bands:
        return [None], None
    x0, y0, x1, y1 = union([s for b in bands for s in b])
    if y1 - y0 <= 1.5 * (x1 - x0):
        return [bands[0][0]], None
    crop = gray[box[1] + 3:box[3] - 3, box[0] + 3:box[2] - 3]
    lines, images = [], []
    for turn in (cv2.ROTATE_90_CLOCKWISE, cv2.ROTATE_90_COUNTERCLOCKWISE):
        image = cv2.rotate(crop, turn)
        found = layout_real2._text_segments(image, (0, 0, image.shape[1], image.shape[0]))
        lines.append(union(max(found, key=lambda b: union(b)[3] - union(b)[1])) if found else None)
        images.append(image)
    return lines, images


def analyse(gray):
    found = grid(gray)
    if found is None:
        return None
    header, days, candidates = found
    times, labels, events = [], [], []
    for i, box in enumerate(header):
        bands = layout_real2._text_segments(gray, box)
        times.append({'box': box, 'col': i, 'r0': 0, 'r1': 0, 'lines': [union(b) for b in bands] or [None]})
    for i, box in enumerate(days):
        lines, images = day_lines(gray, box)
        labels.append({'box': box, 'col': i, 'r0': 0, 'r1': 0, 'lines': lines, 'images': images})
    cell_blocks = [blocks_of(gray, box) for box in candidates]
    heights = [s[3] - s[1] for blocks in cell_blocks for b in blocks for s in b['lines']]
    unit = float(np.percentile(heights, 75)) if heights else 0.0       # as layout_real2: full-size lines
    for box, blocks in zip(candidates, cell_blocks):
        cy = (box[1] + box[3]) / 2
        row = [i for i, d in enumerate(days) if d[1] - 2 <= cy <= d[3] + 2]
        cols = [i for i, s in enumerate(header) if box[0] - 2 <= (s[0] + s[2]) / 2 <= box[2] + 2]
        if len(row) != 1 or not cols:
            continue
        if not blocks:
            continue
        day = days[row[0]]
        half = None
        if box[3] - box[1] < 0.75 * (day[3] - day[1]):
            half = f's{int(round(4 * (box[1] - day[1]) / max(1, day[3] - day[1])))}'
        lines, anchors = [], []
        for block in blocks:
            h, v = anchor(block['lines'], box, unit)
            lines += block['lines']
            anchors += [[h, v, len(anchors)]] * len(block['lines'])
        events.append({'box': box, 'col': row[0], 'r0': cols[0], 'r1': cols[-1] + 1, 'half': half,
                       'lines': lines, 'anchors': anchors, 'strict': True})
    return {'header': labels, 'times': times, 'events': events}


# ---------------------------------------------------------------- composing observations

def texts(cell, reader):
    kind, name = reader.split('_', 1)
    return cell['win'][name] if kind == 'win' else [x[0] for x in cell['rec'][name]]


def take(cell, groups):
    """Cell restricted to lines made of the given index groups (each group becomes one line)."""
    out = {k: v for k, v in cell.items() if k not in ('lines', 'win', 'rec', 'anchors', 'images', 'other')}
    out['lines'] = [union([cell['lines'][i] for i in g]) if g else None for g in groups]
    out['win'] = {v: [' '.join(lines[i] for i in g if lines[i]) for g in groups] for v, lines in cell['win'].items()}
    out['rec'] = {m: [[' '.join(lines[i][0] for i in g if lines[i][0]),
                       min((lines[i][1] for i in g), default=0.0),
                       float(np.mean([lines[i][2] for i in g])) if g else 0.0] for g in groups]
                  for m, lines in cell['rec'].items() if all(lines[i] is not None for g in groups for i in g)}
    return out


def time_cell(cell):
    """The single line or pair of adjacent lines that most readers parse as two times."""
    n = len(cell['lines']) if cell['lines'][0] is not None else 0
    combos = [[i] for i in range(n)] + [[i, i + 1] for i in range(n - 1)]
    if not combos:
        return take(cell, [[]])

    def value(combo):
        good = 0
        for r in READERS:
            t = parse.parse_times(' '.join(texts(cell, r)[i] for i in combo), 8)
            good += bool(t and t[0] < t[1])
        return good, -len(combo), combo[-1]
    return take(cell, [[i] for i in max(combos, key=value)])


def day_cells(cells):
    """For vertical labels the rotation under which more weekdays are read, chosen once per image."""
    vertical = [c for c in cells if len(c['lines']) == 2]
    turn = 0
    if vertical:
        hits = [sum(parse.parse_day(texts(c, r)[i]) is not None for c in vertical for r in READERS) for i in (0, 1)]
        turn = int(hits[1] > hits[0])
    return [take(c, [[turn] if len(c['lines']) == 2 else ([0] if c['lines'][0] else [])]) for c in cells]


def slots_of(cell, common):
    """{slot: [line indices]} of one event cell; an undecided width is resolved by the batch."""
    out = defaultdict(list)
    for i, (h, v, _) in enumerate(cell['anchors']):
        if h == '?':
            h = max('LCR', key=lambda x: (common[x + v], x == 'C'))
        out[h + v].append(i)
    return out


def cell_values(observations):
    """One record per event cell: position slots and the majority text in each."""
    common = Counter(h + v for o in observations for c in o['events'] for h, v, _ in c['anchors'] if h != '?')
    records = []
    weights = {r: 1.0 for r in READERS}
    for o in observations:
        for n, c in enumerate(o['events']):
            slots = slots_of(c, common)
            value = {}
            for slot, ids in slots.items():
                per = {r: ' '.join(texts(c, r)[i] for i in ids if texts(c, r)[i]).strip() for r in READERS}
                value[slot] = arms.vote(per, weights)
            records.append({'page': (o['inst'], o['page']), 'cond': o['condition'], 'col': c['col'], 'r0': c['r0'],
                            'r1': c['r1'], 'n': n, 'slots': slots, 'value': value})
    return records


def same(a, b):
    return a == b or distance(a, b) <= 0.15 * max(len(a), len(b), 1)


def exclusivity(records, course, others):
    """Share of cross-page co-occupancies of one venue/teacher string in which the course agrees."""
    good = total = 0
    for slot_set in others:
        groups = defaultdict(list)
        for r in records:
            text = skeleton(next((r['value'][s] for s in slot_set if r['value'].get(s)), ''))
            if text:
                groups[r['cond'], r['col'], text].append(r)
        for members in groups.values():
            for i, a in enumerate(members):
                for b in members[i + 1:]:
                    if a['page'] != b['page'] and a['r0'] < b['r1'] and b['r0'] < a['r1']:
                        total += 1
                        good += same(skeleton(a['value'].get(course, '')), skeleton(b['value'].get(course, '')))
    return good / total if total else 0.5


def coverage(records, slot_set):
    """Share of event cells that have text in one of the slots."""
    return sum(any(r['value'].get(s) for s in slot_set) for r in records) / max(1, len(records))


def dependency(records, course, venue, teacher):
    """course -> teacher holds inside a page better than course -> venue; a venue serves more courses.
    The evidence counts in proportion to the cells the teacher role covers (a rare slot proves little)."""
    if not teacher:
        return 0.5
    held = {}
    spread = {}
    for name, slot_set in (('teacher', teacher), ('venue', (venue,))):
        by_course, by_value = defaultdict(list), defaultdict(set)
        for r in records:
            c = skeleton(r['value'].get(course, ''))
            v = skeleton(next((r['value'][s] for s in slot_set if r['value'].get(s)), ''))
            if c and v:
                by_course[r['page'], r['cond'], c].append(v)
                by_value[r['cond'], v].add(c)
        repeated = [v for v in by_course.values() if len(v) >= 2]
        total = sum(map(len, repeated))
        held[name] = sum(Counter(v).most_common(1)[0][1] for v in repeated) / total if total else 0.5
        spread[name] = float(np.mean([len(v) for v in by_value.values()])) if by_value else 0.0
    first = 0.5 + (held['teacher'] - held['venue']) / 2
    second = spread['venue'] / (spread['venue'] + spread['teacher']) if spread['venue'] + spread['teacher'] else 0.5
    return 0.5 + ((first + second) / 2 - 0.5) * coverage(records, teacher)


def morphology(records, course, venue, teacher):
    rooms = [r['value'][venue] for r in records if r['value'].get(venue)]
    names = [r['value'][course] for r in records if r['value'].get(course)]
    people = [next((r['value'][s] for s in teacher if r['value'].get(s)), '') for r in records]
    people = [p for p in people if p]
    if not rooms or not names:
        return 0.0
    v = 0.5 * np.mean([len(x) <= 12 for x in rooms]) + 0.5 * np.mean(
        [bool(any(ch.isdigit() for ch in x) or _ROOM_WORD.search(x)) for x in rooms])
    t = np.mean([bool(_HONORIFIC.search(x)) for x in people]) * coverage(records, teacher) if people else 0.0
    per_page = Counter((r['page'], r['cond'], skeleton(r['value'][course])) for r in records if r['value'].get(course))
    repeated = sum(n for n in per_page.values() if n >= 2) / len(names)
    length = np.mean([len(x) for x in names])
    c = 0.5 * length / (length + np.mean([len(x) for x in rooms])) + 0.5 * repeated
    return float((v + t + c) / 3)


def assignments(records):
    """Every admissible slot -> role assignment with its three scores, plus the slot list."""
    count = Counter(s for r in records for s in r['value'] if r['value'][s])
    slots = [s for s, n in count.most_common(6) if n >= MIN_SLOT * len(records)]
    cover = [s for s in slots if count[s] >= MIN_COVER * len(records)]
    out = []
    memo = {}
    for course, venue in itertools.permutations(cover, 2):
        rest = [s for s in slots if s not in (course, venue)]
        for size in range(len(rest) + 1):
            for teacher in itertools.combinations(rest, size):
                others = [(venue,)] + ([teacher] if teacher else [])
                key = (course, tuple(others))
                if key not in memo:
                    memo[key] = exclusivity(records, course, others)
                out.append({'course': course, 'venue': venue, 'teacher': teacher, 'a': memo[key],
                            'b': dependency(records, course, venue, teacher),
                            'c': morphology(records, course, venue, teacher)})
    return out, {s: count[s] for s in slots}


def choose(table, terms=TERMS):
    """Best assignment under the given terms and its lead over the best one with another (course, venue)."""
    if not table:
        return None, 0.0
    total = lambda x: sum(x[t] for t in terms)
    best = max(table, key=total)
    rest = [total(x) for x in table if (x['course'], x['venue']) != (best['course'], best['venue'])]
    return best, total(best) - max(rest) if rest else float(len(terms))


def fragments(lines, course, venue, teacher):
    """[unclaimed lines (capped, /3), their share of the text width, 1 if a non-course line follows the course]."""
    loose = [i for i in range(len(lines)) if i not in course and i not in venue and i not in teacher]
    total = sum(b[2] - b[0] for b in lines) or 1
    tail = 0
    if course:
        x0, y0, x1, y1 = lines[max(course, key=lambda i: lines[i][3])]
        tail = int(any((y0 + y1) / 2 <= b[1] <= y1 + (y1 - y0) for i, b in enumerate(lines) if i not in course))
    return [min(len(loose), 3) / 3, sum(lines[i][2] - lines[i][0] for i in loose) / total, float(tail)]


def apply_roles(observations, records, best):
    """Observations with course lines, then the venue line, and the remaining text as 'other'."""
    out, it = [], iter(records)
    for o in observations:
        events = []
        for c in o['events']:
            r = next(it)
            if best is None:
                continue
            course, venue = r['slots'].get(best['course'], []), r['slots'].get(best['venue'], [])
            cell = take(c, ([[i] for i in course] or [[]]) + [venue])
            other = []
            for i, box in enumerate(c['lines']):
                if i in course or i in venue:
                    continue
                text = c['rec']['env5'][i][0]
                if text:
                    centred = abs((box[0] + box[2]) / 2 - (c['box'][0] + c['box'][2]) / 2) < 0.08 * (
                        c['box'][2] - c['box'][0])
                    other.append([text, bool(centred)])
            cell['other'] = other
            cell['frag'] = fragments(c['lines'], course, venue, {i for s in best['teacher'] for i in r['slots'].get(s, [])})
            events.append(cell)
        heights = [b[3] - b[1] for c in o['events'] for b in c['lines']]
        out.append({**{k: v for k, v in o.items() if k not in ('events', 'times', 'header')},
                    'text_height': float(np.median(heights)) if heights else 0.0,
                    'times': [time_cell(c) for c in o['times']], 'header': day_cells(o['header']), 'events': events})
    return out


def compose(raw, terms=TERMS, margin=MARGIN, read_server=None):
    """raw observations of one batch -> (observations, info). A lead below `margin` withholds the whole batch.
    read_server(raw, wanted) adds the slow server model's reading for the chosen lines only; wanted =
    [(observation index, event index, line index)]."""
    records = cell_values(raw)
    table, support = assignments(records)
    best, lead = choose(table, terms)
    withheld = best is None or lead < margin
    if best is not None and read_server is not None:
        it, wanted = iter(records), []
        for i, o in enumerate(raw):
            for n in range(len(o['events'])):
                r = next(it)
                wanted += [(i, n, line) for slot in (best['course'], best['venue']) for line in r['slots'].get(slot, [])]
        read_server(raw, wanted)
    out = apply_roles(raw, records, best)
    if withheld:
        for o in out:
            o['events'], o['layout_ok'] = [], False
    info = {'slots': support, 'cells': len(records), 'margin': lead, 'withheld': withheld,
            'roles': None if best is None else {k: best[k] for k in ('course', 'venue', 'teacher')},
            'terms': None if best is None else {t: best[t] for t in TERMS}}
    return out, info
