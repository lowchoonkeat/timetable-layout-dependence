"""Evaluation side only (round 10): grid walk shared by the two CELCAT readers (ref_r10_excelsior, ref_r10_tut).
Transposed grids: weekdays along the top, time rows down the left, one box per event (coloured rectangle)."""
import re

from . import ref_r10_common as c
from . import realtruth

SLACK = 5.0      # points: a box edge is "on" a row line


def grid(page, lines):
    """-> (day columns [(x0, x1, weekday)], rows [(y0, y1, [clock labels])], event boxes, shaded title bars)"""
    drawings = page.get_drawings()
    horiz, vert = [], []
    for d in drawings:
        if d['type'] == 's' and (d.get('width') or 0) < 1.25:
            for it in d['items']:
                if it[0] == 'l':
                    a, b = it[1], it[2]
                    if abs(a.y - b.y) < 0.5:
                        horiz.append((a.y, min(a.x, b.x), max(a.x, b.x)))
                    elif abs(a.x - b.x) < 0.5:
                        vert.append((a.x, min(a.y, b.y), max(a.y, b.y)))
    boxes = [d['rect'] for d in drawings if d['type'] == 's' and 1.3 < (d.get('width') or 0) < 1.8
             and d['rect'].width > 20 and d['rect'].height > 8]
    bars = [d['rect'] for d in drawings if d['type'] in ('f', 'fs') and d.get('fill')
            and all(0.9 < v < 0.98 for v in d['fill'])]
    heads = [(l, c.day_of(l['text'])) for l in lines if c.day_of(l['text'])]
    cols = []
    for l, day in heads:
        x, y = (l['box'][0] + l['box'][2]) / 2, (l['box'][1] + l['box'][3]) / 2
        xs = sorted(v for v, a, b in vert if a - 2 <= y <= b + 2)
        left = [v for v in xs if v < x]
        right = [v for v in xs if v > x]
        if left and right:
            cols.append((left[-1], right[0], day))
    cols.sort()
    if not cols:
        return [], [], boxes, bars
    first_x = cols[0][0]
    head_y = max(l['box'][3] for l, _ in heads)
    ys = realtruth._cluster([y for y, a, b in horiz if a < first_x - 5 and y > head_y - 1], 1.0)
    rows = []
    for y0, y1 in zip(ys, ys[1:]):
        got = sorted((l for l in lines if (l['box'][2]) <= first_x + 2 and y0 - 1 <= (l['box'][1] + l['box'][3]) / 2 <= y1 + 1
                      and c.CLOCK.fullmatch(c.tidy(l['text']))), key=lambda l: l['box'][1])
        rows.append((y0, y1, [c.minutes(c.CLOCK.fullmatch(c.tidy(l['text']))) for l in got]))
    return cols, rows, boxes, bars


def column(cols, box):
    x = (box.x0 + box.x1) / 2
    got = [d for a, b, d in cols if a - 1 <= x <= b + 1]
    return got[0] if len(got) == 1 else None
