"""Round-2 (iteration 4) layout for the aSc-style timetable, image-only, used by every round-2 arm.

Differences from layout_real (kept for round 1):
- text left of the room on the room's baseline is a separate field (teacher), unless it can only be a
  wrapped course line (its first word would not have fitted on the previous course line);
- a course segment whose tail after a word gap is centred in the cell is cut there (centred teacher);
- short vertical rulings of quarter-height cells are kept (they must join horizontal rulings at both ends);
- 'half' tags the vertical slice of a split day row (parallel groups).
"""
import cv2
import numpy as np


def _ruling(gray):
    h, w = gray.shape
    dark = (gray < 232).astype(np.uint8)
    horiz = cv2.morphologyEx(dark, cv2.MORPH_OPEN, np.ones((1, max(25, w // 18)), np.uint8))
    vert = cv2.morphologyEx(dark, cv2.MORPH_OPEN, np.ones((max(21, h // 30), 1), np.uint8))
    short = cv2.morphologyEx(dark, cv2.MORPH_OPEN, np.ones((max(15, h // 60), 1), np.uint8))
    near = cv2.dilate(horiz, np.ones((7, 3), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(short, connectivity=8)
    for i in range(1, n):
        x, y, bw, bh, _ = stats[i]
        if bw <= 6 and near[y, x:x + bw].any() and near[y + bh - 1, x:x + bw].any():
            vert[labels == i] = 1
    return horiz, vert


def _segments_of_band(ink, a, b):
    """Split one text band at wide blank columns (teacher ... venue on the same baseline)."""
    cols = np.flatnonzero(ink[a:b].any(axis=0))
    if not len(cols):
        return []
    cuts = np.flatnonzero(np.diff(cols) > max(5, 1.3 * (b - a))) + 1
    return [(int(g[0]), int(g[-1]) + 1) for g in np.split(cols, cuts)]


def _text_segments(gray, box):
    """[(x0,y0,x1,y1)] grouped by text band, top to bottom."""
    x0, y0, x1, y1 = box
    crop = gray[y0:y1, x0:x1]
    if crop.size == 0:
        return []
    ink = crop < np.percentile(crop, 90) - 80
    rows = ink.sum(axis=1) >= 1
    idx = np.flatnonzero(rows)
    if not len(idx):
        return []
    bands = []
    for g in np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1):
        a, b = int(g[0]), int(g[-1]) + 1
        if b - a >= 5 and ink[a:b].sum() >= 8:
            bands.append([(x0 + s, y0 + a, x0 + e, y0 + b) for s, e in _segments_of_band(ink, a, b)])
    return [b for b in bands if b]


def _words(gray, seg):
    """Word boxes (x0, x1) of a text segment."""
    x0, y0, x1, y1 = seg
    crop = gray[y0:y1, x0:x1]
    cols = np.flatnonzero((crop < np.percentile(crop, 90) - 80).any(axis=0))
    if not len(cols):
        return [(x0, x1)]
    cuts = np.flatnonzero(np.diff(cols) > max(2, 0.18 * (y1 - y0))) + 1
    return [(x0 + int(g[0]), x0 + int(g[-1]) + 1) for g in np.split(cols, cuts)]


def _cut_centred_tail(gray, seg, box):
    """Drop a tail that starts after a word gap and is centred in the cell (a centred teacher name)."""
    words = _words(gray, seg)
    centre, tol = (box[0] + box[2]) / 2, max(2.0, 0.004 * (box[2] - box[0]) + 2)
    for i in range(1, len(words)):
        # the gap must be clearly wider than a word space, else ordinary words of a long line are cut
        if (words[i][0] - words[i - 1][1] >= 0.8 * (seg[3] - seg[1])
                and abs((words[i][0] + seg[2]) / 2 - centre) <= tol and seg[2] - words[i][0] > 2 * (seg[3] - seg[1])):
            return (seg[0], seg[1], words[i - 1][1], seg[3])
    return seg


def _course_and_venue(gray, bands, box, width, text_height):
    """Boxes of the course lines and of the venue (None when not found)."""
    tol = max(3, width // 450)
    last = bands[-1][-1]
    venue = last if box[2] - last[2] < width * 0.012 else None
    height = max(text_height, max(b[0][3] - b[0][1] for b in bands))
    first = bands[0][0]
    course = []
    if first[1] - box[1] < 1.6 * height and first[0] - box[0] < width * 0.02:
        course = [first]
        for band in bands[1:]:
            s = band[0]
            if s == venue or abs(s[0] - first[0]) > tol or s[1] - course[-1][3] > 0.9 * height:
                break
            if venue is not None and venue in band:
                word = _words(gray, s)[0]
                limit = box[2] - 0.5 * (first[0] - box[0])
                if course[-1][2] + 0.28 * height + (word[1] - word[0]) <= limit:
                    break  # it would have fitted on the line above: a separate field, not a wrapped course
            course.append(s)
    if venue in course:
        venue = None
    return [_cut_centred_tail(gray, c, box) for c in course], venue


def analyse(gray):
    h, w = gray.shape
    horiz, vert = _ruling(gray)
    mask = ((horiz | vert) * 255).astype(np.uint8)
    mask = cv2.dilate(mask, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    tx, ty, tw, th = cv2.boundingRect(max(contours, key=lambda c: cv2.boundingRect(c)[2] * cv2.boundingRect(c)[3]))
    if tw < w * 0.5 or th < h * 0.4:
        return None
    free = np.zeros_like(mask)
    free[ty:ty + th, tx:tx + tw] = 255 - mask[ty:ty + th, tx:tx + tw]
    n, _, stats, _ = cv2.connectedComponentsWithStats(free, connectivity=4)
    boxes = []
    for x, y, bw, bh, area in stats[1:n]:
        if bw > w * 0.03 and bh > h * 0.018 and area > 0.6 * bw * bh:
            boxes.append((int(x) + 1, int(y) + 1, int(x + bw) - 1, int(y + bh) - 1))
    if len(boxes) < 12:
        return None
    top = min(b[1] for b in boxes)
    left = min(b[0] for b in boxes)
    header = sorted([b for b in boxes if b[1] - top < h * 0.02 and b[0] - left > w * 0.03])
    days = sorted([b for b in boxes if b[0] - left < w * 0.02 and b[1] - top > h * 0.03], key=lambda b: b[1])
    if len(header) < 3 or len(days) < 3:
        return None

    def cell(box, **extra):
        bands = _text_segments(gray, box)
        return {'box': box, 'bands': bands, **extra}

    times, labels, events = [], [], []
    for i, box in enumerate(header):
        c = cell(box, col=i, r0=0, r1=0)
        c['lines'] = [(min(s[0] for s in c['bands'][-1]), c['bands'][-1][0][1],
                       max(s[2] for s in c['bands'][-1]), c['bands'][-1][0][3])] if c['bands'] else [None]
        times.append(c)
    for i, box in enumerate(days):
        c = cell(box, col=i, r0=0, r1=0)
        c['lines'] = [c['bands'][0][0]] if c['bands'] else [None]
        labels.append(c)
    for box in boxes:
        if box in header or box in days or box[1] <= header[0][1] + h * 0.02 or box[0] <= days[0][0] + w * 0.02:
            continue
        cy = (box[1] + box[3]) / 2
        row = [i for i, d in enumerate(days) if d[1] - 2 <= cy <= d[3] + 2]
        cols = [i for i, s in enumerate(header) if box[0] - 2 <= (s[0] + s[2]) / 2 <= box[2] + 2]
        if len(row) != 1 or not cols:
            continue
        c = cell(box, col=row[0], r0=cols[0], r1=cols[-1] + 1)
        if not c['bands']:
            continue
        c['day_box'] = days[row[0]]
        day = c.pop('day_box')
        c['half'] = None
        if box[3] - box[1] < 0.75 * (day[3] - day[1]):
            c['half'] = f"s{int(round(4 * (box[1] - day[1]) / max(1, day[3] - day[1])))}"
        events.append(c)
    heights = [b[0][3] - b[0][1] for c in events for b in c['bands']]
    text_height = float(np.percentile(heights, 75)) if heights else 0.0
    for c in events:
        course, venue = _course_and_venue(gray, c['bands'], c['box'], w, text_height)
        c['lines'] = (course or [None]) + [venue]
        c['strict'] = True
    for c in times + labels + events:
        del c['bands']
    # arms.py convention: 'times' index the slot axis, 'header' the weekday axis
    return {'header': labels, 'times': times, 'events': events}
