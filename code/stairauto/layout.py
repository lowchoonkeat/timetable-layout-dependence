"""Image-only grid detection and text-line segmentation (no generator geometry is used)."""
import cv2
import numpy as np


def _groups(mask_1d):
    idx = np.flatnonzero(mask_1d)
    if not len(idx):
        return []
    cuts = np.flatnonzero(np.diff(idx) > 1) + 1
    return [(int(g[0]), int(g[-1])) for g in np.split(idx, cuts)]


def read_gray(path):
    return cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_GRAYSCALE)


def line_bands(gray, box):
    """Text line boxes (x0,y0,x1,y1) inside a cell, by horizontal ink projection."""
    x0, y0, x1, y1 = box
    crop = gray[y0:y1, x0:x1]
    if crop.size == 0:
        return []
    background = np.percentile(crop, 80)
    ink = crop < background - 70
    rows = ink.sum(axis=1) >= 1
    out = []
    for a, b in _groups(rows):
        if b - a + 1 < 5:
            continue
        cols = np.flatnonzero(ink[a:b + 1].any(axis=0))
        if ink[a:b + 1].sum() < 8:
            continue
        out.append((x0 + int(cols[0]), y0 + a, x0 + int(cols[-1]) + 1, y0 + b + 1))
    return out


def analyse(gray):
    """Return {'header':[cell], 'times':[cell], 'events':[cell]}; cell has box, lines, col, r0, r1."""
    h, w = gray.shape
    dark = (gray < 185).astype(np.uint8)
    horiz = cv2.morphologyEx(dark, cv2.MORPH_OPEN, np.ones((1, max(25, w // 30)), np.uint8))
    vert = cv2.morphologyEx(dark, cv2.MORPH_OPEN, np.ones((max(25, h // 8), 1), np.uint8))
    xs_groups = _groups(vert.sum(axis=0) > 0.6 * vert.sum(axis=0).max()) if vert.any() else []
    if len(xs_groups) < 3:
        return None
    left, right = xs_groups[0][0], xs_groups[-1][1]
    full = _groups(horiz[:, left:right].mean(axis=1) > 0.15)
    if len(full) < 3:
        return None
    table_top, table_bottom = full[0], full[-1]

    def column_lines(a, b):
        cover = horiz[:, a:b].mean(axis=1) > 0.85
        return [g for g in _groups(cover) if g[0] >= table_top[0] - 2 and g[1] <= table_bottom[1] + 2]

    columns = [(xs_groups[i][1] + 1, xs_groups[i + 1][0]) for i in range(len(xs_groups) - 1)]
    time_lines = column_lines(*columns[0])
    if len(time_lines) < 3:
        return None
    header_bottom = time_lines[1]
    row_edges = [(a + b) / 2 for a, b in time_lines[1:]]

    def cell(col, a, b):
        xa, xb = columns[col]
        inset = 2
        box = (xa + inset, a[1] + 1 + inset, xb - inset, b[0] - inset)
        if box[3] <= box[1] or box[2] <= box[0]:
            return None
        r0 = int(np.argmin([abs((a[0] + a[1]) / 2 - e) for e in row_edges]))
        r1 = int(np.argmin([abs((b[0] + b[1]) / 2 - e) for e in row_edges]))
        return {'col': col - 1, 'r0': r0, 'r1': r1, 'box': box, 'lines': line_bands(gray, box)}

    header = [cell(c, table_top, header_bottom) for c in range(1, len(columns))]
    times = [cell(0, time_lines[i], time_lines[i + 1]) for i in range(1, len(time_lines) - 1)]
    events = []
    for c in range(1, len(columns)):
        lines = column_lines(*columns[c])
        lines = [g for g in lines if g[0] >= header_bottom[0] - 2]
        for a, b in zip(lines, lines[1:]):
            item = cell(c, a, b)
            if item and item['lines'] and item['r1'] > item['r0']:
                events.append(item)
    if any(x is None for x in header + times):
        return None
    return {'header': header, 'times': times, 'events': events}
