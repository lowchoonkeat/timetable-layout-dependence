"""Remove solid non-text fill inside event cells before text lines are segmented and read (iteration 7, image-only).

A fill is a region much thicker than a text stroke (morphological opening scaled by the page's own character
height). Its pixels are divided by the fill's brightness (max of R, G, B), so dark text printed over a coloured
fill stays dark and the fill itself turns white. Cells are then cut from a copy without ruling lines, keeping the
ink components whose centre lies inside the cell, so that glyphs touching or crossing the border are not cut.
No school, colour, corner position or page size is used.
"""
import cv2
import numpy as np

from . import layout, layout_real2

FILL_BELOW = 215     # min(R,G,B) under this: coloured, shaded or dark pixel
BLACK = 16           # pure black (e.g. something covering the page) is left alone, so that the check sees it


def read_rgb(path):
    return cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)


def char_height(value, boxes):
    """75th percentile height of the small dark components inside the candidate cells (pixels)."""
    heights = []
    for x0, y0, x1, y1 in boxes:
        crop = (value[y0:y1, x0:x1] < 110).astype(np.uint8)
        if crop.size == 0:
            continue
        n, _, stats, _ = cv2.connectedComponentsWithStats(crop, connectivity=8)
        for _, _, w, h, area in stats[1:n]:
            if area >= 6 and 3 <= h <= 0.3 * (y1 - y0) + 6 and w <= 3 * h:
                heights.append(int(h))
    return float(np.percentile(heights, 75)) if heights else 10.0


def kernel(unit):
    return max(5, int(round(0.8 * unit))) | 1     # thicker than any stroke


def unfill(rgb, gray, unit):
    """One cell crop -> (grey crop with solid fills removed, share of pixels that were fill)."""
    k = kernel(unit)
    low = rgb.min(axis=2)
    value = rgb.max(axis=2).astype(np.float32)
    solid = cv2.morphologyEx((low < FILL_BELOW).astype(np.uint8), cv2.MORPH_OPEN, np.ones((k, k), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(solid, connectivity=8)
    out, removed = gray.copy(), np.zeros(gray.shape, bool)
    fringe = np.zeros(gray.shape, bool)
    for i in range(1, n):
        _, _, w, h, area = stats[i]
        if w < unit or h < unit or area < unit * unit:
            continue
        part = labels == i
        # the fill is the commonest colour of the region; it must cover a whole patch of one colour, which
        # blurred lettering that merged into a blob does not (lettering printed over a fill is left out)
        pixels = rgb[part]
        bucket = (pixels // 24).astype(np.int32) @ np.array([121, 11, 1])
        colour = np.median(pixels[bucket == np.bincount(bucket).argmax()], axis=0)
        level = float(colour.max())
        if level < BLACK:
            continue
        flat = part & (np.abs(rgb.astype(np.float32) - colour).max(axis=2) <= 24)
        flat = cv2.morphologyEx(flat.astype(np.uint8), cv2.MORPH_OPEN, np.ones((k, k), np.uint8))
        m, patches, info, _ = cv2.connectedComponentsWithStats(flat, connectivity=8)
        if m < 2:
            continue
        j = 1 + int(info[1:, cv2.CC_STAT_AREA].argmax())
        x, y, w, h, area = info[j]
        if w < unit or h < unit or area < unit * unit:
            continue
        if min(x, y, gray.shape[1] - x - w, gray.shape[0] - y - h) > 5:
            continue     # backgrounds and corner marks reach the edge of their cell; blurred lettering does not
        part = patches == j
        # grow over the thin tips of the region: pixels of its own colour near it
        near = cv2.dilate(part.astype(np.uint8), np.ones((2 * k + 1, 2 * k + 1), np.uint8)) > 0
        same = np.abs(rgb.astype(np.float32) - colour).sum(axis=2) < 90
        region = part | (near & same)
        coloured = level - colour.min() > 40
        if not coloured:     # soft edges (anti-aliasing, blur) of a grey fill: a mixture of its colour and white
            span = float(255 - colour.min())
            alpha = (255.0 - low) / max(span, 1.0)
            mixed = np.abs(rgb.astype(np.float32) - (255 - alpha[..., None] * (255 - colour))).max(axis=2) < 28
            close = cv2.dilate(region.astype(np.uint8), np.ones((11, 11), np.uint8)) > 0
            fringe |= close & mixed & (alpha < 1.1)
        region = cv2.dilate(region.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        if level < 140 and area >= 0.75 * w * h:  # a filled block, dark, with lighter lettering: invert, so that the lettering becomes dark
            contours, _ = cv2.findContours(part.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            inner = cv2.drawContours(np.zeros(gray.shape, np.uint8), contours, -1, 1, -1) > 0
            core = cv2.erode(inner.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0     # not the soft edge
            light = core & (value > level + 80)
            if light.sum() > 0.02 * core.sum():
                ring = region & ~core
                out[ring] = np.clip(value[ring] * 255 / level, 0, 255).astype(np.uint8)
                out[core] = np.clip(255 - (value[core] - level) * 255 / (255 - level), 0, 255).astype(np.uint8)
                removed |= region | core
                continue
        if coloured:    # read the brightest channel: the fill and its soft edge turn white, black lettering stays
            zone = cv2.dilate(region.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
            out[zone] = np.clip(value[zone] * 255 / level, 0, 255).astype(np.uint8)
        else:
            lift = region & (value >= 0.6 * level)  # much darker pixels (lettering, ruling lines) stay as they are
            out[lift] = np.clip(value[lift] * 255 / level, 0, 255).astype(np.uint8)
        removed |= region
    out[fringe] = 255
    if removed.any():    # dots left along the edge of a removed fill
        n, labels, stats, _ = cv2.connectedComponentsWithStats((out < 150).astype(np.uint8), connectivity=8)
        edge = cv2.dilate(removed.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
        touching = np.unique(labels[edge])
        dots = [i for i in touching if i and stats[i][cv2.CC_STAT_AREA] <= 5]
        out[np.isin(labels, dots)] = 255
    return out, float(removed.mean())


def page(rgb, gray, boxes, cells):
    """boxes: every ruled box to clean; cells: the candidate event cells, which give the character height.
    -> (cleaned page, character height)."""
    unit = char_height(rgb.max(axis=2), cells)
    out = gray.copy()
    for x0, y0, x1, y1 in boxes:    # a fill may run up to the ruling line, a pixel or two beyond the box
        x0, y0 = max(0, x0 - 2), max(0, y0 - 1)
        x1, y1 = min(gray.shape[1], x1 + 1), min(gray.shape[0], y1 + 1)
        out[y0:y1, x0:x1] = unfill(rgb[y0:y1, x0:x1], gray[y0:y1, x0:x1], unit)[0]
    return out, unit


def unruled(clean, boxes):
    """The page without its ruling lines (for cutting glyphs out, not for finding the grid). Lines are removed
    only between the ruled boxes and one pixel inside them: a row of blurred lettering also looks like a long
    line, and must not be removed."""
    horiz, vert = layout_real2._ruling(clean)
    lines = cv2.dilate(((horiz | vert) > 0).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    for x0, y0, x1, y1 in boxes:
        lines[y0:y1, max(0, x0 - 1):x1 + 2] = False      # lettering may run up to the line itself
    out = clean.copy()
    out[lines] = 255
    return out


def is_rule(stat, unit):
    """What is left of a ruling line or a fill edge: long and very thin, or long and almost empty (a corner)."""
    w, h, area = stat[cv2.CC_STAT_WIDTH], stat[cv2.CC_STAT_HEIGHT], stat[cv2.CC_STAT_AREA]
    return max(w, h) > 2.5 * unit and (min(w, h) <= 0.35 * unit or area < 0.12 * w * h)


def cell_canvas(bare, box, unit):
    """(canvas, origin x, origin y, box grown to the cell's own ink) - everything else on the canvas is white."""
    h, w = bare.shape
    x0, y0, x1, y1 = box
    mx, my = int(3 * unit), int(unit) + 2
    ox, oy, ex, ey = max(0, x0 - mx), max(0, y0 - my), min(w, x1 + mx), min(h, y1 + my)
    crop = bare[oy:ey, ox:ex]
    background = np.percentile(bare[y0:y1, x0:x1], 90)
    ink = (crop < background - 60).astype(np.uint8)
    n, labels, stats, centres = cv2.connectedComponentsWithStats(ink, connectivity=8)
    keep = [i for i in range(1, n)
            if x0 - 4 <= centres[i][0] + ox <= x1 + 4 and y0 - 1 <= centres[i][1] + oy <= y1 + 1
            and stats[i][cv2.CC_STAT_AREA] >= 2]
    remnant = [i for i in keep if is_rule(stats[i], unit)]
    keep = [i for i in keep if i not in remnant]
    mine = np.isin(labels, keep)
    other = (labels > 0) & ~mine        # neighbouring cells and ruling remnants: erase, keep everything else
    erase = (cv2.dilate(other.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0) & ~(
        cv2.dilate(mine.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0)
    canvas = np.where(erase, 255, crop).astype(np.uint8)
    grown = list(box)
    for i in keep:
        sx, sy, sw, sh = stats[i][:4]
        grown = [min(grown[0], int(sx) + ox), min(grown[1], int(sy) + oy),
                 max(grown[2], int(sx + sw) + ox), max(grown[3], int(sy + sh) + oy)]
    return canvas, ox, oy, tuple(grown)


def solid_share(canvas, line, unit):
    """Share of a line box still covered by solid (non-stroke) ink after cleaning."""
    x0, y0, x1, y1 = line
    crop = (canvas[y0:y1, x0:x1] < 150).astype(np.uint8)
    if crop.size == 0:
        return 0.0
    k = kernel(unit)
    return float(cv2.morphologyEx(crop, cv2.MORPH_OPEN, np.ones((k, k), np.uint8)).mean())
