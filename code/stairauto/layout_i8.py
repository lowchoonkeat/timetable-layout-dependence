"""Round-8 grid (image-only): box sizes tied to the text size, the header row identified as the topmost regular row
of labelled cells that has the day rows below it. No page-width minimum, so narrow half-hour columns survive."""
import cv2
import numpy as np

from . import layout_real2


def text_unit(gray):
    """75th percentile height of the small dark components of the page (the character height)."""
    n, _, stats, _ = cv2.connectedComponentsWithStats((gray < 140).astype(np.uint8), connectivity=8)
    w, h, area = stats[1:n, 2], stats[1:n, 3], stats[1:n, 4]
    keep = (area >= 6) & (h >= 4) & (h <= 0.05 * gray.shape[0]) & (w <= 3 * h)
    return float(np.percentile(h[keep], 75)) if keep.any() else 10.0


def labelled(gray, box, unit):
    """The cell holds something like lettering."""
    x0, y0, x1, y1 = box
    crop = gray[y0 + 2:y1 - 2, x0 + 2:x1 - 2]
    if crop.size == 0:
        return False
    return int((crop < np.percentile(crop, 90) - 80).sum()) >= max(8, unit)


def grid(gray):
    """(header boxes, day boxes, event candidate boxes) or None."""
    h, w = gray.shape
    unit = text_unit(gray)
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
             if bw > 1.2 * unit and bh > 1.2 * unit and area > 0.6 * bw * bh]
    if len(boxes) < 12:
        return None
    inked = {b: labelled(gray, b, unit) for b in boxes}
    for top in sorted({b[1] for b in boxes}):
        row = [b for b in boxes if 0 <= b[1] - top < 0.8 * unit]
        marked = [b for b in row if inked[b]]
        if len(marked) < 3:
            continue
        middle = float(np.median([b[2] - b[0] for b in marked]))
        regular = [b for b in row if abs(b[2] - b[0] - middle) < 0.15 * middle]
        good = [b for b in regular if inked[b]]
        if len(good) < 3 or len(good) < 0.6 * len(regular):
            continue
        below = [b for b in boxes if b[1] - top > -h * 0.02]
        left = min(b[0] for b in below)
        header = sorted(b for b in below if 0 <= b[1] - top < 0.8 * unit and b[0] - left > max(unit, w * 0.02))
        if len(header) < 3:
            continue
        bottom = float(np.median([b[3] for b in header]))
        days = sorted((b for b in below if b[0] - left < w * 0.02 and b[1] > bottom - unit), key=lambda b: b[1])
        if days:          # one column: a wide strip under the table (footer) is not a day cell
            wide = float(np.median([b[2] - b[0] for b in days]))
            days = [b for b in days if abs(b[2] - b[0] - wide) < 0.2 * wide]
        if len(days) < 3:
            continue
        events = [b for b in below if b not in header and b not in days and b[1] > bottom - unit
                  and b[0] > days[0][0] + max(unit, w * 0.02)]
        return header, days, events
    return None
