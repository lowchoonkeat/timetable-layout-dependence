"""Layout adapter for the DSU exports: it only locates fields (image-only; written on CS pages 0 and 10).

Cell: room top left, course centred (possibly several lines), teacher bottom right. Slot header: number, start time,
end time (the last two lines are used). Day names are vertical; their cell is cropped and rotated before reading.
Ruling detection and text segmentation are those of layout_real2.
"""
import cv2
import numpy as np

from . import layout_real2

ROTATION = cv2.ROTATE_90_CLOCKWISE     # day names read bottom to top


def union(segments):
    return (min(s[0] for s in segments), min(s[1] for s in segments),
            max(s[2] for s in segments), max(s[3] for s in segments))


def fields(bands, box, width, height):
    """bands: text segments per line, top to bottom. -> (course line boxes, room box or None)."""
    near_x, near_y = 0.022 * width, 0.022 * height
    segments = [s for band in bands for s in band]
    room = next((s for s in segments if s[1] - box[1] < near_y and s[0] - box[0] < near_x), None)
    course = []
    for band in bands:
        rest = [s for s in band if s != room
                and not (box[3] - s[3] < near_y and box[2] - s[2] < near_x)]       # bottom right: teacher
        if rest:
            line = union(rest)
            if abs((line[0] + line[2]) / 2 - (box[0] + box[2]) / 2) < max(0.012 * width, 0.03 * (box[2] - box[0])):
                course.append(line)
    return course, room


def header_top(boxes, height):
    """y of the first row holding at least three boxes of equal width (the slot header)."""
    for y in sorted({b[1] for b in boxes}):
        widths = [b[2] - b[0] for b in boxes if 0 <= b[1] - y < height * 0.02]
        middle = float(np.median(widths))
        if sum(abs(v - middle) < 0.1 * middle for v in widths) >= 3:
            return y
    return None


def rotated_day(gray, box):
    """(rotated crop of a day cell, text line box inside it or None)."""
    x0, y0, x1, y1 = box
    crop = cv2.rotate(gray[y0 + 3:y1 - 3, x0 + 3:x1 - 3], ROTATION)
    bands = layout_real2._text_segments(crop, (0, 0, crop.shape[1], crop.shape[0]))
    if not bands:
        return crop, None
    main = max(bands, key=lambda b: union(b)[3] - union(b)[1])
    return crop, union(main)


def analyse(gray):
    h, w = gray.shape
    horiz, vert = layout_real2._ruling(gray)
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
    top = header_top(boxes, h)
    if top is None:
        return None
    boxes = [b for b in boxes if b[1] - top > -h * 0.02]      # text above the table can look like ruling when blurred
    left = min(b[0] for b in boxes)
    header = sorted(b for b in boxes if b[1] - top < h * 0.02 and b[0] - left > w * 0.03)
    days = sorted((b for b in boxes if b[0] - left < w * 0.02 and b[1] - top > h * 0.03), key=lambda b: b[1])
    if len(header) < 3 or len(days) < 3:
        return None
    times, labels, events = [], [], []
    for i, box in enumerate(header):
        bands = layout_real2._text_segments(gray, box)
        times.append({'box': box, 'col': i, 'r0': 0, 'r1': 0, 'lines': [union(b) for b in bands[-2:]] or [None]})
    for i, box in enumerate(days):
        labels.append({'box': box, 'col': i, 'r0': 0, 'r1': 0, 'lines': [None], 'rotate': True})
    for box in boxes:
        if box in header or box in days or box[1] <= header[0][1] + h * 0.02 or box[0] <= days[0][0] + w * 0.02:
            continue
        cy = (box[1] + box[3]) / 2
        row = [i for i, d in enumerate(days) if d[1] - 2 <= cy <= d[3] + 2]
        cols = [i for i, s in enumerate(header) if box[0] - 2 <= (s[0] + s[2]) / 2 <= box[2] + 2]
        if len(row) != 1 or not cols:
            continue
        bands = layout_real2._text_segments(gray, box)
        if not bands:
            continue
        course, room = fields(bands, box, w, h)
        day = days[row[0]]
        half = None
        if box[3] - box[1] < 0.75 * (day[3] - day[1]):
            half = f's{int(round(4 * (box[1] - day[1]) / max(1, day[3] - day[1])))}'
        events.append({'box': box, 'col': row[0], 'r0': cols[0], 'r1': cols[-1] + 1, 'half': half,
                       'lines': (course or [None]) + [room], 'strict': True})
    # arms.py convention: 'times' index the slot axis, 'header' the weekday axis
    return {'header': labels, 'times': times, 'events': events}
