"""Synthetic re-renderings of development pages for the wide-input adapter (evaluation side: draws from references).

A page's events are put on whole-hour slots (the order of the boundaries is kept, the clock times are not) and drawn
as a ruled grid in one of the layouts below. course at the top of a cell, venue at the bottom."""
from PIL import Image, ImageDraw, ImageFont

from . import parse

VARIANTS = ('plain', 'transposed', 'start', 'bare_range', 'bare', 'transposed_start')
DAYS = ('Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday')
MAX_SLOTS = 10
FIRST = 8 * 60
SIZE = (2339, 1654)


def place(events):
    """-> (number of days, number of slots, [(day 0.., r0, r1, course, venue)]) without overlapping events."""
    bounds = sorted({e[f] for e in events for f in ('start', 'end')})
    taken, out = set(), []
    for e in sorted(events, key=lambda e: (e['weekday'], e['start'], e['course'])):
        r0, r1, day = bounds.index(e['start']), bounds.index(e['end']), e['weekday'] - 1
        cells = {(day, r) for r in range(r0, r1)}
        if r1 > MAX_SLOTS or not cells or cells & taken:
            continue
        taken |= cells
        out.append((day, r0, r1, e['course'], e['venue']))
    slots = max([x[2] for x in out], default=0)
    return max([5, *(x[0] + 1 for x in out)]), max(5, slots), out


def truth_of(placed):
    return [{'course': c, 'venue': v, 'weekday': d + 1, 'start': parse.hhmm(FIRST + 60 * r0),
             'end': parse.hhmm(FIRST + 60 * r1)} for d, r0, r1, c, v in placed]


def label(variant, slot):
    hour = 8 + slot
    short = hour if hour <= 12 else hour - 12
    if variant in ('start', 'transposed_start'):
        return f'{hour:02d}:00'
    if variant == 'bare_range':
        return f'{short}-{short % 12 + 1}'
    if variant == 'bare':
        return f'{short}'
    return f'{hour:02d}:00 - {hour + 1:02d}:00'


def _font(size):
    return ImageFont.truetype('arial.ttf', size)


def _wrap(draw, text, font, width):
    lines, current = [], ''
    for word in text.split():
        trial = f'{current} {word}'.strip()
        if current and draw.textlength(trial, font=font) > width:
            lines.append(current)
            current = word
        else:
            current = trial
    return lines + [current]


def _centre(draw, box, text, font, at):
    x0, y0, x1, y1 = box
    lines = _wrap(draw, text, font, x1 - x0 - 16)
    step = int(font.size * 1.2)
    top = {'top': y0 + 10, 'middle': (y0 + y1 - step * len(lines)) // 2, 'bottom': y1 - 10 - step * len(lines)}[at]
    for n, line in enumerate(lines):
        draw.text(((x0 + x1 - draw.textlength(line, font=font)) / 2, top + n * step), line, font=font, fill=0)


def render(events, variant, path):
    """Draws the page and returns its reference events."""
    days, slots, placed = place(events)
    flip = variant.startswith('transposed')
    cols, rows = (days, slots) if flip else (slots, days)
    img = Image.new('L', SIZE, 255)
    draw = ImageDraw.Draw(img)
    x0, y0, head_w, head_h = 90, 140, 200, 90
    w, h = (SIZE[0] - 2 * x0 - head_w) // cols, min(260, (SIZE[1] - y0 - 100 - head_h) // rows)
    xs = [x0, *(x0 + head_w + i * w for i in range(cols + 1))]
    ys = [y0, *(y0 + head_h + i * h for i in range(rows + 1))]
    draw.text((x0, 60), 'Class timetable', font=_font(34), fill=0)
    line = lambda box: draw.rectangle(box, outline=0, width=3)
    for i in range(cols):
        box = (xs[i + 1], ys[0], xs[i + 2], ys[1])
        line(box)
        _centre(draw, box, DAYS[i] if flip else label(variant, i), _font(26), 'middle')
    for i in range(rows):
        box = (xs[0], ys[i + 1], xs[1], ys[i + 2])
        line(box)
        _centre(draw, box, label(variant, i) if flip else DAYS[i], _font(26), 'middle')
    line((xs[0], ys[0], xs[1], ys[1]))
    used = set()
    for day, r0, r1, course, venue in placed:
        box = (xs[day + 1], ys[r0 + 1], xs[day + 2], ys[r1 + 1]) if flip else (
            xs[r0 + 1], ys[day + 1], xs[r1 + 1], ys[day + 2])
        line(box)
        _centre(draw, box, course, _font(24), 'top')
        _centre(draw, box, venue, _font(24), 'bottom')
        used |= {(day, r) for r in range(r0, r1)}
    for day in range(days):
        for r in range(slots):
            if (day, r) not in used:
                line((xs[day + 1], ys[r + 1], xs[day + 2], ys[r + 2]) if flip else
                     (xs[r + 1], ys[day + 1], xs[r + 2], ys[day + 2]))
    img.convert('RGB').save(path)
    return truth_of(placed)
