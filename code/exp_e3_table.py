"""E3a: one generic, deterministic conversion of an OTSL table (TRivia-3B output) into timetable events.
No school-specific hint or rule. Not a frozen source. (New file; stairauto/vlm_events.py is unchanged.)

Rules, for any school:
- merged cells: <lcel> continues the cell to the left, <ucel> the cell above, <xcel> both;
- the time axis is the row or the column with the most cells that hold a printed time; a table with the times down the
  side and the weekdays along the top is transposed first;
- a label with two times is a slot; a label with one time starts a slot that ends where the next slot starts (the last
  one takes the length of the one before it);
- the weekday of a row is the weekday printed in its label cells; a row without one keeps the weekday above;
- an event takes the start of the first and the end of the last time column its cell spans; a time range printed
  inside the cell replaces them;
- cell text: the room is the last line that looks like a room, else the last line; a line that starts with a personal
  title is a teacher line.
`teacher_line` says what to do with a line without a title between course and room (chosen on development pages):
True = the line just before the room is a teacher when the cell has three or more lines; False = it belongs to the
course.
"""
import re

from stairauto import parse

TOKEN = re.compile(r'<(fcel|ecel|lcel|ucel|xcel|nl)>')
CLOCK = re.compile(r'(?<!\d)([01]?\d|2[0-3])[:.]([0-5]\d)(?!\d)\s*([AaPp]\.?\s?[Mm]\.?)?')
RANGE = re.compile(r'(?<!\d)(\d{1,2}[:.]\d{2}\s*(?:[AaPp]\.?[Mm]\.?)?)\s*(?:-|\u2013|\u2014|~|to)\s*'
                   r'(\d{1,2}[:.]\d{2}\s*(?:[AaPp]\.?[Mm]\.?)?)')
TITLE = re.compile(r'^(dr|prof|mr|ms|mrs|miss|sir|madam|engr|ir|assoc|asst|lecturer|vf)(?![a-z])\.?', re.I)
ROOM = re.compile(r'^(?:(?:room|rm|venue)\s*[:\-]?\s*)?[A-Z]{0,5}[- ]?\d{1,4}[A-Z]?(?:\s*\([^)]*\))?$', re.I)
ROOM_WORD = re.compile(r'\b(lab|room|hall|auditorium|theatre|block|LT|LH|DK)\b', re.I)
LEADING = re.compile(r'^([A-Z]{1,4}-?\d{2,4}[A-Z]?)\s+(?:[A-Z][A-Za-z.]*)(?:\s+[A-Z][A-Za-z.]*)*$')
TAIL = re.compile(r'\s((?:[A-Z]{1,4}-?\d{1,4}[A-Z]?))$')


def table_of(text):
    """rows of (tag, text) from OTSL."""
    parts = TOKEN.split(text.split('<|im_end|>')[0])
    rows, row = [], []
    for tag, body in zip(parts[1::2], parts[2::2]):
        if tag == 'nl':
            rows.append(row)
            row = []
        else:
            row.append((tag, body.strip()))
    return rows + ([row] if row else [])


def spans(rows):
    """[(row0, col0, row1, col1, text)] of the filled cells."""
    width = max((len(r) for r in rows), default=0)
    owner, boxes, words = {}, [], []
    for i, row in enumerate(rows):
        for j in range(width):
            tag, body = row[j] if j < len(row) else ('ecel', '')
            src = None
            if tag in ('lcel', 'xcel'):
                src = owner.get((i, j - 1))
            if src is None and tag in ('ucel', 'xcel'):
                src = owner.get((i - 1, j))
            if src is None:
                src = len(boxes)
                boxes.append([i, j, i, j])
                words.append(body)
            else:
                b = boxes[src]
                b[2], b[3] = max(b[2], i), max(b[3], j)
                if body:
                    words[src] = (words[src] + '\n' + body).strip()
            owner[i, j] = src
    return [(*b, w) for b, w in zip(boxes, words)]


def times_in(text):
    """[minutes] of the clock times printed in a label (1-7 o'clock without am/pm is afternoon)."""
    out = []
    for h, m, half in CLOCK.findall(text or ''):
        h, half = int(h), half[:1].lower()
        if half and h <= 12:
            h = h % 12 + (12 if half == 'p' else 0)
        elif not half and 0 < h < 8:
            h += 12
        out.append(h * 60 + int(m))
    return out


def axis(cells, horizontal):
    """(index of the label line, {position: (start, end)}) for the row (horizontal) or column with most time labels."""
    found = {}
    for r0, c0, r1, c1, text in cells:
        got = times_in(text)
        if got:
            line, first, last = (r0, c0, c1) if horizontal else (c0, r0, r1)
            found.setdefault(line, []).append((first, last, got))
    if not found:
        return None, {}
    line = max(found, key=lambda k: (len(found[k]), -k))
    labels = sorted(found[line])
    previous, ordered = None, []
    for first, last, got in labels:              # time only runs forward along the axis: 8:00 after 19:30 is 20:00
        fixed = []
        for m in got:
            if previous is not None and m < previous and m + 720 >= previous and m + 720 < 1440:
                m += 720
            fixed.append(m)
            previous = m
        ordered.append((first, last, fixed))
    labels = ordered
    full = sorted(g[1] - g[0] for _, _, g in labels if len(g) > 1 and g[1] > g[0])
    usual = full[len(full) // 2] if full else 60
    slots = {}
    for n, (first, last, got) in enumerate(labels):
        start = got[0]
        if len(got) > 1 and got[1] > start:
            end = got[1]
        elif n + 1 < len(labels):
            end = labels[n + 1][2][0]
        elif n:
            end = start + (start - labels[n - 1][2][0])
        else:
            end = start + usual
        if end <= start:
            end = start + usual
        for p in range(first, last + 1):
            slots[p] = (start, end)
    return line, slots


def split_cell(text, teacher_line):
    lines = [x.strip() for x in text.split('\n') if x.strip() and not RANGE.fullmatch(x.strip())]
    if len(lines) == 1:                       # a whole cell printed on one line
        m = TAIL.search(lines[0])
        return (lines[0][:m.start()], m[1]) if m else (lines[0], '')
    if not lines:
        return '', ''
    rooms = [i for i, x in enumerate(lines)
             if i and (ROOM.match(x) or LEADING.match(x) or (ROOM_WORD.search(x) and len(x) <= 40))]
    # some layouts print the room first; a first line with a bracketed suffix is a course code, not a room
    if not rooms and ROOM.match(lines[0]) and '(' not in lines[0]:
        rooms = [0]
    if rooms:
        at = rooms[-1]
    elif TITLE.match(lines[-1]):
        at = None
    else:
        at = len(lines) - 1
    venue = '' if at is None else re.sub(r'^(room|rm|venue)\s*[:\-]\s*', '', lines[at], flags=re.I)
    named = LEADING.match(venue)
    if named and not ROOM_WORD.search(venue):      # "<room code> <name>": the name is not part of the room
        venue = named[1]
    body = lines if at is None else lines[:at] + lines[at + 1:]
    titled = next((i for i, x in enumerate(body) if i and TITLE.match(x)), None)
    if titled is not None:
        body = body[:titled]
    elif teacher_line and len(body) >= 2 and len(lines) >= 3:
        body = body[:-1]
    return ' '.join(body), venue


def convert(text, teacher_line=True):
    """OTSL text -> events."""
    rows = table_of(text)
    cells = spans(rows)
    row_line, row_slots = axis(cells, True)
    col_line, col_slots = axis(cells, False)
    if len(col_slots) > len(row_slots):      # times down the side: transpose
        cells = [(c0, r0, c1, r1, t) for r0, c0, r1, c1, t in cells]
        row_line, row_slots = col_line, col_slots
    if len(row_slots) < 2:
        return []
    first_col = min(row_slots)
    days, current = {}, None
    n_rows = max((c[2] for c in cells), default=-1) + 1
    for i in range(row_line + 1, n_rows):
        for r0, c0, r1, c1, t in cells:
            if r0 <= i <= r1 and c0 < first_col:
                got = parse.parse_day(t.split('\n')[0]) if t else None
                if got:
                    current = got
                    break
        days[i] = current
    events = []
    for r0, c0, r1, c1, t in cells:
        if not t or r0 <= row_line or c0 < first_col or days.get(r0) is None:
            continue
        cols = [j for j in range(c0, c1 + 1) if j in row_slots]
        if not cols:
            continue
        start, end = row_slots[cols[0]][0], row_slots[cols[-1]][1]
        inside = RANGE.search(t)
        if inside:
            got = times_in(inside[1]) + times_in(inside[2])
            if len(got) == 2:
                start, end = got[0], got[1] + (720 if got[1] <= got[0] else 0)
        course, venue = split_cell(RANGE.sub('', t), teacher_line)
        if not course:
            continue
        events.append({'course': course, 'weekday': days[r0], 'start': parse.hhmm(start % 1440),
                       'end': parse.hhmm(end % 1440), 'venue': venue, 'eligible': True})
    return events
