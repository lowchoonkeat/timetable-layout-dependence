"""Deterministic conversion of VLM output text to events (arm V; no repair, no gate)."""
import json
import re

from . import parse

TOKEN = re.compile(r'<(fcel|ecel|lcel|ucel|xcel|nl)>')
# dev-derived: how a teacher line usually starts in this template
TEACHER = re.compile(r'^(Dr\b|Prof\b|VF\b|VF-|Mr\b|Ms\b|Mrs\b|Engr\b|[A-Z][A-Za-z]+-(Dr|Prof|Mr|Ms)\b)')
RANGE = re.compile(r'(\d{1,2}:\d{2})\s*-\s*(\d{1,2}:\d{2})')


def _grid(text):
    rows, row = [], []
    parts = TOKEN.split(text.split('<|im_end|>')[0])
    for tag, body in zip(parts[1::2], parts[2::2]):
        if tag == 'nl':
            rows.append(row)
            row = []
        else:
            row.append((tag, body.strip()))
    return rows + ([row] if row else [])


def split_cell(text):
    """course, venue from the lines of one cell."""
    lines = [x.strip() for x in text.split('\n') if x.strip()]
    if len(lines) == 1:  # the model sometimes prints a whole cell on one line
        m = re.search(r'\s([A-Z]{1,2}-\d{1,3})$', lines[0])
        if m:
            return lines[0][:m.start()], m[1]
    if len(lines) < 2:
        return (lines[0] if lines else ''), ''
    body, venue = lines[:-1], lines[-1]
    if TEACHER.match(venue):  # no room printed: the last line is the teacher
        body, venue = lines, ''
    for i in range(1, len(body)):
        if TEACHER.match(body[i]):
            return ' '.join(body[:i]), venue
    return ' '.join(body[:-1] if len(body) > 1 else body), venue


def from_otsl(text):
    """OTSL table -> events (rows are weekdays, columns are time slots)."""
    slots, events, day = {}, [], None
    for row in _grid(text):
        times = {j: RANGE.search(body) for j, (_, body) in enumerate(row)}
        times = {j: m for j, m in times.items() if m}
        if not slots and len(times) >= 4:
            for j, m in times.items():
                a = parse.parse_times(f'{m[1]} {m[2]}', 8)
                if a:
                    slots[j] = a
            continue
        if not slots or not row:
            continue
        day = parse.parse_day(row[0][1]) or day
        for j, (tag, body) in enumerate(row):
            if j == 0 or tag != 'fcel' or not body or j not in slots or day is None:
                continue
            k = j
            while k + 1 < len(row) and row[k + 1][0] == 'lcel' and k + 1 in slots:
                k += 1
            course, venue = split_cell(body)
            events.append({'course': course, 'weekday': day, 'start': parse.hhmm(slots[j][0]),
                           'end': parse.hhmm(slots[k][1]), 'venue': venue})
    return events


def from_json(text):
    """JSON array (possibly fenced or truncated) -> events."""
    events = []
    for chunk in re.findall(r'\{[^{}]*\}', text):
        try:
            d = json.loads(chunk)
        except json.JSONDecodeError:
            continue
        start = parse.parse_times(f"{d.get('start', '')} {d.get('end', '')}", 8)
        events.append({'course': str(d.get('course') or ''), 'weekday': parse.parse_day(str(d.get('day') or '')),
                       'start': parse.hhmm(start[0]) if start else None,
                       'end': parse.hhmm(start[1]) if start else None, 'venue': str(d.get('venue') or '')})
    return events
