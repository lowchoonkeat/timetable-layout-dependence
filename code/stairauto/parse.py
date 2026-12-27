"""Generic parsers for time labels and weekday headers (shared by every arm)."""
import re

DAY_KEYS = ('mon', 'tue', 'wed', 'thu', 'fri', 'sat', 'sun')
_DIGIT = str.maketrans({'O': '0', 'o': '0', 'Q': '0', 'D': '0', 'l': '1', 'I': '1', '|': '1', '!': '1',
                        'i': '1', 'S': '5', 's': '5', 'B': '8'})
_TIME = re.compile(r'(?<!\d)(\d{1,2})[:.;,]?(\d{2})(?!\d)\s*([AaPp])?')


def parse_times(text, pm_below=0):
    """(start, end) in minutes from the joined text of one time label, else None."""
    cleaned = re.sub(r'([AaPp])\s*[Mm]', r' \1~ ', text).translate(_DIGIT)
    found, marked = [], False
    for m in _TIME.finditer(cleaned.replace('~', '')):
        h, minute = int(m[1]), int(m[2])
        half = (m[3] or '').lower()
        marked = marked or bool(half)
        if half and h <= 12:
            h = h % 12 + (12 if half == 'p' else 0)
        if not half and 0 < h < pm_below:
            h += 12  # 12-hour clock without AM/PM: small hours are afternoon
        if h < 24 and minute < 60:
            found.append(h * 60 + minute)
    if len(found) != 2:
        return None
    start, end = found
    if pm_below and not marked:
        end = after_start(start, end)
    return start, end


def after_start(start, end):
    """A label without AM/PM cannot end before it starts: "7:00 - 8:30" is an evening slot."""
    return end + 720 if end <= start and end + 720 < 24 * 60 else end


def parse_day(text):
    t = re.sub(r'[^a-z]', '', text.lower().replace('0', 'o'))[:3]
    if len(t) == 2:  # two-letter day labels (Mo, Tu, ...)
        return next((i + 1 for i, key in enumerate(DAY_KEYS) if key[:2] == t), None)
    if len(t) < 3:
        return None
    for i, key in enumerate(DAY_KEYS):
        if t == key:
            return i + 1
    close = [i for i, key in enumerate(DAY_KEYS) if sum(a != b for a, b in zip(t, key)) == 1]
    return close[0] + 1 if len(close) == 1 else None


def hhmm(minutes):
    return None if minutes is None else f'{minutes // 60:02d}:{minutes % 60:02d}'
