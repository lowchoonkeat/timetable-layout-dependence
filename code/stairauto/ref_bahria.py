"""Evaluation side only: Bahria University Karachi, Fall 2026 (aSc Timetables exports) reference from the PDF text
layer and ruling (NOT verified gold). No OCR, no method output.

One timetable per page: weekday rows x period columns, the column time printed in the header. Departments place the
fields differently, so the layout is chosen per file (evaluation code, explicit):
  room_top      room on the top line, course below it, teacher at the bottom (most files);
  group_room    top line 'group code  ...  room' (room right-aligned), course centred, teacher bottom (Electrical);
  course_first  course on the top lines, teacher or note in the middle, room bottom right, group code bottom left
                (Humanities and Social Sciences);
  course_room   course on the top lines, room in the middle, teacher bottom right (MS English).
Rules (results/rounds.md): venue as printed; a cell without a printed room is excluded and counted; a time printed
inside a cell overrides the header; otherwise start/end = first and last column covered; teachers are not scored.
A word broken across two lines because it does not fit the cell is joined again: the two halves form a word printed
whole elsewhere in these files (listed as 'word_broken').
Cells that depart from their file's layout are handled by what is printed: a room code at the bottom when the top holds
a class code or nothing (flag 'room_at_bottom'), and "Supervisor's Office" at the bottom with the course above it.
A "Group 1" / "Group 2" label printed on the room's line is a class group and not part of the course (flag
'group_label'), like the class codes other departments print in their cells.
"""
import os
import re

import pymupdf

from . import realtruth
from .ref_comsats2026 import hhmm

LAYOUT = {'29d7b5f2': 'course_first', '9dcd1973': 'course_first', 'a759fb0c': 'course_first',
          'cf759402': 'course_room', '434302f3': 'group_room'}          # every other applicable file: room_top
NOT_APPLICABLE = ('5ff9ee39', 'aebcf960', '8812f7f8')                  # course lists / split tables
DAY = re.compile(r'(mon|tue|tues|wed|thu|thur|thurs|fri|sat|sun|mo|tu|we|th|fr|sa|su)(day|sday|nesday|rsday|urday)?',
                 re.I)
DAYS = ('mo', 'tu', 'we', 'th', 'fr', 'sa', 'su')
RANGE = re.compile(r'(\d{1,2}):\s?(\d\d)\s*([AP]M)?\s*(?:-|\u2013|to)\s*(\d{1,2}):\s?(\d\d)\s*([AP]M)?')
ROOMISH = re.compile(r'\d|lab|online', re.I)
# a time sharing the room's line ('E 3129:30 - 10:00'): the hour may follow a three-digit room number directly
INLINE = re.compile(r'(?:(?<=\d{3})|(?<!\d))(?:1\d|2[0-3]|0?\d):\s?\d\d\s*(?:[AP]M)?\s*(?:-|\u2013|to)\s*\d{1,2}:\s?\d\d(?:\s*[AP]M)?')
CODE_ROOM = re.compile(r'E[- ]?\d{3}')
CLASS = re.compile(r'BSE \d[A-Z]|BS RIS .*|MS \(.*')
_GLUE = {'and', 'of', 'in', 'to', 'the', 'for', 'a', 'an', 'on', 'with', 'i', 'ii'}
WORDS = set()           # words printed in the files, filled by extract()


def tidy(text):
    return ' '.join(text.split())


def clock(hour, minute, mark):
    if mark:
        return (int(hour) % 12 + (12 if mark == 'PM' else 0)) * 60 + int(minute)
    return (int(hour) + (12 if int(hour) < 8 else 0)) * 60 + int(minute)


def read_range(text, previous=None, printed=False):
    """'8:30 - 9:25' -> (start, end) minutes. Without am/pm, hours before 8 are afternoon; a column that would jump
    back by more than four hours is an evening column (12-hour headers running past 7:30 pm). printed=True (a time
    inside a cell): the two clock values as printed, even when they do not make a range."""
    m = RANGE.fullmatch(tidy(text))
    if not m:
        return None
    start = clock(m[1], m[2], m[3])
    end = clock(m[4], m[5], m[6])
    if previous is not None and not m[3] and not m[6] and start < previous - 240:
        start += 720
        end += 720
    while end <= start and not printed:
        end += 720
    return start, end


def text_lines(page):
    out = []
    for b in page.get_text('dict')['blocks']:
        for l in b.get('lines', []):
            spans = [s for s in l['spans'] if s['text'].strip()]
            if spans:
                out.append({'box': l['bbox'], 'text': ''.join(s['text'] for s in spans), 'size': spans[0]['size']})
    return out


def centre_in(box, line):
    x, y = (line['box'][0] + line['box'][2]) / 2, (line['box'][1] + line['box'][3]) / 2
    return box[0] <= x <= box[2] and box[1] <= y <= box[3]


def join_wrapped(lines, notes):
    """Lines of one field joined with spaces; a word broken for lack of room is joined without one."""
    out = tidy(lines[0]['text']) if lines else ''
    for previous, line in zip(lines, lines[1:]):
        head, tail = tidy(previous['text']), tidy(line['text'])
        first = tail.split(' ')[0]
        half = head.split(' ')[-1]
        if half[-1:].isalpha() and first[:1].islower() and first.lower() not in _GLUE \
                and (half + first).strip('()').lower() in WORDS:
            out += tail
            notes.append('word_broken')
        else:
            out += ' ' + tail
    return tidy(out)


def cluster(lines, first):
    """`first` and the lines directly below it in the same type size (one wrapped field)."""
    got = [first]
    for l in lines:
        last = got[-1]['box']
        if l is not first and l['box'][1] > got[-1]['box'][1] and l['box'][1] - last[3] < 0.35 * (last[3] - last[1]) \
                and abs(l['size'] - first['size']) < 0.2:
            got.append(l)
    return got


def split_cell(lines, box, layout):
    """-> (course lines, room lines, flags). `lines`: the text lines of the cell without its time line."""
    W, H = box[2] - box[0], box[3] - box[1]
    top = lambda l: (l['box'][1] - box[1]) / H
    bottom = lambda l: (l['box'][3] - box[1]) / H
    left = lambda l: (l['box'][0] - box[0]) / W
    right = lambda l: (l['box'][2] - box[0]) / W
    lines = sorted(lines, key=lambda l: (round(l['box'][1]), l['box'][0]))
    flags = []
    if layout in ('course_first', 'course_room'):
        head = [l for l in lines if top(l) < 0.09]
        course = cluster(lines, head[0]) if head else []
        rest = [l for l in lines if l not in course]
        if layout == 'course_first':
            room = [l for l in rest if bottom(l) > 0.9 and right(l) > 0.9]
            for l in sorted(rest, key=lambda l: -l['box'][1]):       # a room that wraps onto a second line
                if room and l not in room and right(l) > 0.9 and abs(l['size'] - room[0]['size']) < 0.2 \
                        and 0 <= room[0]['box'][1] - l['box'][1] < 1.4 * (l['box'][3] - l['box'][1]):
                    room.insert(0, l)
        else:
            room = [l for l in rest if 0.3 < top(l) and bottom(l) < 0.7]
            office = [l for l in rest if bottom(l) > 0.9 and tidy(l['text']) == "Supervisor's Office"]
            if office:
                course, room = room, office
                flags.append('room_at_bottom')
        return course, room, flags
    if layout == 'group_room':
        head = [l for l in lines if top(l) < 0.12]
        room = [l for l in head if right(l) > 0.9]
        rest = [l for l in lines if l not in head and bottom(l) < 0.75]
        if not room:
            room = [l for l in lines if bottom(l) > 0.75 and CODE_ROOM.fullmatch(tidy(l['text']))][:1]
            flags += ['room_at_bottom'] if room else []
        return rest, room, flags
    # room_top: the room is the topmost line; the teacher is the wrapped block that ends at the bottom
    group = [l for l in lines if top(l) < 0.09 and re.fullmatch(r'Group \d', tidy(l['text']))]   # class group, not course
    if group:
        flags.append('group_label')
        lines = [l for l in lines if l not in group]
    head = [l for l in lines if top(l) < 0.09]
    room = head[:1]
    rest = [l for l in lines if l not in room]
    teacher = []
    low = [l for l in rest if bottom(l) > 0.9]
    under = [l for l in low if CODE_ROOM.fullmatch(tidy(l['text']))]
    if under and room and CLASS.fullmatch(tidy(room[0]['text'])):
        flags.append('room_at_bottom')
        return [l for l in rest if l not in under], under[:1], flags
    if low:
        teacher = [max(low, key=bottom)]
        for l in sorted(rest, key=lambda l: -l['box'][1]):
            first = teacher[-1]['box']
            if l not in teacher and l['box'][1] < first[1] and first[1] - l['box'][3] < 0.35 * (first[3] - first[1]) \
                    and abs(l['size'] - teacher[0]['size']) < 0.2 and top(l) > 0.45:
                teacher.append(l)
    course = [l for l in rest if l not in teacher]
    if not course and teacher:                      # a cell with a single block: it is the course
        course, teacher = teacher, []
    return course, room, flags


def parse_page(page, layout):
    if page.rotation:
        page.remove_rotation()
    horiz, vert = realtruth._segments(page)
    out = {'title': '', 'events': [], 'excluded': [], 'notes': [], 'slots': [], 'days': []}
    lines = text_lines(page)
    if not horiz or not vert:
        out['excluded'].append(('page_no_ruling', None, ''))
        return out
    # some files leave the outer border of the grid undrawn: close it with the extent of the ruling
    xs = [x for x, _, _ in vert] + [v for _, a, b in horiz for v in (a, b)]
    ys = [y for y, _, _ in horiz] + [v for _, a, b in vert for v in (a, b)]
    x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
    cells = realtruth.regions(horiz + [(y0, x0, x1), (y1, x0, x1)], vert + [(x0, y0, y1), (x1, y0, y1)])
    for box in cells:
        got = [l for l in lines if centre_in(box, l)]
        if len(got) == 1 and DAY.fullmatch(tidy(got[0]['text'])) and box[0] < 60:
            out['days'].append((box, DAYS.index(tidy(got[0]['text']).lower()[:2]) + 1))
    out['days'].sort(key=lambda d: d[0][1])
    if len(out['days']) < 2:
        out['excluded'].append(('page_no_day_rows', None, ''))
        return out
    days = out['days']
    first_x = max(b[2] for b, _ in days)
    first_y = min(b[1] for b, _ in days)
    last_y = max(b[3] for b, _ in days)
    previous = None
    labels = sorted((l for l in lines if RANGE.fullmatch(tidy(l['text'])) and l['box'][3] <= first_y + 1),
                    key=lambda l: l['box'][0])
    for l in labels:
        start, end = read_range(l['text'], previous)
        previous = start
        out['slots'].append(((l['box'][0] + l['box'][2]) / 2, start, end))
    if len(out['slots']) < 2:
        out['excluded'].append(('page_no_header_times', None, ''))
        return out
    edges = sorted(x for x, a, b in vert if x > first_x - 1 and b > first_y and a < last_y)
    used = set()
    for box in sorted(cells, key=lambda c: ((c[2] - c[0]) * (c[3] - c[1]), c[1], c[0])):
        if box[0] < first_x - 1 or box[1] < first_y - 1 or box[3] > last_y + 1:
            continue
        got = [l for l in lines if centre_in(box, l) and id(l) not in used]
        if not got:
            continue
        used.update(id(l) for l in got)
        got.sort(key=lambda l: (round(l['box'][1]), l['box'][0]))
        full = ' | '.join(tidy(l['text']) for l in got)
        notes = []
        day = [d for b, d in days if b[1] - 1 <= (box[1] + box[3]) / 2 <= b[3] + 1]
        cols = [s for s in out['slots'] if box[0] - 1 <= s[0] <= box[2] + 1]
        if len(day) != 1 or not cols:
            out['excluded'].append(('no_day_or_column', box, full))
            continue
        start, end = cols[0][1], cols[-1][2]
        times = [INLINE.search(tidy(l['text'])) for l in got]
        times = [m[0] for m in times if m]
        if times:
            start, end = read_range(times[0], printed=True)
            notes.append('time_in_cell')
            if end <= start:
                notes.append('time_in_cell_ends_before_it_starts')
            got = [{**l, 'text': INLINE.sub('', tidy(l['text']))} for l in got]
            got = [l for l in got if l['text'].strip()]
        course_lines, room_lines, flags = split_cell(got, box, layout)
        notes += flags
        course = join_wrapped(course_lines, notes)
        venue = join_wrapped(room_lines, notes)
        if len(times) > 1:
            notes.append('two_times')
        if len(room_lines) > 1:
            notes.append('room_on_two_lines')
        if venue and not ROOMISH.search(venue):
            notes.append('room_without_digit_or_lab')
        if sum(1 for l in got if (l['box'][1] - box[1]) / (box[3] - box[1]) < 0.09) > (2 if layout == 'group_room' else 1):
            notes.append('several_top_items')
        height = next(b[3] - b[1] for b, d in days if d == day[0])
        half = None
        if box[3] - box[1] < 0.75 * height:
            half = f's{round(4 * (box[1] - first_y) / height)}'
            notes.append('part_height')
        for n in notes:
            out['notes'].append((n, box, full))
        if not venue or not course:
            out['excluded'].append(('no_room' if not venue else 'no_course', box, full))
            continue
        out['events'].append({'course': course, 'weekday': day[0], 'start': hhmm(start), 'end': hhmm(end),
                              'venue': venue, 'half': half, 'box': box, 'columns': len(cols), 'flags': notes,
                              'layout': layout})
    out['events'].sort(key=lambda e: (e['weekday'], e['start'], e['box'][1], e['box'][0]))
    for l in lines:                                  # text in the grid area that no cell holds
        x, y = (l['box'][0] + l['box'][2]) / 2, (l['box'][1] + l['box'][3]) / 2
        if first_x < x and first_y < y < last_y and id(l) not in used:
            out['notes'].append(('unassigned', l['box'], l['text']))
    return out


def extract(pdf_paths):
    """{page id (0.. in file order): page record with 'file' and 'page'}"""
    out, pid = {}, 0
    for name in pdf_paths:
        with pymupdf.open(name) as doc:
            for page in doc:
                WORDS.update(w[4].strip('()').lower() for w in page.get_text('words'))
    for name in pdf_paths:
        short = os.path.basename(name)[:8]
        if short in NOT_APPLICABLE:
            raise ValueError(f'{short} is not applicable')
        with pymupdf.open(name) as doc:
            for n, page in enumerate(doc):
                record = parse_page(page, LAYOUT.get(short, 'room_top'))
                out[pid] = {**record, 'file': os.path.basename(name), 'page': n}
                pid += 1
    return out


def parse(pdf_paths):
    """group = the page (one class = one timetable), the bootstrap unit."""
    return {p: {'events': r['events'], 'group': f"{r['file']}:{r['page']}"} for p, r in extract(pdf_paths).items()}
