"""Evaluation side only (round 9): Chulalongkorn University, Faculty of Science, BBTech and BISTech second semester
2026 course timetables. Cell layout: course code (section) and short name on top, room on the last line. The ruling
is drawn as thin black filled rectangles. Superscript footnote marks are not part of the course. Struck-through
(cancelled) classes are kept as printed and flagged 'struck_through'. NOT verified gold."""
import re

from . import ref_newgrid

DAYS = {'MON': 1, 'TUE': 2, 'WED': 3, 'THU': 4, 'FRI': 5, 'SAT': 6, 'SUN': 7}
ROOM = re.compile(r'(?:(?:TAB|SCI05|MHMK|MHVH|BOT|MATH|PHYS1|GENSC)(?![A-Z]).*|AR)')


def segments(page):
    horiz, vert = [], []
    for d in page.get_drawings():
        if d['type'] != 'f' or d.get('fill') is None or max(d['fill']) > 0.2:
            continue
        for item in d['items']:
            if item[0] != 're':
                continue
            r = item[1]
            if r.height < 1.5 <= r.width:
                horiz.append(((r.y0 + r.y1) / 2, r.x0, r.x1))
            elif r.width < 1.5 <= r.height:
                vert.append(((r.x0 + r.x1) / 2, r.y0, r.y1))
    return horiz, vert


def struck(page, line):
    x0, y0, x1, y1 = line['box']
    for d in page.get_drawings():
        for item in d['items']:
            if item[0] == 're' and d['type'] == 'f' and d['fill'][0] > 0.8 and max(d['fill'][1:]) < 0.2:
                r = item[1]
                if r.height < 1.5 and y0 + 2 < r.y0 < y1 - 2 and min(x1, r.x1) - max(x0, r.x0) > 0.5 * (x1 - x0):
                    return True
    return False


def split(lines, box, page):
    flags, clean = [], []
    for l in lines:
        body = [s for s in l['spans'] if s['size'] >= 0.75 * l['size']]
        if len(body) < len(l['spans']):
            flags.append('footnote_mark_dropped')
        clean.append({**l, 'text': ''.join(s['text'] for s in body)})
    at = [i for i, l in enumerate(clean) if ROOM.fullmatch(' '.join(l['text'].split()))]
    if len(at) > 1:
        flags.append('several_events')
    if at and at[-1] != len(clean) - 1:
        flags.append('text_below_room')
    if any(struck(page, l) for l in lines):
        flags.append('struck_through')
    if not at:
        return clean, [], flags
    return clean[:at[0]], [clean[at[0]]], flags


def extract(pdf_paths):
    return ref_newgrid.extract(pdf_paths, segments, lambda t: DAYS.get(t.strip()), split)


def parse(pdf_paths):
    """group = the page (one programme and year), the bootstrap unit."""
    return {p: {'events': r['events'], 'group': f"{r['file']}:{r['page']}"} for p, r in extract(pdf_paths).items()}
