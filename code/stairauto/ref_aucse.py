"""Evaluation side only (round 9): AUCSE (aucse.in) Summer School 2026 programme timetables, aSc export, 42 pages.
Cell layout: room on top (small), course centred (may wrap), teacher at the bottom. A cell without a room line is
excluded and counted. NOT verified gold."""
import re

from . import ref_newgrid, realtruth

DAYS = {'Mo': 1, 'Tu': 2, 'We': 3, 'Th': 4, 'Fr': 5, 'Sa': 6, 'Su': 7}
ROOM = re.compile(r'AU\d[- ]?\d{3,4}[A-Z]?')


def split(lines, box, page):
    H = box[3] - box[1]
    flags = []
    room = [l for l in lines if ROOM.fullmatch(' '.join(l['text'].split()))]
    if len(room) > 1:
        flags.append('several_events')
    if room and (room[0]['box'][1] - box[1]) / H > 0.2:
        flags.append('room_not_at_top')
    rest = [l for l in lines if l not in room]
    teacher = [l for l in rest if (box[3] - l['box'][3]) / H < 0.12][-1:]
    course = [l for l in rest if l not in teacher]
    if not teacher:
        flags.append('no_teacher_line')
    return course, room[:1], flags


def extract(pdf_paths):
    return ref_newgrid.extract(pdf_paths, realtruth._segments, lambda t: DAYS.get(t.strip()), split)


def parse(pdf_paths):
    """group = the page (one programme and week), the bootstrap unit."""
    return {p: {'events': r['events'], 'group': f"{r['file']}:{r['page']}"} for p, r in extract(pdf_paths).items()}
