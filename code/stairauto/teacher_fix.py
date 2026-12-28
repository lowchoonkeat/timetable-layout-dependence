"""Round 10, repair of teacher-name removal (part A). Label-free; no word list.

arms2.teacher_strings takes every string printed as a centred non-course line in at least two cells. A wrapped part of
a course name can be such a line in a few narrow or short cells. The repair drops a candidate T from the teacher set
when T is attested as course text in cells where it cannot be a teacher: cells whose teacher line is already filled by
another candidate (an independent teacher slot) and whose course lines are, begin with or end with T.
"""
from collections import defaultdict

from . import arms2
from .confusion import skeleton

MIN_CELLS = 2          # as teacher_strings: a string needs two cells to count


def _is(text, t):
    return arms2.is_teacher(text, {t})


def _runs(line):
    """The whole line and every leading or trailing run of its words."""
    words = line.split()
    return [' '.join(words)] + [' '.join(words[i:]) for i in range(1, len(words))] + [
        ' '.join(words[:i]) for i in range(1, len(words))]


def _course_texts(cell):
    """Per reader: each course line and all course lines joined (the last line of a composed cell is the venue)."""
    out = []
    for kind, group in (('win', cell['win']), ('rec', cell['rec'])):
        for lines in group.values():
            body = [x if kind == 'win' else x[0] for x in lines[:-1]]
            body = [x for x in body if x]
            out.append({*body, ' '.join(body)} - {''})
    return out


def attested_courses(observations, teachers):
    """The candidates that are part of a course name."""
    cells = defaultdict(set)
    for o in observations:
        for n, c in enumerate(o['events']):
            others = [arms2.bare(text) for text, centred in c.get('other', []) if centred]
            others = [k for k in others if k in teachers]
            if not others:
                continue
            readers = _course_texts(c)
            for t in teachers:
                if not any(k != t and not _is(k, t) for k in others):
                    continue
                if any(_is(k, t) for k in others):
                    continue                       # this cell prints t as a teacher line: not evidence
                hits = sum(any(_is(run, t) for text in texts for run in _runs(text)) for texts in readers)
                if 2 * hits > len(readers):
                    cells[t].add((o['inst'], o['page'], n))
    return {t for t, v in cells.items() if len(v) >= MIN_CELLS}


def teacher_strings(observations):
    teachers = arms2.teacher_strings(observations)
    return teachers - attested_courses(observations, teachers)
