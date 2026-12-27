"""Round-8 field roles, inferred per cell template and tied across templates by shared strings (image-only).

A template is the set of occupied position slots of a cell. Every template gets the three round-5 evidence terms on
its own cells; the choice is joint over the templates of a batch, rewarding assignments under which the course
strings of one template are the course strings of another, rooms are rooms and teachers are teachers. No label,
school, vocabulary or code format is used. A template whose lead is too small is withheld on its own.

Slot labels are also given one reading: a range with a trailing am/pm mark ("3.30-4 pm") is preferred where a header
cell prints it; only unmarked labels are completed by the order of the columns.
"""
import itertools
import re
from collections import Counter, defaultdict

from . import layout_auto, parse
from .confusion import distance, skeleton

MAX_TEMPLATES = 3
MIN_CELLS = 20          # a template needs this many cells ...
MIN_SHARE = 0.05        # ... and this share of the batch, else its cells join the nearest template
MIN_JACCARD = 0.5       # nearest: slot sets overlapping less are not the same template (cells withheld)
TOP = 12                # candidate assignments per template that enter the joint choice
TIE = 3.0               # weight of the cross-template agreement
STRINGS = 150           # distinct strings per role and template that are compared
TERMS = (*layout_auto.TERMS, 'd')
RANGE = re.compile(r'(?<!\d)(\d{1,2})(?:[.:,]?([0-5]\d))?\s*[-\u2013\u2014~]\s*(\d{1,2})(?:[.:,]?([0-5]\d))?'
                   r'\s*([AaPp]\.?\s?[Mm]|[Nn]oon)(?![a-z])')


# ---------------------------------------------------------------- slot labels

def marked_range(text):
    """(start, end) in minutes of 'H[.MM]-H[.MM] am|pm|noon'; the mark belongs to the end."""
    m = RANGE.search(text or '')
    if not m:
        return None
    h1, h2, mark = int(m[1]), int(m[3]), m[5][0].lower()
    if not (1 <= h1 <= 12 and 1 <= h2 <= 12):
        return None
    hour = 12 if mark == 'n' else h2 % 12 + (12 if mark == 'p' else 0)
    end = hour * 60 + int(m[4] or 0)
    start = (h1 % 12 + 12) * 60 + int(m[2] or 0)
    if start >= end:
        start -= 720
    return (start, end) if 0 <= start < end <= start + 240 else None


def read_label(lines):
    """One reader's lines of one header cell -> ((start, end) or None, True when an am/pm mark decided it)."""
    for i, line in enumerate(lines):
        got = marked_range(line)
        if got:
            return got, True
    rest = [x for x in lines if x and not RANGE.search(x)]
    for text in [*(' '.join(rest[i:i + 2]) for i in range(len(rest) - 1)), *rest]:
        got = parse.parse_times(text, 8)
        if got and got[0] < got[1] <= got[0] + 240:
            return got, False
    return None, False


def in_order(values):
    """Unmarked readings that fall back behind an afternoon column are twelve hours later ("8:00" after 7:30 pm)."""
    out, previous = [], None
    for value, marked in values:
        if value and not marked and previous is not None and previous >= 720:
            start, end = value
            if start < previous <= start + 720 <= previous + 180 and end + 720 < 1440:
                value = (start + 720, end + 720)
        if value:
            previous = value[0]
        out.append(value)
    return out


def ranged(raw):
    """True when the header cells of the batch carry ranges with a trailing am/pm mark."""
    hit = total = 0
    for o in raw:
        for c in o['times']:
            if c['lines'] and c['lines'][0] is not None:
                total += 1
                hit += any(marked_range(x) for r in layout_auto.READERS for x in layout_auto.texts(c, r))
    return total > 0 and hit >= 0.5 * total


def canonical_times(cells):
    """Header cells of one image, each reduced to one line holding 'HH:MM - HH:MM' per reader."""
    out = [layout_auto.take(c, [list(range(len(c['lines'])))] if c['lines'] and c['lines'][0] is not None else [[]])
           for c in cells]
    order = sorted(range(len(cells)), key=lambda i: cells[i]['col'])
    for reader in layout_auto.READERS:
        kind, name = reader.split('_', 1)
        values = in_order([read_label(layout_auto.texts(cells[i], reader)) if cells[i]['lines'][0] is not None
                           else (None, False) for i in order])
        for i, v in zip(order, values):
            text = f'{parse.hhmm(v[0])} - {parse.hhmm(v[1])}' if v else ''
            if kind == 'win':
                out[i]['win'][name] = [text]
            elif name in out[i]['rec']:
                out[i]['rec'][name] = [[text, *out[i]['rec'][name][0][1:]]]
    return out


# ---------------------------------------------------------------- templates

def signature(record):
    return frozenset(s for s, v in record['value'].items() if v)


def templates(records):
    """-> (seed slot sets, template index per record or None)."""
    sigs = [signature(r) for r in records]
    count = Counter(sigs)
    least = max(MIN_CELLS, MIN_SHARE * len(records))
    frequent = sorted((s for s, n in count.items() if n >= least and len(s) >= 2),
                      key=lambda s: (-count[s], sorted(s)))
    seeds = [s for s in frequent if not any(s < t for t in frequent)][:MAX_TEMPLATES]
    if not seeds:
        return [frozenset().union(*sigs) if sigs else frozenset()], [0] * len(records)
    nearness = lambda sig, i: (sig <= seeds[i], len(sig & seeds[i]) / max(1, len(sig | seeds[i])), count[seeds[i]], -i)
    where = []
    for sig in sigs:
        best = max(range(len(seeds)), key=lambda i: nearness(sig, i))
        inside, jaccard = nearness(sig, best)[:2]
        where.append(best if sig and (inside or jaccard >= MIN_JACCARD) else None)
    return seeds, where


def strings(records, slots):
    """Counter of the skeletons of the first non-empty of the slots."""
    out = Counter()
    for r in records:
        text = skeleton(next((r['value'][s] for s in slots if r['value'].get(s)), ''))
        if len(text) >= 2:
            out[text] += 1
    return Counter(dict(out.most_common(STRINGS)))


def overlap(a, b):
    """Share of the occurrences in the smaller collection whose string also appears in the other (near match)."""
    if not a or not b:
        return 0.0
    if sum(a.values()) > sum(b.values()):
        a, b = b, a
    hit = 0
    for text, n in a.items():
        if text in b:
            hit += n
            continue
        limit = 0.15 * len(text)
        if limit >= 1 and any(abs(len(other) - len(text)) <= limit and distance(text, other) <= 0.15 * max(
                len(text), len(other)) for other in b):
            hit += n
    return hit / sum(a.values())


def disagreements(records, key, value):
    """Pairs of cells on different pages, at overlapping times, with the same `key` string and another `value`."""
    groups = defaultdict(list)
    for r in records:
        k = skeleton(next((r['value'][s] for s in key if r['value'].get(s)), ''))
        v = skeleton(next((r['value'][s] for s in value if r['value'].get(s)), ''))
        if k and v:
            groups[r['cond'], r['col'], k].append((r, v))
    return sum(a['page'] != b['page'] and a['r0'] < b['r1'] and b['r0'] < a['r1'] and not layout_auto.same(x, y)
               for members in groups.values() for i, (a, x) in enumerate(members) for b, y in members[i + 1:])


def direction(records, course, teacher):
    """A teacher is in one place at a time; a course runs parallel classes. Share of the disagreements that fall on
    the permitted side (several teachers of one course at once) rather than the forbidden one (several courses of
    one teacher at once). 0.5 without a teacher or without any evidence; weighted by the teacher role's coverage."""
    if not teacher:
        return 0.5
    allowed = disagreements(records, (course,), teacher)
    forbidden = disagreements(records, teacher, (course,))
    share = (allowed + 1) / (allowed + forbidden + 2)
    return 0.5 + (share - 0.5) * layout_auto.coverage(records, teacher)


def evidence(records):
    """layout_auto.assignments with the fourth term."""
    table, support = layout_auto.assignments(records)
    memo = {}
    for x in table:
        key = (x['course'], x['teacher'])
        if key not in memo:
            memo[key] = direction(records, *key)
        x['d'] = memo[key]
    return table, support


def joint(groups, tables):
    """groups: records per template; tables: admissible assignments per template.
    -> (chosen assignment per template, lead per template in the units of one template's score)."""
    total = sum(len(g) for g in groups)
    share = [len(g) / total for g in groups]
    short = []
    for table in tables:
        ranked = sorted(table, key=lambda x: -sum(x[t] for t in TERMS))
        short.append(ranked[:TOP])
    memo_s, memo_o = {}, {}

    def of(t, slots):
        if (t, slots) not in memo_s:
            memo_s[t, slots] = strings(groups[t], slots)
        return memo_s[t, slots]

    def agreement(s, x, t, y):
        value = 0.0
        for a, b in (((x['course'],), (y['course'],)), ((x['venue'],), (y['venue'],)), (x['teacher'], y['teacher'])):
            if a and b:
                if (s, a, t, b) not in memo_o:
                    memo_o[s, a, t, b] = overlap(of(s, a), of(t, b))
                value += memo_o[s, a, t, b]
        return value / 3

    scored = []
    for choice in itertools.product(*short):
        score = sum(share[t] * sum(x[k] for k in TERMS) for t, x in enumerate(choice))
        for s, t in itertools.combinations(range(len(choice)), 2):
            score += TIE * min(share[s], share[t]) * agreement(s, choice[s], t, choice[t])
        scored.append((score, choice))
    best_score, best = max(scored, key=lambda x: x[0])
    leads = []
    for t, x in enumerate(best):
        other = [score for score, choice in scored
                 if (choice[t]['course'], choice[t]['venue']) != (x['course'], x['venue'])]
        leads.append((best_score - max(other)) / share[t] if other else float(len(TERMS)))
    return list(best), leads


def assign(records, margin):
    """-> (assignment or None per record, info)."""
    seeds, where = templates(records)
    groups = [[r for r, w in zip(records, where) if w == i] for i in range(len(seeds))]
    tables = [evidence(g)[0] if g else [] for g in groups]
    usable = [i for i in range(len(seeds)) if tables[i]]
    chosen, lead = {}, {}
    if usable:
        best, leads = joint([groups[i] for i in usable], [tables[i] for i in usable])
        chosen, lead = dict(zip(usable, best)), dict(zip(usable, leads))
    per = []
    for i, slots in enumerate(seeds):
        x = chosen.get(i)
        per.append({'slots': sorted(slots), 'cells': len(groups[i]), 'margin': lead.get(i, 0.0),
                    'withheld': x is None or lead[i] < margin,
                    'roles': None if x is None else {k: x[k] for k in ('course', 'venue', 'teacher')},
                    'terms': None if x is None else {t: x[t] for t in TERMS}})
    roles = [None if w is None or per[w]['withheld'] else chosen[w] for w in where]
    kept = [p for p in per if not p['withheld']]
    largest = max(per, key=lambda p: p['cells'])
    info = {'templates': per, 'cells': len(records), 'unassigned': sum(w is None for w in where),
            'withheld': not kept, 'template_of': where,
            'margin': min((p['margin'] for p in kept), default=largest['margin']),
            'roles': largest['roles']}
    return roles, info


# ---------------------------------------------------------------- composing

def apply_roles(observations, records, best, canonical):
    """layout_auto.apply_roles with one assignment per cell (None = the cell is withheld)."""
    out, it = [], iter(zip(records, best))
    for o in observations:
        events = []
        for c in o['events']:
            r, roles = next(it)
            if roles is None:
                continue
            one = layout_auto.apply_roles([{**o, 'events': [c], 'times': [], 'header': []}], [r], roles)
            events.append(one[0]['events'][0])
        heights = [b[3] - b[1] for c in o['events'] for b in c['lines']]
        times = canonical_times(o['times']) if canonical else [layout_auto.time_cell(c) for c in o['times']]
        out.append({**{k: v for k, v in o.items() if k not in ('events', 'times', 'header')},
                    'text_height': float(layout_auto.np.median(heights)) if heights else 0.0,
                    'times': times, 'header': layout_auto.day_cells(o['header']), 'events': events})
    return out


def compose(raw, margin, single=False):
    """raw observations of one batch -> (observations, info). single: one template for all cells (ablation)."""
    records = layout_auto.cell_values(raw)
    canonical = ranged(raw)
    if single:
        table, support = evidence(records)
        x, lead = layout_auto.choose(table, TERMS)
        withheld = x is None or lead < margin
        best = [None if withheld else x] * len(records)
        info = {'templates': None, 'slots': support, 'cells': len(records), 'withheld': withheld, 'margin': lead,
                'roles': None if x is None else {k: x[k] for k in ('course', 'venue', 'teacher')},
                'template_of': [0] * len(records)}
    else:
        best, info = assign(records, margin)
    out = apply_roles(raw, records, best, canonical)
    info['range_labels'] = canonical
    if info['withheld']:
        for o in out:
            o['events'], o['layout_ok'] = [], False
    return out, info
