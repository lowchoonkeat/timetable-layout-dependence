"""Round 9, method H: field roles from a vision-language model's strings, everything else from the frozen method.

For every role unit (a page, or the cells of one page with the same set of occupied slots) the course slot and the
venue slot are the two different position slots whose strings best match the course and venue strings the model
returned for the same page. A unit the model does not support gives no output. All other occupied slots are teacher.
Times, weekdays and the text itself never come from the model. No school name, reference or school-specific rule.
"""
import itertools
import re
from collections import defaultdict

from . import layout_auto, roles_i8
from .confusion import distance

# unit: 'page' or 'signature'; tau: smallest similarity that counts as a match; min_share: share of the unit's cells
# whose course slot (and venue slot) must match; match: 'any' (course and venue matched independently) or 'joint'
# (both against the same model event)
CONFIG = {'unit': 'page', 'tau': 0.8, 'min_share': 0.5, 'min_cells': 1, 'match': 'any'}


def norm(text):
    """Without spaces, case and punctuation."""
    return re.sub(r'[\W_]+', '', (text or '').casefold())


def similarity(a, b):
    """1 - edit distance / length of the longer, of normalised strings; 0 if either is empty."""
    if not a or not b:
        return 0.0
    return 1.0 if a == b else 1.0 - distance(a, b) / max(len(a), len(b))


def _scores(cells, c, v, events, cfg, memo):
    """[(course similarity, venue similarity)] per cell, zeros below tau."""
    def sim(a, b):
        if (a, b) not in memo:
            s = similarity(a, b)
            memo[a, b] = s if s >= cfg['tau'] else 0.0
        return memo[a, b]
    out = []
    for r in cells:
        x, y = norm(r['value'].get(c, '')), norm(r['value'].get(v, ''))
        if cfg['match'] == 'joint':
            pairs = [(sim(x, a), sim(y, b)) for a, b in events]
            out.append(max((p for p in pairs if p[0] and p[1]), key=sum, default=(0.0, 0.0)))
        else:
            out.append((max((sim(x, a) for a, _ in events), default=0.0),
                        max((sim(y, b) for _, b in events), default=0.0)))
    return out


def choose(cells, events, cfg):
    """(assignment or None, info) for the cells of one role unit. events: [(course, venue)] normalised."""
    slots = sorted({s for r in cells for s, v in r['value'].items() if v})
    info = {'cells': len(cells), 'slots': slots, 'why': None}
    if not events:
        info['why'] = 'no model events'
        return None, info
    memo, table = {}, []
    for c, v in itertools.permutations(slots, 2):
        got = _scores(cells, c, v, events, cfg, memo)
        table.append((sum(a + b for a, b in got), c, v, sum(a > 0 for a, _ in got), sum(b > 0 for _, b in got)))
    if not table:
        info['why'] = 'fewer than two slots'
        return None, info
    best = max(x[0] for x in table)
    top = [x for x in table if x[0] >= best - 1e-9]
    score, c, v, hit_c, hit_v = top[0]
    info.update(course=c, venue=v, score=score, course_hits=hit_c, venue_hits=hit_v)
    if len(top) > 1:
        info['why'] = 'tie'
    elif min(hit_c, hit_v) < cfg['min_cells'] or min(hit_c, hit_v) < cfg['min_share'] * len(cells):
        info['why'] = 'support'
    if info['why']:
        return None, info
    return {'course': c, 'venue': v, 'teacher': tuple(s for s in slots if s not in (c, v))}, info


def decide(records, vlm, cfg=CONFIG):
    """records: layout_auto.cell_values; vlm: {(inst, page): model events}. -> (assignment or None per record, info)."""
    units = defaultdict(list)
    for i, r in enumerate(records):
        key = (r['page'], r['cond'])
        if cfg['unit'] == 'signature':
            key += (tuple(sorted(s for s, v in r['value'].items() if v)),)
        units[key].append(i)
    best, info = [None] * len(records), []
    for key, members in units.items():
        events = [(norm(e['course']), norm(e['venue'])) for e in vlm.get(key[0], [])]
        x, one = choose([records[i] for i in members], events, cfg)
        info.append({'unit': [list(key[0]), *key[1:]], **one, 'decided': x is not None})
        for i in members:
            best[i] = x
    return best, info


def compose(raw, vlm, cfg=CONFIG):
    """raw observations of one batch and the model events per (inst, page) -> (observations, info). The observations
    have the form of roles_i8.compose, so mark_shapes, roman.apply and pipeline.apply follow unchanged."""
    records = layout_auto.cell_values(raw)
    canonical = roles_i8.ranged(raw)
    best, units = decide(records, vlm, cfg)
    out = roles_i8.apply_roles(raw, records, best, canonical)
    return out, {'cells': len(records), 'cells_with_roles': sum(x is not None for x in best), 'units': units,
                 'range_labels': canonical, 'records': records, 'best': best}


def agrees(event, model_events, tau):
    """True when the model's output of the page holds an event with the same weekday, course and venue."""
    course, venue = norm(event['course']), norm(event['venue'])
    return any(m['weekday'] == event['weekday'] and similarity(course, norm(m['course'])) >= tau
               and similarity(venue, norm(m['venue'])) >= tau for m in model_events)


def agree(preds, vlm, tau):
    """H-agree: copies of the H predictions {(inst, page, condition): events}, accepted only where the model agrees."""
    return {k: [{**e, 'eligible': e['eligible'] and agrees(e, vlm.get((k[0], k[1]), []), tau)} for e in events]
            for k, events in preds.items()}
