"""Round 10, method S: choose between two field-role proposals by label-free consistency scores.

Proposals: the pipeline's own role assignment (roles_i8, "M4") and the assignment matched to the strings a
vision-language model returned (roles_vlm, "H"). Both act on the same cells and readings. The scores use only the
strings read from the images of the batch: no reference, school name, word list, room list or code format.

For a group of cells (the batch, or one cell template) and a proposal, over the cells where both proposals give roles
(v = the string in the proposed venue slot, c = the string in the proposed course slot):
  E  exclusivity  (same + 1) / (pairs + 2): pairs of cells on different pages, same weekday column, overlapping
                  time columns, same v; "same" = the two c agree
  U  reuse        share of cells whose v occurs with at least two different c
  S  short        share of v with at most 12 characters
  D  digit        share of v that contain a digit
  R  regular      share of v whose character-class shape is one of the three commonest
  K  coverage     share of ALL cells of the group to which the proposal gives a non-empty c and v
score = mean of the terms of the configuration. The higher score wins; a tie goes to the pipeline ("M4").
"""
import re
from collections import Counter, defaultdict

from . import layout_auto, roles_i8, roles_vlm
from .confusion import skeleton

SOURCES = ('M4', 'H')
SHORT = 12
SHAPES = 3


def shape(text):
    """Character classes with runs collapsed: 'AB-12' -> 'a-9'."""
    out = re.sub(r'[^\W\d_]+', 'a', text.strip())
    return re.sub(r'\s+', ' ', re.sub(r'\d+', '9', out))


def proposals(raw, vlm, margin, h_config):
    """-> (records, {source: assignment or None per record}, template index per record, info)."""
    records = layout_auto.cell_values(raw)
    m4, info = roles_i8.assign(records, margin)
    h, units = roles_vlm.decide(records, vlm, h_config)
    where = [-1 if w is None else w for w in info['template_of']]
    return records, {'M4': m4, 'H': h}, where, {'M4': info, 'H_units': units}


def _strings(record, roles):
    return record['value'].get(roles['course'], ''), record['value'].get(roles['venue'], '')


def terms(records, best, members, common):
    """Term values of one proposal on one group. common: members where both proposals give roles."""
    rows = []
    for i in common:
        c, v = _strings(records[i], best[i])
        if skeleton(c) and skeleton(v):
            rows.append((records[i], skeleton(c), skeleton(v), v))
    filled = 0
    for i in members:
        if best[i] is not None:
            c, v = _strings(records[i], best[i])
            filled += bool(skeleton(c) and skeleton(v))
    out = {'K': filled / max(1, len(members)), 'n': len(rows)}
    if not rows:
        return {**out, 'E': 0.0, 'U': 0.0, 'S': 0.0, 'D': 0.0, 'R': 0.0}
    groups = defaultdict(list)
    courses = defaultdict(set)
    for r, c, v, _ in rows:
        groups[r['cond'], r['col'], v].append((r, c))
        courses[v].add(c)
    same = pairs = 0
    for g in groups.values():
        for i, (a, x) in enumerate(g):
            for b, y in g[i + 1:]:
                if a['page'] != b['page'] and a['r0'] < b['r1'] and b['r0'] < a['r1']:
                    pairs += 1
                    same += layout_auto.same(x, y)
    venues = [raw.strip() for *_, raw in rows]
    shapes = Counter(map(shape, venues))
    top = {s for s, _ in shapes.most_common(SHAPES)}
    out['E'] = (same + 1) / (pairs + 2)
    out['U'] = sum(len(courses[v]) >= 2 for _, _, v, _ in rows) / len(rows)
    out['S'] = sum(len(x) <= SHORT for x in venues) / len(venues)
    out['D'] = sum(any(ch.isdigit() for ch in x) for x in venues) / len(venues)
    out['R'] = sum(shape(x) in top for x in venues) / len(venues)
    return out


def select(records, props, where, cfg):
    """cfg: group 'batch' | 'template'; terms: letters of EUSDRK; fallback: cells the winner does not cover take the
    other proposal; withhold: a group whose best score is below it gives no output.
    -> (assignment or None per record, source per record, decisions)."""
    groups = defaultdict(list)
    for i in range(len(records)):
        groups[0 if cfg['group'] == 'batch' else where[i]].append(i)
    best, source, decisions = [None] * len(records), [None] * len(records), []
    for key in sorted(groups):
        members = groups[key]
        have = [s for s in SOURCES if any(props[s][i] is not None for i in members)]
        common = [i for i in members if all(props[s][i] is not None for s in SOURCES)]
        values, score = {}, {}
        for s in have:
            mine = common if common else [i for i in members if props[s][i] is not None]
            values[s] = terms(records, props[s], members, mine)
            score[s] = sum(values[s][t] for t in cfg['terms']) / len(cfg['terms'])
        winner = max(have, key=lambda s: (score[s], s == 'M4')) if have else None
        if winner and score[winner] < cfg.get('withhold', 0.0):
            winner = None
        differ = sum(_strings(records[i], props['M4'][i]) != _strings(records[i], props['H'][i]) for i in common)
        decisions.append({'group': key, 'cells': len(members), 'common': len(common), 'differ': differ,
                          'chosen': winner, 'score': score, 'terms': values})
        if winner is None:
            continue
        other = 'H' if winner == 'M4' else 'M4'
        for i in members:
            if props[winner][i] is not None:
                best[i], source[i] = props[winner][i], winner
            elif cfg.get('fallback') and props[other][i] is not None:
                best[i], source[i] = props[other][i], other
    return best, source, decisions
