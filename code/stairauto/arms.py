"""Arms M0-M3 and gate features. Inputs are observations only; no truth is visible here."""
import math
import re
from collections import Counter, defaultdict

from . import config, parse, readers
from .confusion import CONFUSABLE, compatible, distance, key, roman_tail, skeleton

N = len(config.READERS)


def readings(obs):
    """Parse every reader's view of one page."""
    rows, cols = [], []
    for cell in obs['times']:
        rows.append({r: parse.parse_times(' '.join(readers.lines_of(cell, r)), obs.get('pm_below', 0))
                     for r in config.READERS})
    for cell in obs['header']:
        cols.append({r: parse.parse_day(' '.join(readers.lines_of(cell, r))) for r in config.READERS})
    events = []
    for cell in obs['events']:
        ev = {'box': cell.get('box'), 'col': cell['col'], 'r0': cell['r0'], 'r1': cell['r1'], 'sharp': cell['sharp'],
              'height': sorted([b[3] - b[1] for b in cell['lines'] if b] or [0])[len([b for b in cell['lines'] if b]) // 2],
              'half': cell.get('half'),
              'course': {}, 'venue': {}, 'conf': {'course': {}, 'venue': {}}}
        for r in config.READERS:
            lines = readers.lines_of(cell, r)
            ev['course'][r] = ' '.join(x for x in lines[:-1] if x).strip()
            ev['venue'][r] = lines[-1].strip() if lines else ''
        for m in config.REC_MODELS:
            rec = cell['rec'][m]
            ev['conf']['course']['rec_' + m] = min((c for _, c, _ in rec[:-1]), default=0.0)
            ev['conf']['venue']['rec_' + m] = rec[-1][1] if rec else 0.0
        events.append(ev)
    return rows, cols, events


def vote(values, weights, conf=None):
    """Weighted majority on the whitespace-free key. weights: reader -> dev log-odds, in dev rank order."""
    groups, total = defaultdict(list), defaultdict(float)
    for r in weights:
        if values[r]:
            k = key(values[r])
            groups[k].append(values[r])
            total[k] += weights[r] * (0.5 + 0.5 * conf[r] if conf and r in conf else 1.0)
    if not groups:
        return ''
    best = max(total, key=total.get)
    forms = Counter(groups[best])
    return max(forms, key=lambda f: (forms[f], f.count(' ')))


def vote_value(values, weights):
    total = defaultdict(float)
    for r in weights:
        if values[r] is not None:
            total[values[r]] += weights[r]
    return max(total, key=total.get) if total else None


def fit_axis(rows):
    """Equal-interval, monotone time axis supported by the most row labels (all readers)."""
    best, best_fit = (0, 0), None
    hypotheses = {(p[0] - i * d, d) for i, row in enumerate(rows) for p in row.values() if p
                  for d in (30, 45, 60, 90, 120)}
    for t0, d in sorted(hypotheses):
        matched = [sum(1 for p in row.values() if p and (p[0] == t0 + i * d) + (p[1] == t0 + (i + 1) * d))
                   for i, row in enumerate(rows)]
        score = (sum(m > 0 for m in matched), sum(sum((p[0] == t0 + i * d) + (p[1] == t0 + (i + 1) * d)
                 for p in row.values() if p) for i, row in enumerate(rows)))
        if score > best:
            best, best_fit = score, (t0, d)
    if best_fit is None or best[0] < 3:
        return None, 0.0
    return best_fit, best[0] / len(rows)


def fit_days(cols):
    offsets = Counter(v - i for i, col in enumerate(cols) for v in col.values() if v is not None)
    if not offsets:
        return None, 0.0
    off, count = offsets.most_common(1)[0]
    return off, count / sum(offsets.values())


def page_events(obs, weights, primary, use_votes, use_axis):
    """Predictions for one page before vocabulary repair."""
    if not obs['layout_ok']:
        return []
    rows, cols, events = readings(obs)
    axis, axis_support = fit_axis(rows) if use_axis else (None, 0.0)
    day_off, day_support = fit_days(cols) if use_axis else (None, 0.0)
    out = []
    for ev in events:
        r0, r1, col = ev['r0'], ev['r1'], ev['col']
        if r1 > len(rows) or col >= len(cols):
            continue
        sv = {r: (rows[r0][r] or (None, None))[0] for r in config.READERS}
        ev_ = {r: (rows[r1 - 1][r] or (None, None))[1] for r in config.READERS}
        dv = {r: cols[col][r] for r in config.READERS}
        if use_votes:
            course = vote(ev['course'], weights['course'], ev['conf']['course'])
            venue = vote(ev['venue'], weights['venue'], ev['conf']['venue'])
            start = vote_value(sv, weights['start'])
            end, day = vote_value(ev_, weights['end']), vote_value(dv, weights['weekday'])
        else:
            course, venue = ev['course'][primary], ev['venue'][primary]
            start, end, day = sv[primary], ev_[primary], dv[primary]
        time_changed = 0
        if axis:
            s, e = axis[0] + r0 * axis[1], axis[0] + r1 * axis[1]
            if 0 <= s < e <= 1440:
                time_changed = int((s, e) != (start, end))
                start, end = s, e
        if day_off is not None and 1 <= col + day_off <= 7:
            time_changed += int(day != col + day_off)
            day = col + day_off
        out.append({'box': ev['box'], 'course': course, 'venue': venue, 'weekday': day,
                    'start': parse.hhmm(start), 'end': parse.hhmm(end),
                    'raw': ev, 'agree_start': sum(v == start for v in sv.values()) / N,
                    'agree_end': sum(v == end for v in ev_.values()) / N,
                    'agree_day': sum(v == day for v in dv.values()) / N,
                    'axis_support': axis_support, 'day_support': day_support, 'time_changed': time_changed,
                    'page_sharp': obs['sharpness'], 'repaired': {'course': 0, 'venue': 0}})
    return out


class Vocabulary:
    """Soft support of each string over all unlabelled pages of one institution."""

    def __init__(self, pages, field, weights):
        total = sum(weights.values())
        self.share = {r: w / total for r, w in weights.items()}
        self.support, self.forms = Counter(), defaultdict(Counter)
        for events in pages:
            for e in events:
                for r, v in e['raw'][field].items():
                    if v:
                        self.support[key(v)] += self.share[r]
                        self.forms[key(v)][v] += self.share[r]

    def form(self, k):
        return max(self.forms[k], key=lambda f: (self.forms[k][f], f.count(' ')))

    def other(self, k, event, field):
        """Support of k excluding the given event's own readings."""
        own = sum(self.share[r] for r, v in event['raw'][field].items() if v and key(v) == k)
        return max(0.0, self.support.get(k, 0.0) - own)


def repair(event, field, vocab):
    """Repair only what OCR noise can explain.

    Sources may contain stable spelling variants of the same item (e.g. a typo printed on some pages);
    those must survive. So the target must have been read in this very cell, and the cell's readers
    must not agree strongly on the current value (< 75% of the weighted votes when both strings differ
    only by confusable characters, < 50% otherwise).
    """
    value = event[field]
    if not value:
        return value
    k = key(value)
    mine = vocab.other(k, event, field)
    own = defaultdict(float)
    for r, v in event['raw'][field].items():
        if v:
            own[key(v)] += vocab.share[r]
    best, best_score = None, 0.0
    for u, total in vocab.support.items():
        if u == k or total < 1.0:
            continue
        support = vocab.other(u, event, field)
        if support < mine + 0.5 or support < 1.5 * mine:
            continue
        target = vocab.form(u)
        if not compatible(value, target, field):
            continue
        pure = skeleton(value) == skeleton(target)
        if u not in own or own.get(k, 0.0) >= (0.75 if pure else 0.5):
            continue
        d = distance(value, target)
        if d > (max(1.0, min(3.0, 0.15 * len(k))) if not pure else 3.0):
            continue
        score = support / (0.3 + d)
        if score > best_score:
            best, best_score = target, score
    return value if best is None else best


_CODE = re.compile(r'^(\S{1,3})-(\d{1,3})$')
_AS_LETTER = str.maketrans('0158', 'OISB')


def letter_prefix_share(vocab):
    """Among room codes shaped X-number, the support share whose prefix X is purely alphabetic."""
    total = alpha = 0.0
    for k, support in vocab.support.items():
        m = _CODE.match(k)
        if m:
            total += support
            alpha += support * m[1].isalpha()
    return alpha / total if total >= 5 else 0.0


def apply_format_regularity(event, vocab, share):
    """If the institution's room codes are overwhelmingly letter-number, read a digit prefix as a letter."""
    m = _CODE.match(event['venue'])
    if m and share >= 0.8 and not m[1].isalpha():
        prefix = m[1].translate(_AS_LETTER)
        if prefix.isalpha():
            return f'{prefix}-{m[2]}'
    return event['venue']


def apply_vocabulary(pages, weights):
    """pages: list of event lists for ONE institution under ONE condition. Mutates them."""
    vocabs = {f: Vocabulary(pages, f, weights[f]) for f in ('course', 'venue')}
    share = letter_prefix_share(vocabs['venue'])
    for events in pages:
        for e in events:
            for f, vocab in vocabs.items():
                new = repair(e, f, vocab)
                if f == 'venue':
                    new = apply_format_regularity(dict(e, venue=new), vocab, share)
                e['repaired'][f] = int(' '.join(new.split()) != ' '.join(e[f].split()))
                e[f] = new
    return vocabs


def complete(e):
    return bool(e['course'] and e['venue'] and e['weekday'] and e['start'] and e['end'])


def constraints(events):
    """S01, T01, C01 for one page: list of bools (True = passes all)."""
    ok = [complete(e) and e['start'] < e['end'] for e in events]
    for i, a in enumerate(events):
        for j in range(i + 1, len(events)):
            b = events[j]
            halves = (a.get('raw') or {}).get('half'), (b.get('raw') or {}).get('half')
            if all(halves) and halves[0] != halves[1]:
                continue  # top/bottom halves of one slot are alternative groups, not a clash
            if (complete(a) and complete(b) and a['weekday'] == b['weekday']
                    and max(a['start'], b['start']) < min(a['end'], b['end'])):
                ok[i] = ok[j] = False
    return ok


def run_arm(observations, weights, primary, *, votes, use_a, use_b, single_page=False):
    """Returns {(inst,page,condition): [event]} with 'eligible' (hard gate) and features."""
    pages, pool = {}, {}
    for obs in observations:
        k = (obs['inst'], obs['page'], obs['condition'])
        # which pages share a vocabulary: one page only, or the split's declared group (default: institution)
        pool[k] = (obs['inst'], obs['page']) if single_page else obs.get('vocab_group', obs['inst'])
        pages[(obs['inst'], obs['page'], obs['condition'])] = page_events(obs, weights, primary, votes, use_b)
    vocabs = {}
    if use_a:
        groups = defaultdict(list)
        for k, events in pages.items():
            groups[(pool[k], k[2])].append(events)
        vocabs = {g: apply_vocabulary(p, weights) for g, p in groups.items()}
    for k, events in pages.items():
        flags = constraints(events) if use_b else [complete(e) for e in events]
        for e, ok in zip(events, flags):
            e['eligible'] = ok
            e['features'] = features(e, events, vocabs.get((pool[k], k[2])), use_b)
    return pages


def features(e, page, vocabs, use_b):
    f = []
    raw = e['raw']
    for field in ('course', 'venue'):
        value = e[field]
        k = key(value)
        got = [v for v in raw[field].values() if v]
        f.append(sum(key(v) == k for v in got) / N)
        f.append(sum(' '.join(v.split()) == ' '.join(value.split()) for v in got) / N)
        f.append(len({key(v) for v in got}) / N)
        f.append(len(got) / N)
        for r, c in raw['conf'][field].items():
            f.append(c if raw[field][r] and key(raw[field][r]) == k else 0.0)
        f.append(sum(c in CONFUSABLE for c in value) / max(1, len(value)))
        f.append(min(len(value), 50) / 50)
        f.append(float(bool(roman_tail(value))))
    f += [e['agree_start'], e['agree_end'], e['agree_day']]
    f += [math.log1p(e['page_sharp']) / 10, math.log1p(raw['sharp']) / 10, raw['height'] / 30]
    if vocabs:
        for field in ('course', 'venue'):
            vocab, value = vocabs[field], e[field]
            k = key(value)
            mine = vocab.other(k, e, field) if value else 0.0
            near, near_support = 5.0, 0.0
            for u in vocab.support:
                if u != k and vocab.support[u] >= 0.6 and abs(len(u) - len(k)) <= 4:
                    d = distance(k, u)
                    if d < near:
                        near, near_support = d, vocab.support[u]
            f += [math.log1p(mine), float(mine < 0.5), near / 5, math.log1p(near_support),
                  mine / (mine + near_support + 1e-9), e['repaired'][field]]
    if use_b:
        gap = 600
        for o in page:
            if o is not e and o['weekday'] == e['weekday'] and all((o['start'], o['end'], e['start'], e['end'])):
                minutes = lambda t: int(t[:2]) * 60 + int(t[3:])
                gap = min(gap, max(0, max(minutes(o['start']) - minutes(e['end']),
                                          minutes(e['start']) - minutes(o['end']))))
        f += [e['axis_support'], e['day_support'], e['time_changed'] / 2, gap / 600]
    return f
