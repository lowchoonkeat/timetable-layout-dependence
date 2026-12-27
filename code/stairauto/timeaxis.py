"""B time/weekday repair without an equal-interval assumption (iteration 5). Image readings only.

A slot row whose start and end are each read by a weighted majority and that fits its neighbours (start<end,
monotone, no overlap) is never changed. Only other rows are filled: from the same column of the other pages of the
batch (multi-page arms), else from an equal interval supported by at least three trusted rows of the page, else left
empty (the hard constraints then withhold the event). Weekdays likewise.
"""
from collections import Counter, defaultdict

from . import parse

MIN_EQUAL = 3


def vote(values, weights):
    """(winner, weighted share of all readers) - None readings count against every value."""
    total = defaultdict(float)
    for r in weights:
        if values.get(r) is not None:
            total[values[r]] += weights[r]
    if not total:
        return None, 0.0
    best = max(total, key=total.get)
    return best, total[best] / sum(weights.values())


def read_rows(page, weights):
    """Per slot row: (start, end, support, consistent)."""
    out = []
    for row in page.rows:
        s, ss = vote({r: (p or (None, None))[0] for r, p in row.items()}, weights['start'])
        e, es = vote({r: (p or (None, None))[1] for r, p in row.items()}, weights['end'])
        ok = ss > 0.5 and es > 0.5 and s < e
        out.append((s, e, min(ss, es), ok))
    return out


def trusted(rows):
    """{index: (start, end)} of consistent rows; of two rows that clash the less supported one is dropped."""
    keep = {i: r for i, r in enumerate(rows) if r[3]}
    while True:
        ids = sorted(keep)
        clash = Counter()
        for n, i in enumerate(ids):
            for j in ids[n + 1:]:
                if keep[i][1] > keep[j][0]:
                    clash[i] += 1
                    clash[j] += 1
        if not clash:
            return {i: (keep[i][0], keep[i][1]) for i in ids}
        del keep[max(clash, key=lambda i: (clash[i], -keep[i][2]))]


def fits(i, value, known):
    s, e = value
    return s < e and all((e <= v[0]) if j > i else (v[1] <= s) for j, v in known.items() if j != i)


def complete_rows(n, own, others):
    """own: trusted rows of the page; others: trusted rows of other pages with the same number of slots."""
    out = dict(own)
    durations = sorted(e - s for s, e in own.values())
    median = durations[len(durations) // 2] if durations else 0
    for i in range(n):
        if i in out:
            continue
        seen = Counter(o[i] for o in others if i in o)
        if seen:
            best = max(seen, key=lambda v: (seen[v], -abs(v[1] - v[0] - median)))
            if seen[best] >= 2 and seen[best] > 0.5 * sum(seen.values()) and fits(i, best, out):
                out[i] = best
    missing = [i for i in range(n) if i not in out]
    if missing and len(own) >= MIN_EQUAL:
        steps = {(s - i * (e - s), e - s) for i, (s, e) in own.items()}
        if len(steps) == 1:       # every trusted row of the page lies on one equal-interval axis
            t0, d = steps.pop()
            for i in missing:
                value = (t0 + i * d, t0 + (i + 1) * d)
                if 0 <= value[0] and value[1] <= 1440 and fits(i, value, out):
                    out[i] = value
    return out


def read_cols(page, weights):
    out = []
    for col in page.cols:
        d, share = vote(col, weights['weekday'])
        out.append((d, share > 0.5))
    return out


def complete_days(n, own, others):
    out = dict(own)
    offsets = Counter(d - i for i, d in own.items())
    best = offsets.most_common(1)
    for i in range(n):
        if i in out:
            continue
        if best and best[0][1] >= 2 and best[0][1] > 0.5 * len(own):
            day = i + best[0][0]
        else:
            seen = Counter(o[i] for o in others if i in o)
            day = None
            if seen:
                top, count = seen.most_common(1)[0]
                if count >= 2 and count > 0.5 * sum(seen.values()):
                    day = top
        if day is not None and 1 <= day <= 7 and day not in out.values():
            out[i] = day
    return out


def apply(pages, events, weights, pool):
    """pages: {key: arms2.Page}; events: {key: page_events(..., use_axis=False)} (changed in place);
    pool: {key: batch id}; pages with the same batch id and condition may support each other."""
    tw = {f: {r: weights[f][r] for r in weights[f] if not r.endswith('server')} for f in ('start', 'end', 'weekday')}
    rows = {k: read_rows(p, tw) for k, p in pages.items()}
    cols = {k: read_cols(p, tw) for k, p in pages.items()}
    own_rows = {k: trusted(r) for k, r in rows.items()}
    own_days = {k: {i: d for i, (d, ok) in enumerate(c) if ok} for k, c in cols.items()}
    groups = defaultdict(list)
    for k in pages:
        groups[pool[k], k[2]].append(k)
    for keys in groups.values():
        by_rows, by_cols = defaultdict(list), defaultdict(list)
        for k in keys:
            by_rows[len(rows[k])].append(k)
            by_cols[len(cols[k])].append(k)
        for k in keys:
            if not events[k]:
                continue
            times = complete_rows(len(rows[k]), own_rows[k], [own_rows[o] for o in by_rows[len(rows[k])] if o != k])
            days = complete_days(len(cols[k]), own_days[k], [own_days[o] for o in by_cols[len(cols[k])] if o != k])
            support = len(own_rows[k]) / max(1, len(rows[k]))
            day_support = len(own_days[k]) / max(1, len(cols[k]))
            for e in events[k]:
                r0, r1, col = e['raw']['r0'], e['raw']['r1'], e['raw']['col']
                start = times[r0][0] if r0 in times else None
                end = times[r1 - 1][1] if r1 - 1 in times else None
                day = days.get(col)
                new = (parse.hhmm(start), parse.hhmm(end))
                changed = int(new != (e['start'], e['end'])) + int(day != e['weekday'])
                e['start'], e['end'] = new
                e['weekday'] = day
                e['axis_support'], e['day_support'], e['time_changed'] = support, day_support, changed
                for field, value, table, index in (('start', start, 0, r0), ('end', end, 1, r1 - 1)):
                    reads = [(p or (None, None))[table] for p in pages[k].rows[index].values()]
                    e['agree_' + field] = sum(v == value for v in reads) / max(1, len(reads))
                reads = list(pages[k].cols[col].values())
                e['agree_day'] = sum(v == day for v in reads) / max(1, len(reads))
