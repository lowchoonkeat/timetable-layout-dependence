"""Round-2 arms: A = cross-page noisy channel, B = cross-page time/room constraints. No reference data here."""
import math
import re
from collections import Counter, defaultdict

from . import arms, config, parse
from .channel import key, surface
from .confusion import compatible, distance, skeleton

TEXT = ('course', 'venue')
DEFAULT = dict(lam=0.5, beta=1.0, gamma=1.0, comp=1, agree=0.0, conf=0.0, pair=0.0, over=0.0)
FRAG = False      # iteration 6: append the four fragment features to every event
AXIS = None            # replacement of the B time/weekday repair (iteration 5: timeaxis.apply); None = arms.fit_axis
KAPPA_VOTE = 3.0       # M2b: weight of the reader vote share against the B factors
_CODE = re.compile(r'^([A-Za-z0-9|!]{1,3})-([A-Za-z0-9|!]{1,3})(-[A-Za-z0-9])?$')
_AS_LETTER = str.maketrans('0158|!', 'OISBII')
_AS_DIGIT = str.maketrans('OoIl|!SBZ', '001111582')


def lines_of(cell, reader):
    kind, name = reader.split('_', 1)
    return cell['win'][name] if kind == 'win' else [x[0] for x in cell['rec'][name]]


_TITLE = re.compile(r'^[A-Za-z]{2,}-(VF-)?')


def bare(text):
    """Teacher string without a department prefix such as XX- or XX-VF-."""
    return skeleton(_TITLE.sub('', text.strip()))


def strip_teacher_tail(line, teachers):
    """Remove trailing words that spell a teacher seen as a centred line elsewhere."""
    words = line.split()
    for i in range(1, len(words)):
        head = ' '.join(words[:i])
        if len(skeleton(head)) >= 6 and is_teacher(' '.join(words[i:]), teachers):
            return head
    return line


def is_teacher(line, teachers):
    k = bare(line)
    return len(k) >= 6 and any(abs(len(k) - len(t)) <= 3 and distance(k, t) <= max(1.0, 0.15 * len(t))
                               for t in teachers)


def teacher_strings(observations):
    """Strings printed as centred non-course lines in at least two different cells."""
    cells = defaultdict(set)
    for o in observations:
        for n, c in enumerate(o['events']):
            for text, centred in c.get('other', []):
                if centred and len(bare(text)) >= 6:
                    cells[bare(text)].add((o['inst'], o['page'], n))
    return {k for k, v in cells.items() if len(v) >= 2}


class Page:
    """Round-1 style parsing of one page image for an arbitrary reader list."""

    def __init__(self, obs, readers_, teachers):
        self.obs, self.rows, self.cols, self.cells = obs, [], [], []
        if not obs['layout_ok']:
            return
        time_readers = [r for r in config.READERS if r in readers_]
        for cell in obs['times']:
            self.rows.append({r: parse.parse_times(' '.join(arms.readers.lines_of(cell, r)), obs.get('pm_below', 0))
                              for r in time_readers})
        for cell in obs['header']:
            self.cols.append({r: parse.parse_day(' '.join(arms.readers.lines_of(cell, r))) for r in time_readers})
        for cell in obs['events']:
            heights = sorted(b[3] - b[1] for b in cell['lines'] if b) or [0]
            ev = {'box': cell.get('box'), 'col': cell['col'], 'r0': cell['r0'], 'r1': cell['r1'],
                  'sharp': cell['sharp'], 'height': heights[len(heights) // 2], 'half': cell.get('half'),
                  'frag': cell.get('frag'),
                  'course': {}, 'venue': {}, 'clean': {}, 'conf': {'course': {}, 'venue': {}}}
            for r in readers_:
                lines = lines_of(cell, r)
                body = [x for x in lines[:-1] if x]
                ev['course'][r] = ' '.join(body).strip()
                while teachers and len(body) > 1 and is_teacher(body[-1], teachers):
                    body = body[:-1]
                if teachers and body:
                    body = body[:-1] + [strip_teacher_tail(body[-1], teachers)]
                ev['clean'][r] = ' '.join(body).strip()
                ev['venue'][r] = lines[-1].strip() if lines else ''
                kind, name = r.split('_', 1)
                if kind == 'rec':
                    rec = cell['rec'][name]
                    ev['conf']['course'][r] = min((x[1] for x in rec[:-1]), default=0.0)
                    ev['conf']['venue'][r] = rec[-1][1] if rec else 0.0
            self.cells.append(ev)


def text_of(ev, field, r, use_a):
    return ev['clean'][r] if use_a and field == 'course' else ev[field][r]


def page_events(page, weights, primary, use_votes, use_axis):
    """Events with time/day fields; text fields are the round-1 vote (or the primary reader)."""
    if not page.cells:
        return []
    readers_ = list(weights['course'])
    time_readers = [r for r in readers_ if r in config.READERS]
    primary_time = primary if primary in config.READERS else time_readers[0]
    axis, axis_support = arms.fit_axis(page.rows) if use_axis else (None, 0.0)
    day_off, day_support = arms.fit_days(page.cols) if use_axis else (None, 0.0)
    tw = {f: {r: weights[f][r] for r in time_readers} for f in ('start', 'end', 'weekday')}
    out = []
    for ev in page.cells:
        r0, r1, col = ev['r0'], ev['r1'], ev['col']
        if r1 > len(page.rows) or col >= len(page.cols):
            continue
        sv = {r: (page.rows[r0][r] or (None, None))[0] for r in time_readers}
        ev_ = {r: (page.rows[r1 - 1][r] or (None, None))[1] for r in time_readers}
        dv = {r: page.cols[col][r] for r in time_readers}
        if use_votes:
            course = arms.vote(ev['course'], weights['course'], ev['conf']['course'])
            venue = arms.vote(ev['venue'], weights['venue'], ev['conf']['venue'])
            start = arms.vote_value(sv, tw['start'])
            end, day = arms.vote_value(ev_, tw['end']), arms.vote_value(dv, tw['weekday'])
        else:
            course, venue = ev['course'][primary], ev['venue'][primary]
            start, end, day = sv[primary_time], ev_[primary_time], dv[primary_time]
        changed = 0
        if axis:
            s, e = axis[0] + r0 * axis[1], axis[0] + r1 * axis[1]
            if 0 <= s < e <= 1440:
                changed = int((s, e) != (start, end))
                start, end = s, e
        if day_off is not None and 1 <= col + day_off <= 7:
            changed += int(day != col + day_off)
            day = col + day_off
        n = len(time_readers)
        out.append({'box': ev['box'], 'course': course, 'venue': venue, 'weekday': day,
                    'start': parse.hhmm(start), 'end': parse.hhmm(end), 'raw': ev,
                    'agree_start': sum(v == start for v in sv.values()) / n,
                    'agree_end': sum(v == end for v in ev_.values()) / n,
                    'agree_day': sum(v == day for v in dv.values()) / n,
                    'axis_support': axis_support, 'day_support': day_support, 'time_changed': changed,
                    'page_sharp': page.obs['sharpness'], 'repaired': {'course': 0, 'venue': 0}})
    return out


def shape(k):
    return ''.join('L' if c.isalpha() else 'D' if c.isdigit() else c for c in k)


def code_variants(k):
    """Confusable re-readings of a room code (prefix as letters, number as digits and vice versa)."""
    m = _CODE.match(k)
    if not m:
        return []
    a, b, tail = m[1], m[2], m[3] or ''
    out = {f'{p}-{n}{tail}' for p in (a, a.translate(_AS_LETTER)) for n in (b, b.translate(_AS_DIGIT))}
    return [v for v in out if v != k]


def _bigrams(k):
    s = skeleton(k)
    return {s[i:i + 2] for i in range(len(s) - 1)} or {s}


class Field:
    """Cells of one field over one vocabulary pool: candidate strings, likelihoods and the EM prior."""

    def __init__(self, cells, field, channel, weights):
        """cells: list of event dicts (their raw readings are used)."""
        self.field, self.channel = field, channel
        total = sum(weights.values())
        self.share = {r: w / total for r, w in weights.items()}
        self.cells = cells
        self.reads = []
        forms, count = defaultdict(Counter), Counter()
        for e in cells:
            own = {}
            for r in weights:
                text = surface(text_of(e['raw'], field, r, True))
                own[r] = key(text)
                if own[r]:
                    forms[own[r]][text] += self.share[r]
                    count[own[r]] += self.share[r]
            self.reads.append(own)
        self.forms = forms
        vocab = [k for k, c in count.items() if c >= 0.35]
        self.index = {k: _bigrams(k) for k in vocab}
        self.near = {}
        self.cands, self.completion, self.lik = [], [], []
        for own in self.reads:
            keys = sorted({k for k in own.values() if k})
            cands = set(keys)
            for k in keys:
                cands.update(self._near(k))
                if field == 'venue':
                    cands.update(code_variants(k))
                else:
                    tail = re.search(r'[Il|1!]{1,3}$', k)
                    if tail:
                        cands.add(k[:tail.start()] + 'I' * len(tail[0]))
            values = [k for k in own.values() if k]
            if len(values) >= 3 and len(set(values)) == 1:  # unanimous: only confusable characters may change
                cands = {c for c in cands if skeleton(c) == skeleton(values[0])}
            self.cands.append(sorted(cands))
        self.count = count

    def _near(self, k):
        """Vocabulary entries compatible with a reading (legitimate neighbours are excluded)."""
        out = self.near.get(k)
        if out is None:
            grams = _bigrams(k)
            out = []
            for u, other in self.index.items():
                if u == k or abs(len(u) - len(k)) > 4:
                    continue
                if 2 * len(grams & other) < 0.5 * (len(grams) + len(other)) and len(k) > 6:
                    continue
                if compatible(k, u, self.field) and distance(k, u) <= max(2.0, 0.15 * len(k)):
                    out.append(u)
            self.near[k] = out
        return out

    def likelihoods(self):
        if not self.lik:
            for own, cands in zip(self.reads, self.cands):
                self.lik.append([sum(self.channel.loglik(r, self.field, c, own[r]) for r in own) for c in cands])

    def shape_logp(self, soft):
        counts = Counter()
        for k, c in soft.items():
            counts[shape(k)] += c
        total = sum(counts.values())
        return lambda k: math.log((counts.get(shape(k), 0.0) + 0.5) / (total + 0.5 * (len(counts) + 1)))

    def scores(self, params, iterations=4):
        """Per cell: {candidate: unnormalised log posterior}, the prior leaving the cell's own mass out."""
        self.likelihoods()
        soft = Counter(self.count)
        group = (skeleton if self.field == 'venue' else lambda k: k)
        for it in range(iterations + 1):
            mass = Counter()
            for k, c in soft.items():
                mass[group(k)] += c
            fmt = self.shape_logp(soft) if self.field == 'venue' else None
            new, results = Counter(), []
            previous = self.last if it else None
            for n, (cands, lik) in enumerate(zip(self.cands, self.lik)):
                if not cands:
                    results.append({})
                    continue
                own = defaultdict(float)
                if previous:
                    for c, p in previous[n].items():
                        own[group(c)] += p
                else:
                    for r, k in self.reads[n].items():
                        if k:
                            own[group(k)] += self.share[r]
                s = {}
                for c, l in zip(cands, lik):
                    prior = math.log(max(0.0, mass.get(group(c), 0.0) - own.get(group(c), 0.0)) + 0.1)
                    s[c] = params['lam'] * l + params['beta'] * prior
                    if fmt:
                        s[c] += params['gamma'] * fmt(c)
                results.append(s)
            self.last = [softmax(s) for s in results]
            for p in self.last:
                for c, v in p.items():
                    new[c] += v
            soft = new
        self.mass, self.group = mass, group
        return results

    def completions(self):
        """Overprinted / truncated courses: the reliably read prefix matches exactly one known course."""
        out = {}
        for n, own in enumerate(self.reads):
            values = [skeleton(k) for k in own.values() if k]
            if len(values) < 2:
                continue
            mine = Counter()
            for r, k in own.items():
                if k:
                    mine[k] += self.share[r]
            if any(self.count[k] - mine[k] >= 1.0 for k in mine):
                continue  # some reading of this cell is well supported elsewhere
            need = max(2, math.ceil(0.6 * len(values)))
            prefix = ''
            for v in values:
                for i in range(len(v), len(prefix), -1):
                    if sum(u.startswith(v[:i]) for u in values) >= need:
                        prefix = v[:i]
                        break
            if len(prefix) < 10:
                continue
            found = [k for k in self.index if self.count[k] - mine[k] >= 1.5 and skeleton(k).startswith(prefix)]
            if len({skeleton(k) for k in found}) == 1:
                out[n] = max(found, key=lambda k: self.count[k])
        return out

    def form(self, k):
        if k in self.forms:
            # OCR drops spaces far more often than it adds them: among reasonably supported forms take the
            # most spaced one (iteration 4; chosen on S dev, where the most frequent form lost word spaces)
            floor = 0.25 * max(self.forms[k].values())
            return max((f for f, v in self.forms[k].items() if v >= floor),
                       key=lambda f: (f.count(' '), self.forms[k][f]))
        # a string never read verbatim (confusable variant): borrow the spacing of a read sibling
        for u, forms in self.forms.items():
            if len(u) == len(k) and skeleton(u) == skeleton(k):
                chars = iter(k)
                return ''.join(next(chars) if c != ' ' else ' ' for c in max(forms, key=forms.get))
        return k


def softmax(s):
    if not s:
        return {}
    top = max(s.values())
    e = {k: math.exp(max(-60.0, v - top)) for k, v in s.items()}
    z = sum(e.values())
    return {k: v / z for k, v in e.items()}


def vote_scores(e, field, weights):
    """B-only arm: candidates are this cell's readings, scored by the weighted vote share."""
    total = Counter()
    forms = defaultdict(Counter)
    for r, w in weights.items():
        text = e['raw'][field][r]
        if text:
            k = ''.join(text.split())
            conf = e['raw']['conf'][field].get(r)
            total[k] += w * (0.5 + 0.5 * conf if conf is not None else 1.0)
            forms[k][text] += 1
    z = sum(total.values()) or 1.0
    return ({k: KAPPA_VOTE * math.log(v / z + 0.01) for k, v in total.items()},
            {k: max(f, key=lambda x: (f[x], x.count(' '))) for k, f in forms.items()})


def physical_room(venue):
    k = key(venue)
    return k if any(c.isdigit() for c in k) or 'lab' in k.lower() else ''


def _overlap(a, b):
    return all((a['start'], a['end'], b['start'], b['end'])) and max(a['start'], b['start']) < min(a['end'], b['end'])


class Room:
    """R1: who else (other pages) uses a room at a time; R2: how often a course occurs on a page."""

    def __init__(self, pages):
        self.slots = defaultdict(list)     # (room, weekday) -> [(page, event)]
        for pid, events in pages.items():
            for e in events:
                if physical_room(e['venue']) and e['weekday'] and not e['raw']['half']:
                    self.slots[physical_room(e['venue']), e['weekday']].append((pid, e))

    def usage(self, pid, e, room, course):
        agree = conflict = 0
        if room and e['weekday'] and not e['raw']['half']:
            mine = skeleton(course)
            for other_pid, o in self.slots.get((room, e['weekday']), ()):
                if other_pid == pid or physical_room(o['venue']) != room or not _overlap(e, o):
                    continue
                theirs = skeleton(o['course'])
                if theirs == mine or distance(mine, theirs) <= 0.15 * max(len(mine), 1):
                    agree += 1
                else:
                    conflict += 1
        return agree, conflict

    def move(self, pid, e, old, new):
        if old != new and e['weekday'] and not e['raw']['half']:
            if physical_room(old):
                self.slots[physical_room(old), e['weekday']] = [
                    x for x in self.slots[physical_room(old), e['weekday']] if x[1] is not e]
            if physical_room(new):
                self.slots[physical_room(new), e['weekday']].append((pid, e))


def joint(pages, tables, params, sweeps=2):
    """pages: {pid: events}; tables: {field: [({candidate: score}, {candidate: form}) per event]} in
    iteration order. Picks each text field by coordinate ascent with the B factors."""
    flat = [(pid, e) for pid, events in pages.items() for e in events]
    for n, (pid, e) in enumerate(flat):
        for f in TEXT:
            s, forms = tables[f][n]
            if s:
                best = max(s, key=s.get)
                e[f] = forms[best]
    use_b = any(params[k] for k in ('agree', 'conf', 'pair', 'over'))
    final = {f: [t[0] for t in tables[f]] for f in TEXT}
    if use_b:
        rooms = Room(pages)
        for _ in range(sweeps):
            for n, (pid, e) in enumerate(flat):
                for f in ('course', 'venue'):
                    s, forms = tables[f][n]
                    if len(s) < 1:
                        continue
                    names = Counter(skeleton(o['course']) for o in pages[pid] if o is not e) if f == 'course' else None
                    adjusted = {}
                    for c, v in s.items():
                        room = physical_room(forms[c] if f == 'venue' else e['venue'])
                        agree, conflict = rooms.usage(pid, e, room, forms[c] if f == 'course' else e['course'])
                        v += params['agree'] * min(agree, 2) - params['conf'] * min(conflict, 2)
                        if names is not None:
                            k = names.get(skeleton(forms[c]), 0)
                            v += params['pair'] * (k == 1) - params['over'] * (k >= 3)
                        adjusted[c] = v
                    best = max(adjusted, key=adjusted.get)
                    if f == 'venue':
                        rooms.move(pid, e, e['venue'], forms[best])
                    e[f] = forms[best]
                    final[f][n] = adjusted
    return flat, final


class Run:
    """One arm over a set of observations. Candidate tables are built once; decode() applies weights."""

    def __init__(self, observations, weights, primary, channel, *, votes, use_a, use_b, single_page=False,
                 teachers=None):
        self.use_a, self.use_b = use_a, use_b
        self.weights = weights
        readers_ = list(weights['course'])
        if teachers is None:
            teachers = teacher_strings(observations) if use_a else set()
        self.pages, pool, parsed = {}, {}, {}
        for obs in observations:
            k = (obs['inst'], obs['page'], obs['condition'])
            pool[k] = (obs['inst'], obs['page']) if single_page else obs.get('vocab_group', obs['inst'])
            parsed[k] = Page(obs, readers_, teachers)
            self.pages[k] = page_events(parsed[k], weights, primary, votes, use_b and AXIS is None)
        if use_b and AXIS is not None:
            AXIS(parsed, self.pages, weights, pool)
        self.groups = defaultdict(list)
        for k in self.pages:
            self.groups[pool[k], k[2]].append(k)
        self.base = {k: [(e['course'], e['venue']) for e in ev] for k, ev in self.pages.items()}
        self.fields = {}
        if use_a:
            for g, keys in self.groups.items():
                cells = [e for k in keys for e in self.pages[k]]
                self.fields[g] = {f: Field(cells, f, channel, weights[f]) for f in TEXT}
        self._posterior = {}

    def decode(self, params):
        """Fill the text fields (arms with A and/or B) and eligibility + features."""
        for g, keys in self.groups.items():
            pages = {k: self.pages[k] for k in keys}
            flat = [(k, i) for k in keys for i in range(len(self.pages[k]))]
            for k in keys:
                for e, (c, v) in zip(self.pages[k], self.base[k]):
                    e['course'], e['venue'] = c, v
            completion, tables = {}, {}
            if self.use_a:
                for f in TEXT:
                    field = self.fields[g][f]
                    cached = (g, f, params['lam'], params['beta'], params['gamma'] if f == 'venue' else 0)
                    if cached not in self._posterior:
                        scores = field.scores(params)
                        self._posterior[cached] = scores, field.mass, field.group
                    scores, mass, group = self._posterior[cached]
                    field.mass, field.group = mass, group
                    scores = [dict(s) for s in scores]
                    if f == 'course' and params['comp']:
                        completion = field.completions()
                        for n, c in completion.items():
                            scores[n] = {**scores[n], c: max(scores[n].values(), default=0.0) + 5.0}
                    tables[f] = [(s, {c: field.form(c) for c in s}) for s in scores]
            elif self.use_b:
                for f in TEXT:
                    tables[f] = [vote_scores(e, f, self.weights[f]) for k in keys for e in self.pages[k]]
            if tables:
                _, final = joint(pages, tables, params)
                rooms = Room(pages)
            else:
                rooms = None
            for n, (k, i) in enumerate(flat):
                e = self.pages[k][i]
                info = e['info'] = {}
                for f in TEXT:
                    e['repaired'][f] = int(key(e[f]) != key(self.base[k][i][TEXT.index(f)]))
                    if self.use_a:
                        p = sorted(softmax(final[f][n]).values(), reverse=True) + [0.0, 0.0]
                        field = self.fields[g][f]
                        chosen = key(e[f])
                        mine = sum(field.share[r] for r, v in field.reads[n].items() if v == chosen)
                        support = max(0.0, field.mass.get(field.group(chosen), 0.0) - mine)
                        info[f] = (p[0], p[0] - p[1], math.log1p(support), mine, len(final[f][n]) / 10)
                info['completed'] = int(n in completion)
                if self.use_b:
                    agree, conflict = (rooms.usage(k, e, physical_room(e['venue']), e['course'])
                                       if rooms else (0, 0))
                    same = sum(skeleton(o['course']) == skeleton(e['course']) for o in self.pages[k])
                    info['b'] = (min(agree, 2) / 2, min(conflict, 2) / 2, float(same == 1), float(same >= 3))
        for events in self.pages.values():
            flags = arms.constraints(events) if self.use_b else [arms.complete(e) for e in events]
            for e, ok in zip(events, flags):
                e['eligible'] = ok
        return self.pages

    def _fragment_features(self):
        """[unclaimed count, unclaimed width, prefix support, tail]; see rounds.md iteration 6."""
        for keys in self.groups.values():
            events = [e for k in keys for e in self.pages[k]]
            words = [[skeleton(w) for w in e['course'].split()] for e in events]
            longer = Counter(tuple(w[:n]) for w in words for n in range(1, len(w)))
            for e, w in zip(events, words):
                count, width, tail = e['raw'].get('frag') or (0.0, 0.0, 0.0)
                support = longer[tuple(w)] if w else 0
                e['features'] += [count, width, math.log1p(min(support, 10)), tail]

    def featurise(self):
        for events in self.pages.values():
            for e in events:
                f = arms.features(e, events, None, self.use_b)
                for field in TEXT:     # how far the individual readings are from the chosen string
                    chosen = key(e[field])
                    reads = [key(v) for v in e['raw'][field].values()]
                    n = max(1, len(reads))
                    f.append(sum(r == chosen for r in reads) / n)
                    f.append(sum(min(1.0, distance(chosen, r) / max(1, len(chosen))) for r in reads) / n)
                    f.append(sum(len(r) > len(chosen) + 3 for r in reads) / n)    # extra (overprinted) text
                    f.append(sum(bool(r) and len(r) < len(chosen) - 3 for r in reads) / n)    # truncated
                if self.use_a:
                    f += [*e['info']['course'], *e['info']['venue'], e['repaired']['course'],
                          e['repaired']['venue'], e['info']['completed']]
                if self.use_b:
                    f += list(e['info']['b'])
                e['features'] = f
        if FRAG:
            self._fragment_features()
        return self.pages
