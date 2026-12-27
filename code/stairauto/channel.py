"""Per-reader character noise channel P(reading | true string), learned from labelled training cells."""
import math
import re
import unicodedata
from collections import Counter, defaultdict

from .confusion import _CLASS

_DASH = re.compile('[\u2010\u2011\u2012\u2013\u2014\u2015\u2212]')
KAPPA = 20.0


def surface(s):
    """NFKC and single spaces (dashes kept: the output form comes from the readings themselves)."""
    return ' '.join(unicodedata.normalize('NFKC', s or '').split())


def key(s):
    """Comparison form: NFKC, every dash alike, no whitespace."""
    return ''.join(_DASH.sub('-', surface(s)).split())


def align(truth, read):
    """Edit operations (t_char|None, o_char|None) of a cheapest alignment."""
    n, m = len(truth), len(read)
    d = [[0.0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        d[i][0] = i
    for j in range(m + 1):
        d[0][j] = j
    sub = lambda a, b: 0.0 if a == b else 0.6 if (_CLASS.get(a, a) == _CLASS.get(b, b) or a.lower() == b.lower()) else 1.2
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d[i][j] = min(d[i - 1][j - 1] + sub(truth[i - 1], read[j - 1]), d[i - 1][j] + 1, d[i][j - 1] + 1)
    ops, i, j = [], n, m
    while i or j:
        if i and j and d[i][j] == d[i - 1][j - 1] + sub(truth[i - 1], read[j - 1]):
            ops.append((truth[i - 1], read[j - 1]))
            i, j = i - 1, j - 1
        elif i and d[i][j] == d[i - 1][j] + 1:
            ops.append((truth[i - 1], None))
            i -= 1
        else:
            ops.append((None, read[j - 1]))
            j -= 1
    return ops[::-1]


class Channel:
    def __init__(self, pairs):
        """pairs: (reader, field, true_key, read_key)."""
        self.count = defaultdict(Counter)      # reader -> (t, o) with o None for a deletion
        self.total = defaultdict(Counter)      # reader -> t
        self.inserted = defaultdict(Counter)   # reader -> o
        self.chars = Counter()
        missed, lines = Counter(), Counter()
        for reader, field, truth, read in pairs:
            lines[reader, field] += 1
            if not read:
                missed[reader, field] += 1
                continue
            for t, o in align(truth, read):
                if t is None:
                    self.inserted[reader][o] += 1
                else:
                    self.count[reader][t, o] += 1
                    self.total[reader][t] += 1
                    self.chars[reader] += 1
        self.miss = {k: (missed[k] + 0.5) / (n + 50) for k, n in lines.items()}
        self._cost, self._cache = {}, {}

    def _sub(self, r, t, o):
        k = (r, t, o)
        v = self._cost.get(k)
        if v is None:
            if o == t:
                base = 0.97
            elif o is None:
                base = 0.02 if t in "-.,'()|&" else 0.005
            elif _CLASS.get(t, t) == _CLASS.get(o, o) or t.lower() == o.lower():
                base = 0.01
            else:
                base = 0.0001
            v = self._cost[k] = math.log((self.count[r][t, o] + KAPPA * base) / (self.total[r][t] + KAPPA))
        return v

    def _ins(self, r, o):
        k = (r, None, o)
        v = self._cost.get(k)
        if v is None:
            v = self._cost[k] = math.log((self.inserted[r][o] + 0.05) / (self.chars[r] + 100))
        return v

    def loglik(self, r, field, truth, read):
        """Viterbi log P(read | truth); the common prefix and suffix are taken as copied."""
        k = (r, field, truth, read)
        v = self._cache.get(k)
        if v is not None:
            return v
        miss = self.miss.get((r, field), 0.02)
        if not read:
            v = math.log(miss)
        else:
            a, limit = 0, min(len(truth), len(read))
            while a < limit and truth[a] == read[a]:
                a += 1
            b = 0
            while b < limit - a and truth[-1 - b] == read[-1 - b]:
                b += 1
            total = math.log(1 - miss)
            for c in truth[:a] + truth[len(truth) - b:]:
                total += self._sub(r, c, c)
            t, o = truth[a:len(truth) - b], read[a:len(read) - b]
            row = [0.0]
            for c in o:
                row.append(row[-1] + self._ins(r, c))
            band = abs(len(t) - len(o)) + 6
            for i, tc in enumerate(t, 1):
                delete = self._sub(r, tc, None)
                new = [row[0] + delete] + [-1e9] * len(o)
                for j in range(max(1, i - band), min(len(o), i + band) + 1):
                    oc = o[j - 1]
                    best = row[j - 1] + self._sub(r, tc, oc)
                    x = row[j] + delete
                    if x > best:
                        best = x
                    x = new[j - 1] + self._ins(r, oc)
                    if x > best:
                        best = x
                    new[j] = best
                row = new
            v = total + row[len(o)]
        self._cache[k] = v
        return v
