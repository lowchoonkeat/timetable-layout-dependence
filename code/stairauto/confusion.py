"""Confusion-aware string distance and the rules that keep legitimate neighbours apart."""
import re
from functools import lru_cache

_CLASS = {}
for group in ('Il|1!i', 'Oo0', 'S5', 'B8', 'Z2'):
    for ch in group:
        _CLASS[ch] = group[0]
CONFUSABLE = set('Il|1!O0S5B8Z2')


def key(s):
    """Whitespace-free form used to group readings."""
    return ''.join(s.split())


def skeleton(s):
    s = key(s).replace('rn', 'm').replace('-', '').replace('—', '').replace('–', '').replace('_', '')
    return ''.join(_CLASS.get(c, c) for c in s).casefold()


def _sub(a, b):
    if a == b:
        return 0.0
    if _CLASS.get(a, a) == _CLASS.get(b, b):
        return 0.2
    if a.casefold() == b.casefold():
        return 0.2
    return 1.0


def _gap(c):
    return 0.1 if c.isspace() else 0.3 if c in '-–—_.,\'' else 1.0


@lru_cache(maxsize=None)
def distance(a, b):
    """Weighted Levenshtein with rn<->m and cl<->d as cheap two-to-one edits."""
    n, m = len(a), len(b)
    d = [[0.0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        d[i][0] = d[i - 1][0] + _gap(a[i - 1])
    for j in range(1, m + 1):
        d[0][j] = d[0][j - 1] + _gap(b[j - 1])
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            best = min(d[i - 1][j] + _gap(a[i - 1]), d[i][j - 1] + _gap(b[j - 1]),
                       d[i - 1][j - 1] + _sub(a[i - 1], b[j - 1]))
            if i > 1 and a[i - 2:i] in ('rn', 'cl') and b[j - 1] == {'rn': 'm', 'cl': 'd'}[a[i - 2:i]]:
                best = min(best, d[i - 2][j - 1] + 0.3)
            if j > 1 and b[j - 2:j] in ('rn', 'cl') and a[i - 1] == {'rn': 'm', 'cl': 'd'}[b[j - 2:j]]:
                best = min(best, d[i - 1][j - 2] + 0.3)
            d[i][j] = best
    return d[n][m]


def roman_tail(s):
    """Signature of a trailing Roman-numeral-like run, confusables mapped to I."""
    run = re.search(r'[Il|1!VX]*$', key(s)).group()
    return re.sub(r'[l|1!]', 'I', run)


def letter_suffix(s):
    parts = s.split()
    return parts[-1] if len(parts) > 1 and len(parts[-1]) == 1 and parts[-1].isalpha() else ''


def compatible(variant, target, field):
    """May `variant` be repaired to `target`? Legitimate neighbours must return False."""
    if not variant or not target:
        return False
    if roman_tail(variant) != roman_tail(target):
        return False
    if skeleton(variant) == skeleton(target):
        return True
    if field == 'venue':
        return False  # different digits or letters in a room code are never merged
    for s, other in ((variant, target), (target, variant)):
        suffix = letter_suffix(s)
        if suffix and suffix not in ('I', 'l') and not key(other).endswith(suffix):
            return False
    if re.findall(r'\d', variant.replace('0', 'o').replace('1', 'l')) != re.findall(r'\d', target.replace('0', 'o').replace('1', 'l')):
        return False
    a, b = variant.split(), target.split()
    # two words that are both long but differ in several characters are different courses
    return min(len(key(variant)), len(key(target))) >= 7 and abs(len(a) - len(b)) <= 2
