"""Token level normalisation of roman numerals that OCR reads as l | ! 1 (school independent)."""
import copy
import re

_SPLIT = re.compile(r'([\s(),]+)')
_TOKEN = re.compile(r'^([Il|!1]{1,3})([A-D]?)$')


def normalise(text):
    parts = _SPLIT.split(text or '')
    for i in range(0, len(parts), 2):
        m = _TOKEN.match(parts[i])
        if m and not m[1].isdigit():
            parts[i] = 'I' * len(m[1]) + m[2]
    return ''.join(parts)


def apply(observations, seen=None):
    """Copy of the observations with every reading of the event cells normalised. seen: set collecting (old, new)."""
    def one(text):
        new = normalise(text)
        if seen is not None and new != text:
            seen.add((text, new))
        return new
    out = copy.deepcopy(observations)
    for o in out:
        for cell in o['events']:
            cell['win'] = {v: [one(x) for x in lines] for v, lines in cell['win'].items()}
            cell['rec'] = {m: [[one(x[0]), *x[1:]] for x in lines] for m, lines in cell['rec'].items()}
            cell['other'] = [[one(t), c] for t, c in cell.get('other', [])]
    return out
