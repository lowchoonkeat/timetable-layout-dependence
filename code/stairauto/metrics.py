"""Scoring against generator truth. Only this module (and dev/cal labelling) sees truth."""
import re

import numpy as np
from scipy.optimize import linear_sum_assignment

from . import config


# The reference's en dashes come from an artificial mapping of an unnamed glyph (U+FFFD), so the printed dash is
# unknown: all dash-like characters score as equal. DASHES_EQUAL=False reproduces the earlier exact rule.
DASHES_EQUAL = True
_DASH = re.compile('[\u2010\u2011\u2012\u2013\u2014\u2015\u2212]')


def norm(e):
    out = tuple(' '.join(str(e[f]).split()) if e[f] is not None else '' for f in config.FIELDS)
    return tuple(_DASH.sub('-', v) for v in out) if DASHES_EQUAL else out


def label(events, truth):
    """wrong flag per predicted event under exact one-to-one multiset matching."""
    remaining = {}
    for t in truth:
        remaining[norm(t)] = remaining.get(norm(t), 0) + 1
    flags = []
    for e in events:
        k = norm(e)
        if remaining.get(k, 0):
            remaining[k] -= 1
            flags.append(False)
        else:
            flags.append(True)
    return flags


def field_hits(events, truth):
    """Matched fields under the assignment maximising agreement."""
    hits = [0] * len(config.FIELDS)
    if not events or not truth:
        return hits
    P, T = [norm(e) for e in events], [norm(t) for t in truth]
    same = np.array([[sum(a == b for a, b in zip(p, t)) for t in T] for p in P])
    for i, j in zip(*linear_sum_assignment(-same)):
        for k in range(len(config.FIELDS)):
            hits[k] += P[i][k] == T[j][k]
    return hits


def page_counts(events, accepted, truth):
    wrong_all = label(events, truth)
    acc = [e for e, a in zip(events, accepted) if a]
    wrong_acc = label(acc, truth)
    hits = field_hits(events, truth)
    return dict(ref=len(truth), pred=len(events), tp_all=wrong_all.count(False),
                accepted=len(acc), tp=wrong_acc.count(False), fp=wrong_acc.count(True),
                **{'hit_' + f: h for f, h in zip(config.FIELDS, hits)})


def add(a, b):
    for k, v in b.items():
        a[k] = a.get(k, 0) + v
    return a


def summarise(c, losses=None):
    fn = c['ref'] - c['tp']
    out = dict(TP=c['tp'], FP=c['fp'], FN=fn, F1=2 * c['tp'] / max(1, 2 * c['tp'] + c['fp'] + fn),
               extraction_F1=2 * c['tp_all'] / max(1, c['pred'] + c['ref']),
               coverage=c['accepted'] / max(1, c['ref']),
               selective_risk=c['fp'] / c['accepted'] if c['accepted'] else None,
               harm_empty=(c['fp'] + fn) / max(1, c['ref']),
               harm_existing=c['fp'] / max(1, c['ref']), ref=c['ref'], accepted=c['accepted'])
    out['field_accuracy'] = {f: c['hit_' + f] / max(1, c['ref']) for f in config.FIELDS}
    if losses is not None:
        out['marginal_risk'] = float(np.mean(losses))
    return out


def bootstrap(per_inst_a, per_inst_b, stat, n=config.BOOTSTRAP, seed=config.SEED):
    """Paired institution bootstrap of stat(a)-stat(b). per_inst_*: list of count dicts."""
    rng = np.random.default_rng(seed)
    keys = list(per_inst_a[0])
    A = np.array([[c[k] for k in keys] for c in per_inst_a], float)
    B = np.array([[c[k] for k in keys] for c in per_inst_b], float)
    idx = rng.integers(0, len(A), (n, len(A)))
    value = lambda M: stat({k: v for k, v in zip(keys, M.T)})
    diff = value(A[idx].sum(axis=1)) - value(B[idx].sum(axis=1))
    point = value(A.sum(axis=0)[None]) - value(B.sum(axis=0)[None])
    diff = diff[np.isfinite(diff)]
    if not len(diff):
        return {'diff': None, 'low': None, 'high': None}
    lo, hi = np.percentile(diff, [2.5, 97.5])
    return {'diff': float(point[0]), 'low': float(lo), 'high': float(hi)}


def stat_f1(c):
    return 2 * c['tp'] / np.maximum(1, 2 * c['tp'] + c['fp'] + c['ref'] - c['tp'])


def stat_selective(c):
    with np.errstate(invalid='ignore', divide='ignore'):
        return np.where(c['accepted'] > 0, c['fp'] / c['accepted'], np.nan)


def stat_coverage(c):
    return c['accepted'] / np.maximum(1, c['ref'])
