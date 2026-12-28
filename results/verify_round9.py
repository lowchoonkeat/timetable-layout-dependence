"""Recompute F1, coverage and selective risk (%) of the follow-up round (Hybrid, RQ5) from the count files.

    python results/verify_round9.py                 (standard library only)
    python results/verify_round9.py --intervals     (needs numpy; also recomputes the paired bootstrap intervals)

F1 = 2 correct / (correct + wrong + reference); coverage = (correct + wrong) / reference;
selective risk = wrong / (correct + wrong). M4 is the full system, H is Hybrid. AUCSE was prespecified; Bahria and
TAR UMT are exploratory. For TAR UMT only pooled totals are published, so its intervals cannot be recomputed.
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESAMPLES, SEED = 10000, 0            # as code/ab_test.py
NAMES = ('aucse', 'bahria2026', 'tarumt202601')


def load(name):
    return json.loads((HERE / f'counts_round9_{name}.json').read_text(encoding='utf-8'))


def scores(row):
    c, w, r = (row[n] for n in ('correct', 'wrong', 'reference'))
    pct = lambda a, b: f'{100 * a / b:8.2f}' if b else '       -'
    return pct(2 * c, c + w + r) + pct(c + w, r) + pct(w, c + w)


def difference(a, b):
    """F1(a) - F1(b) with its 95% interval: code/ab_test.py difference (metrics.bootstrap with stat_f1), repeated here
    so that only numpy is needed. a, b: {unit: counts} over the same units."""
    import numpy as np
    assert set(a) == set(b)
    matrix = lambda x: np.array([[x[u]['correct'], x[u]['wrong'], x[u]['reference']] for u in sorted(a)], float)
    A, B = matrix(a), matrix(b)
    f1 = lambda M: 2 * M[:, 0] / np.maximum(1, 2 * M[:, 0] + M[:, 1] + M[:, 2] - M[:, 0])
    idx = np.random.default_rng(SEED).integers(0, len(A), (RESAMPLES, len(A)))
    diff = f1(A[idx].sum(axis=1)) - f1(B[idx].sum(axis=1))
    point = f1(A.sum(axis=0)[None]) - f1(B.sum(axis=0)[None])
    low, high = np.percentile(diff[np.isfinite(diff)], [2.5, 97.5])
    return [round(100 * float(x), 2) for x in (point[0], low, high)]


def show(label, got, saved):
    same = got == saved
    print(f'{label:34}{got[0]:+8.2f} [{got[1]:+.2f}, {got[2]:+.2f}]   '
          f'{"same as saved" if same else f"DIFFERS from saved {saved}"}')
    return same


def intervals():
    percent = lambda d: [round(100 * d[k], 2) for k in ('diff', 'low', 'high')]
    numbers = json.loads((HERE.parent / 'paper' / 'data' / 'round9.json').read_text(encoding='utf-8'))['numbers']
    print('\npaired bootstrap of the difference in F1, percentage points')
    ok = True
    for name in ('aucse', 'bahria2026'):
        data = load(name)
        for part in ('all_pages', 'pages_with_events'):
            counts = data[part]['counts']
            for pair, saved in data[part]['bootstrap'].items():
                a, b = pair.rsplit('-', 1)
                ok &= show(f'{name} {part} {a} - {b}', difference(counts[a], counts[b]), percent(saved))
    # post hoc: the full system against Single OCR at AUCSE, saved by paper/data/make_round9.py
    counts = load('aucse')['all_pages']['counts']
    saved = [numbers[f'aucse.posthoc.full-single.{k}']['value'] for k in ('diff', 'low', 'high')]
    ok &= show('aucse all_pages M4 - M0 (post hoc)', difference(counts['M4'], counts['M0']), saved)
    return ok


def main():
    for name in NAMES:
        data = load(name)
        for part in ('all_pages', 'pages_with_events'):
            p = data[part]
            print(f'\n{name} ({data["label"]}), {part.replace("_", " ")}: {p["pages"]} pages, '
                  f'{p["reference_events"]} reference events, {p["units"]} units')
            print(f'{"variant":16}{"F1":>8}{"cover":>8}{"risk":>8}')
            for arm, row in p['arms'].items():
                if 'counts' in p:
                    rows = p['counts'][arm].values()
                    assert all(sum(r[n] for r in rows) == row[n] for n in row), (name, part, arm)
                print(f'{arm:16}{scores(row)}')
    if '--intervals' in sys.argv[1:]:
        if not intervals():
            raise SystemExit('some intervals do not reproduce')
    else:
        print('\nRun with --intervals to recompute the bootstrap intervals (needs numpy).')


if __name__ == '__main__':
    main()
