"""Recompute F1, coverage and selective risk (%) of the selector round (S, RQ5 follow-up) from the count files.

    python results/verify_round10.py                 (standard library only)
    python results/verify_round10.py --intervals     (needs numpy; also recomputes the prespecified bootstrap)

F1 = 2 correct / (correct + wrong + reference); coverage = (correct + wrong) / reference;
selective risk = wrong / (correct + wrong). M4 is the full system, H is Hybrid, S is the selector, qwen is the
whole-page model. Excelsior, TCD and Laikipia were the prespecified test; the development counts are data seen
before and confirm nothing.
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCHOOLS = ('excelsior', 'tcd', 'laikipia')            # the order of the bootstrap draws
PAIRS = ('S-M4', 'S-H', 'S-qwen')
DEV_EXPECTED = {'S': 90.87, 'M4': 83.90, 'H': 65.40}   # mean F1 over the five development schools, as reported
# percent, as reported: F1 per school and mean; then difference of the mean F1 with its interval
F1_EXPECTED = {'M4': (0, 0, 0, 0), 'H': (0, 1.27, 0, 0.42), 'S': (0, 1.27, 0, 0.42),
               'qwen': (4.19, 29.35, 15.01, 16.18)}
DIFF_EXPECTED = {'S-M4': (0.42, 0.00, 1.43), 'S-H': (0.00, 0.00, 0.00), 'S-qwen': (-15.76, -20.48, -11.84)}


def load(name):
    return json.loads((HERE / name).read_text(encoding='utf-8'))


def total(rows):
    return {n: sum(r[n] for r in rows) for n in ('correct', 'wrong', 'reference')}


def f1(row):
    c, w, r = (row[n] for n in ('correct', 'wrong', 'reference'))
    return 2 * c / (c + w + r) if c + w + r else 0.0


def scores(row):
    c, w, r = (row[n] for n in ('correct', 'wrong', 'reference'))
    pct = lambda a, b: f'{100 * a / b:8.2f}' if b else '       -'
    return pct(2 * c, c + w + r) + pct(c + w, r) + pct(w, c + w)


def check(label, got, expected):
    same = all(abs(round(a, 2) - b) < 0.005 for a, b in zip(got, expected))
    print(f'{label:40}{"matches" if same else "DOES NOT MATCH"} {tuple(expected)}')
    return same


def intervals(data):
    """Mean over schools of F1(a) - F1(b) with its 95% interval, as the bootstrap definition of results_S.json
    (selector_freeze.json): units resampled inside each school, one numpy generator (seed 0) serving the schools in
    order, 10000 resamples, percentile interval; the sensitivity without Excelsior starts a new generator."""
    import numpy as np
    saved = load('selector_freeze.json')['bootstrap']
    resamples, seed = saved['resamples'], saved['seed']

    def pooled(a_arm, b_arm, names):
        rng = np.random.default_rng(seed)
        draws, points = [], []
        for s in names:
            a, b = data[s]['counts'][a_arm], data[s]['counts'][b_arm]
            assert set(a) == set(b)
            matrix = lambda x: np.array([[x[u]['correct'], x[u]['wrong'], x[u]['reference']] for u in sorted(a)],
                                        float)
            A, B = matrix(a), matrix(b)
            value = lambda M: 2 * M[:, 0] / np.maximum(1, 2 * M[:, 0] + M[:, 1] + M[:, 2] - M[:, 0])
            idx = rng.integers(0, len(A), (resamples, len(A)))
            draws.append(value(A[idx].sum(axis=1)) - value(B[idx].sum(axis=1)))
            points.append((value(A.sum(axis=0)[None]) - value(B.sum(axis=0)[None]))[0])
        low, high = np.percentile(np.mean(draws, axis=0), [2.5, 97.5])
        return [100 * float(x) for x in (np.mean(points), low, high)]

    ok, lows = True, {}
    print('\nstratified bootstrap of the difference of the mean F1, percentage points')
    for title, names in (('all three', SCHOOLS), ('without Excelsior', SCHOOLS[1:])):
        for pair in PAIRS:
            got = pooled(*pair.split('-'), names)
            label = f'{title}: {pair}'
            print(f'{label:40}{got[0]:+8.2f} [{got[1]:+.2f}, {got[2]:+.2f}]')
            if title == 'all three':
                lows[pair] = got[1]
                ok &= check('  compared with the reported value', got, DIFF_EXPECTED[pair])
    print(f'P1 (lower limits of S-M4 and S-H above -5): {lows["S-M4"] > -5 and lows["S-H"] > -5}. It is empty: S, M4 '
          f'and H return almost nothing.\nP2 (lower limit of S-M4 above 0): {lows["S-M4"] > 0}')
    for s in SCHOOLS:                                  # per school, against the saved values
        for pair, d in data[s]['bootstrap'].items():
            if pair not in PAIRS:
                continue
            got = pooled(*pair.split('-'), (s,))
            want = [100 * d[k] for k in ('diff', 'low', 'high')]
            label = f'{s}: {pair}'
            print(f'{label:40}{got[0]:+8.2f} [{got[1]:+.2f}, {got[2]:+.2f}]')
            ok &= check('  compared with the saved value', got, [round(x, 2) for x in want])
    return ok


def main():
    data = {s: load(f'counts_round10_{s}.json') for s in SCHOOLS}
    for s, p in data.items():
        print(f'\n{s} (prespecified): {p["pages"]} pages, {p["reference_events"]} reference events, '
              f'{p["units"]} units')
        print(f'{"variant":20}{"F1":>8}{"cover":>8}{"risk":>8}')
        for arm, row in p['arms'].items():
            assert total(p['counts'][arm].values()) == row, (s, arm)
            print(f'{arm:20}{scores(row)}')
    ok = True
    mean = {a: sum(f1(data[s]['arms'][a]) for s in SCHOOLS) / len(SCHOOLS) for a in data['tcd']['arms']}
    print('\nmean F1 over the three schools')
    for a, v in mean.items():
        print(f'{a:20}{100 * v:8.2f}')
    print()
    for arm, expected in F1_EXPECTED.items():
        got = [100 * f1(data[s]['arms'][arm]) for s in SCHOOLS] + [100 * mean[arm]]
        ok &= check(f'F1 of {arm} (three schools, mean)', got, expected)
    accepted = total([data[s]['arms']['S'] for s in SCHOOLS])
    print(f'S accepted {accepted["correct"] + accepted["wrong"]} events ({accepted["correct"]} correct) of '
          f'{accepted["reference"]} reference events')

    dev = load('counts_round10_dev.json')
    print('\ndevelopment (seen data): F1 per school, mean over schools')
    print(f'{"variant":20}' + ''.join(f'{s:>9}' for s in dev['schools']) + f'{"mean":>9}')
    for arm, x in dev['arms'].items():
        rows = {**{k: total(v.values()) for k, v in x['units'].items()}, **x['pooled']}
        values = [f1(total([rows[n] for n in names])) for names in dev['schools'].values()]
        average = 100 * sum(values) / len(values)
        print(f'{arm:20}' + ''.join(f'{100 * v:9.2f}' for v in values) + f'{average:9.2f}')
        if arm in DEV_EXPECTED:
            ok &= check(f'  development mean of {arm}', [average], [DEV_EXPECTED[arm]])
    if '--intervals' in sys.argv[1:]:
        ok &= intervals(data)
    else:
        print('\nRun with --intervals to recompute the bootstrap intervals (needs numpy).')
    if not ok:
        raise SystemExit('some numbers do not reproduce')


if __name__ == '__main__':
    main()
