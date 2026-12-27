"""The paper's main comparison (results/rounds.md, "Main comparison of the paper"): A+B (M3) against A alone (M2)
and against B alone (M2b), normal condition, no gate. Paired bootstrap over whole timetables, difference of the
pooled F1, 10000 resamples, seed 0. "supported" on a data set only if both 95% intervals are above 0.
M4 against M4-noA / M4-noB is printed as the secondary comparison.

    ab_test.py results/i8_iterN.json [more result files: run_i8 or run_ext_i8 output] --out results/ab_X.json
"""
import argparse
import json
from pathlib import Path

from stairauto import metrics

RESAMPLES, SEED = 10000, 0
CONFIRMATORY = (('M3', 'M2'), ('M3', 'M2b'))
SECONDARY = (('M4', 'M4-noA'), ('M4', 'M4-noB'))


def difference(a, b):
    """a, b: {timetable: {TP, FP, FN}} over the same timetables -> F1(a) - F1(b) with its interval."""
    assert set(a) == set(b), 'the two arms cover different timetables'
    rows = lambda x: [{'tp': x[u]['TP'], 'fp': x[u]['FP'], 'ref': x[u]['TP'] + x[u]['FN']} for u in sorted(a)]
    return metrics.bootstrap(rows(a), rows(b), metrics.stat_f1, n=RESAMPLES, seed=SEED)


def compare(timetables):
    """{arm: per-timetable counts} -> verdict for one data set and condition."""
    out = {'timetables': len(timetables['M3'])}
    if not out['timetables']:
        return {**out, 'verdict': 'not available'}
    for pair in (*CONFIRMATORY, *SECONDARY):
        if all(x in timetables and timetables[x] for x in pair):
            out['-'.join(pair)] = difference(timetables[pair[0]], timetables[pair[1]])
    lows = [out['-'.join(p)]['low'] for p in CONFIRMATORY]
    out['verdict'] = 'supported' if all(x is not None and x > 0 for x in lows) else 'not supported'
    return out


def blocks(report):
    """(label, {arm: counts}) of a run_i8 result (label/data set), its --counts file, or a run_ext_i8 result."""
    for label in ('normal', 'lowres', 'occlude'):
        part = report.get(label)
        if not isinstance(part, dict):
            continue
        if 'withheld' in part:                                  # run_ext_i8
            yield label, part.get('timetables')
            continue
        for name, b in part.items():                            # run_i8 and its --counts file
            yield f'{label} {name}', b.get('timetables', b)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('result', nargs='+')
    ap.add_argument('--out', required=True)
    args = ap.parse_args(argv)
    out_file = Path(args.out)
    if out_file.exists():
        raise SystemExit(f'{out_file} exists; results are never overwritten')
    out = {}
    for path in args.result:
        for label, timetables in blocks(json.loads(Path(path).read_text(encoding='utf-8'))):
            key = f'{Path(path).name}: {label}'
            out[key] = compare(timetables) if timetables else {'verdict': 'not available'}
            line = [key, f"n={out[key].get('timetables', 0)}"]
            for pair in (*CONFIRMATORY, *SECONDARY):
                v = out[key].get('-'.join(pair))
                if v and v['diff'] is not None:
                    line.append(f"{'-'.join(pair)} {100 * v['diff']:+.2f} [{100 * v['low']:+.2f}, {100 * v['high']:+.2f}]")
            print('  '.join(line), '->', out[key]['verdict'])
    out_file.write_text(json.dumps(out, indent=1), encoding='utf-8')


if __name__ == '__main__':
    main()
