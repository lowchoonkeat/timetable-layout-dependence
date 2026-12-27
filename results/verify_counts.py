"""Recompute F1, coverage and selective risk (%) of every variant in the standard condition from the count files.

    python results/verify_counts.py        (standard library only)

F1 = 2 correct / (correct + wrong + reference); coverage = (correct + wrong) / reference;
selective risk = wrong / (correct + wrong). M4 is the full system.
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def scores(rows):
    c, w, r = (sum(row[n] for row in rows.values()) for n in ('correct', 'wrong', 'reference'))
    pct = lambda a, b: f'{100 * a / b:8.2f}' if b else '       -'
    return pct(2 * c, c + w + r) + pct(c + w, r) + pct(w, c + w)


for set_name in ('bahria2026', 'tarumt202601'):
    data = json.loads((HERE / f'counts_{set_name}.json').read_text(encoding='utf-8'))
    for mode in ('as_run', 'layout_given'):
        arms = data[mode]['normal']
        print(f'\n{set_name}, {mode.replace("_", " ")}, standard condition, {len(arms["M4"])} timetables')
        print(f'{"variant":14}{"F1":>8}{"cover":>8}{"risk":>8}')
        for arm, rows in arms.items():
            print(f'{arm:14}{scores(rows)}')
