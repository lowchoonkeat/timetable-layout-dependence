"""The main comparison on synthetic counts, and the per-timetable counts behind it (all data made up)."""
import unittest

import ab_test
from stairauto import config, experiment, units


def counts(tp):
    return {f'T{i}': {'TP': t, 'FP': 100 - t, 'FN': 100 - t} for i, t in enumerate(tp)}


class Comparison(unittest.TestCase):
    def test_supported_only_if_better_than_both(self):
        both = counts([90, 92, 88, 95, 91, 93])
        a, b = counts([80, 85, 79, 90, 81, 83]), counts([70, 75, 72, 77, 71, 74])
        got = ab_test.compare({'M3': both, 'M2': a, 'M2b': b})
        self.assertEqual((got['verdict'], got['timetables']), ('supported', 6))
        self.assertAlmostEqual(got['M3-M2']['diff'], (549 - 498) / 600)
        self.assertGreater(got['M3-M2']['low'], 0)
        self.assertEqual(ab_test.compare({'M3': both, 'M2': a, 'M2b': both})['verdict'], 'not supported')

    def test_interval_crossing_zero_and_empty(self):
        x, y = counts([90, 70, 90, 70]), counts([70, 90, 70, 90])
        self.assertEqual(ab_test.compare({'M3': x, 'M2': y, 'M2b': y})['verdict'], 'not supported')
        self.assertEqual(ab_test.compare({'M3': {}})['verdict'], 'not available')

    def test_fixed_seed(self):
        a, b = counts([90, 60, 80]), counts([80, 70, 60])
        self.assertEqual(ab_test.difference(a, b), ab_test.difference(a, b))


class PerTimetable(unittest.TestCase):
    def test_sums_equal_the_pooled_counts(self):
        event = lambda n, start: {**{f: f'{f}{n}' for f in config.FIELDS}, 'start': start, 'eligible': True,
                                  'score': 0.0}
        truth = [{f: f'{f}{n}' for f in config.FIELDS} for n in range(3)]
        tr = {f'{p}/0': truth for p in range(4)}
        pages = {(p, 0, c): [event(0, 'start0'), event(1, 'wrong' if p % 2 else 'start1')]
                 for p in range(4) for c in config.CONDITIONS}
        unit = lambda p: f'table{p // 2}'
        got = units.timetable_counts({'M3': pages}, tr, unit)['M3']
        pooled = experiment.table_for(pages, tr, None, unit)[0]['all']
        self.assertEqual(sorted(got), ['table0', 'table1'])
        for x in ('TP', 'FP', 'FN'):
            self.assertEqual(sum(c[x] for c in got.values()), pooled[x])


if __name__ == '__main__':
    unittest.main()
