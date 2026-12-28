"""Round 10, exp_s_final: synthetic checks of the statistics and of the page-list reading."""
import json
import tempfile
import unittest
from pathlib import Path

import ab_test
import exp_s_final as f


def c(tp, fp, fn):
    return {'TP': tp, 'FP': fp, 'FN': fn}


A = {'u1': c(9, 1, 1), 'u2': c(5, 0, 5), 'u3': c(2, 8, 8), 'u4': c(10, 0, 0)}
B = {'u1': c(7, 3, 3), 'u2': c(6, 1, 4), 'u3': c(1, 2, 9), 'u4': c(10, 0, 0)}


class TestPooled(unittest.TestCase):
    def test_one_school_equals_ab_test(self):
        self.assertEqual(f.pooled([(A, B)]), ab_test.difference(A, B))

    def test_hand_checked_point_and_degenerate_interval(self):
        # school 1: two identical units, F1(a) = 1, F1(b) = 0.5 in every resample -> +0.5
        # school 2: one unit, F1(a) = 0.5, F1(b) = 0.8 -> -0.3;  mean of the two differences = +0.1
        one_a, one_b = {'x': c(2, 0, 0), 'y': c(2, 0, 0)}, {'x': c(1, 1, 1), 'y': c(1, 1, 1)}
        two_a, two_b = {'z': c(5, 5, 5)}, {'z': c(8, 2, 2)}
        got = f.pooled([(one_a, one_b), (two_a, two_b)])
        for key in ('diff', 'low', 'high'):
            self.assertAlmostEqual(got[key], 0.1)

    def test_schools_have_equal_weight(self):
        big = {f'u{i}': c(10, 0, 0) for i in range(50)}
        zero = {f'u{i}': c(0, 10, 10) for i in range(50)}
        small_a, small_b = {'z': c(1, 1, 1)}, {'z': c(1, 1, 1)}
        self.assertAlmostEqual(f.pooled([(big, zero), (small_a, small_b)])['diff'], 0.5)

    def test_same_arms(self):
        self.assertEqual(f.pooled([(A, A), (B, B)]), {'diff': 0.0, 'low': 0.0, 'high': 0.0})

    def test_different_units_refused(self):
        with self.assertRaises(AssertionError):
            f.pooled([(A, {'u1': c(1, 0, 0)})])


class TestRules(unittest.TestCase):
    def test_hypotheses(self):
        h = lambda x, y: f.hypotheses({'S-M4': {'low': x}, 'S-H': {'low': y}})
        self.assertEqual(h(0.01, -0.049), {'P1': 'supported', 'P2': 'supported'})
        self.assertEqual(h(-0.05, 0.0), {'P1': 'not supported', 'P2': 'not supported'})
        self.assertEqual(h(0.0, -0.06), {'P1': 'not supported', 'P2': 'not supported'})

    def test_hindsight_best_per_unit(self):
        self.assertEqual(f.best_of({'u': c(9, 1, 1), 'v': c(0, 0, 5)}, {'u': c(1, 1, 9), 'v': c(5, 0, 0)}),
                         {'u': c(9, 1, 1), 'v': c(5, 0, 0)})

    def test_total(self):
        t = f.total({'u': c(3, 1, 1), 'v': c(1, 3, 3)})
        self.assertEqual((t['F1'], t['coverage'], t['selective_risk']), (0.5, 1.0, 0.5))

    def test_page_list_drops_events_and_keeps_order(self):
        data = {'unit': {'10': 'b', '2': 'a'},
                'pages': {'10': {'file': 'b.pdf', 'page': 0, 'events': [{'course': 'X'}], 'excluded': []},
                          '2': {'file': 'a.pdf', 'page': 3, 'events': [], 'excluded': []}}}
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'reference.json'
            path.write_text(json.dumps(data), encoding='utf-8')
            pages, unit = f.page_list(path)
        self.assertEqual(pages, [{'id': 2, 'file': 'a.pdf', 'page': 3}, {'id': 10, 'file': 'b.pdf', 'page': 0}])
        self.assertEqual(unit, {'10': 'b', '2': 'a'})

    def test_nothing_is_overwritten(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'x.json'
            f.write_new(path, '1')
            with self.assertRaises(SystemExit):
                f.write_new(path, '2')
            self.assertEqual(path.read_text(encoding='utf-8'), '1')

    def test_scrub(self):
        self.assertNotIn('somebody', f.scrub(r'C:\Users\somebody\x'))


if __name__ == '__main__':
    unittest.main()
