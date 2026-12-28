"""Round 9, method H: synthetic checks of the role choice and of H-agree."""
import unittest

from stairauto import roles_vlm


def record(page, value):
    return {'page': (page, 0), 'cond': 'clean', 'value': value}


def event(course, venue, weekday=1):
    return {'course': course, 'venue': venue, 'weekday': weekday, 'eligible': True}


class TestRoles(unittest.TestCase):
    def test_swapped_positions_follow_content(self):
        # page 1 prints the course at CM and the room at CT, page 2 the other way round
        records = [record(1, {'CM': 'Linear Algebra', 'CT': 'B-101', 'CB': 'A Person'}),
                   record(1, {'CM': 'Statistics II', 'CT': 'B-102', 'CB': 'B Person'}),
                   record(2, {'CT': 'Linear Algebra', 'CM': 'B-101', 'CB': 'A Person'}),
                   record(2, {'CT': 'Statistics II', 'CM': 'B-102', 'CB': 'B Person'})]
        vlm = {(p, 0): [event('linear algebra', 'B101'), event('Statistics II', 'B-102')] for p in (1, 2)}
        for unit in ('page', 'signature'):
            best, _ = roles_vlm.decide(records, vlm, {**roles_vlm.CONFIG, 'unit': unit})
            self.assertEqual([(x['course'], x['venue'], x['teacher']) for x in best],
                             [('CM', 'CT', ('CB',))] * 2 + [('CT', 'CM', ('CB',))] * 2)

    def test_no_model_output_no_output(self):
        records = [record(1, {'CM': 'Linear Algebra', 'CT': 'B-101'})]
        for vlm in ({}, {(1, 0): []}, {(1, 0): [event('something else', 'Z9')]}):
            self.assertEqual(roles_vlm.decide(records, vlm)[0], [None])

    def test_tie_is_withheld(self):
        records = [record(1, {'CM': 'Abc', 'CT': 'Abc'})]
        self.assertEqual(roles_vlm.decide(records, {(1, 0): [event('abc', 'abc')]})[0], [None])


class TestAgree(unittest.TestCase):
    def test_only_agreeing_events_accepted(self):
        preds = {(1, 0, 'clean'): [event('Linear Algebra', 'B-101', 1), event('Linear Algebra', 'B-101', 2),
                                   event('Linear Algebra', 'B-999', 1), event('Organic Chemistry', 'B-101', 1)]}
        out = roles_vlm.agree(preds, {(1, 0): [event('Linear  algebra', 'B101', 1)]}, 0.8)
        self.assertEqual([e['eligible'] for e in out[1, 0, 'clean']], [True, False, False, False])
        self.assertTrue(all(e['eligible'] for e in preds[1, 0, 'clean']))        # the input is not changed


if __name__ == '__main__':
    unittest.main()
