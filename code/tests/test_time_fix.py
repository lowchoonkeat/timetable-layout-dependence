"""Post-hoc correction of evening labels without AM/PM (after the T2 run)."""
import unittest

from stairauto import config, parse, r2data


class TimeFix(unittest.TestCase):
    def test_evening_label(self):
        self.assertEqual(parse.parse_times('7:00 - 8:30', 8), (1140, 1230))

    def test_other_labels_unchanged(self):
        self.assertEqual(parse.parse_times('5:30 - 7:00', 8), (1050, 1140))
        self.assertEqual(parse.parse_times('11:30 - 1:00', 8), (690, 780))
        self.assertEqual(parse.parse_times('7:00 AM - 8:30 AM', 8), (420, 510))
        self.assertEqual(parse.parse_times('12:00 PM 1:00 PM', 8), (720, 780))
        self.assertEqual(parse.parse_times('9:00 PM - 8:30 AM', 8), (1260, 510))  # marked: left as read
        self.assertEqual(parse.parse_times('7:00 - 8:30'), (420, 510))             # 24-hour clock (experiment S)
        self.assertEqual(parse.parse_times('23:00 - 13:00', 8), (1380, 780))       # +12 h would pass midnight
        self.assertIsNone(parse.parse_times('7:00', 8))
        self.assertIsNone(parse.parse_times('Monday', 8))

    def test_reference_times_of_all_splits(self):
        data = r2data.Data(lambda *a: None)
        minutes = lambda t: int(t[:2]) * 60 + int(t[3:])
        bad = []
        for name in data.splits:
            for p in data.pages(name):
                for e in data.parsed[p][0]:
                    d = minutes(e['end']) - minutes(e['start'])
                    if d <= 0 or d % 90:
                        bad.append((name, p, e['start'], e['end'], e['course']))
        self.assertEqual(bad, [], f'{len(bad)} entries')


if __name__ == '__main__':
    unittest.main()
