"""Bahria reference (evaluation side). The unit tests use made-up strings; the file tests need the downloaded PDFs."""
import glob
import os
import unittest

import pymupdf

from stairauto import config, ref_bahria as R

PDFS = [f for f in sorted(glob.glob(str(config.ROOT.parent / 'external-bahria2026' / '*.pdf')))
        if os.path.basename(f)[:8] not in R.NOT_APPLICABLE]


class Times(unittest.TestCase):
    def test_header_ranges(self):
        self.assertEqual(R.read_range('8:30 - 9:25'), (510, 565))
        self.assertEqual(R.read_range('1:30 - 2:25', 750), (810, 865))
        self.assertEqual(R.read_range('08:30 to 09:30'), (510, 570))
        self.assertEqual(R.read_range('16:30 to 17: 30'), (990, 1050))
        self.assertEqual(R.read_range('11:30 AM - 12:30 PM'), (690, 750))
        self.assertEqual(R.read_range('8:30 - 9:25', 1170), (1230, 1285))      # 13th column of a 12-hour header
        self.assertEqual(R.read_range('2:30 - 5:30', 900), (870, 1050))        # an overlapping week-end column

    def test_time_sharing_the_room_line(self):
        self.assertEqual(R.INLINE.search('E 3129:30 - 10:00')[0], '9:30 - 10:00')
        self.assertEqual(R.INLINE.search('E-411 14:30 - 12:00')[0], '14:30 - 12:00')
        self.assertEqual(R.read_range('14:30 - 12:00', printed=True), (870, 720))


class Wrapping(unittest.TestCase):
    def line(self, text):
        return {'box': (0, 0, 10, 10), 'text': text, 'size': 9}

    def test_broken_word_is_joined_only_if_printed_whole(self):
        R.WORDS.update({'mathematics', 'algorithms'})
        notes = []
        self.assertEqual(R.join_wrapped([self.line('Discrete'), self.line('Mathemat'), self.line('ics')], notes),
                         'Discrete Mathematics')
        self.assertEqual(notes, ['word_broken'])
        self.assertEqual(R.join_wrapped([self.line('Data and Algorith'), self.line('ms')], []), 'Data and Algorithms')
        self.assertEqual(R.join_wrapped([self.line('Applications of Information'), self.line('and Rest')], []),
                         'Applications of Information and Rest')


@unittest.skipUnless(len(PDFS) == 13, 'Bahria PDFs not present')
class Files(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pages = R.extract(PDFS)
        cls.events = [e for r in cls.pages.values() for e in r['events']]

    def test_counts(self):
        self.assertEqual(len(self.pages), 115)
        self.assertEqual(len(self.events), 1123)
        self.assertEqual(sum(len(r['excluded']) for r in self.pages.values()), 15)

    def test_every_page_has_header_and_days(self):
        for r in self.pages.values():
            self.assertGreaterEqual(len(r['slots']), 3, (r['file'], r['page']))
            self.assertGreaterEqual(len(r['days']), 2)
            self.assertFalse([n for n in r['notes'] if n[0] == 'unassigned'], (r['file'], r['page']))

    def test_fields(self):
        for e in self.events:
            self.assertTrue(e['course'] and e['venue'], e)
            self.assertIn(e['weekday'], range(1, 8))
            self.assertNotRegex(e['venue'], r'\d:\d\d')

    def test_every_text_line_in_the_grid_is_in_exactly_one_cell(self):
        byname = {os.path.basename(f): f for f in PDFS}
        for r in self.pages.values():
            with pymupdf.open(byname[r['file']]) as doc:
                lines = R.text_lines(doc[r['page']])
            boxes = [e['box'] for e in r['events']] + [b for _, b, _ in r['excluded'] if b]
            top, bottom = min(b[1] for b, _ in r['days']), max(b[3] for b, _ in r['days'])
            left = max(b[2] for b, _ in r['days'])
            for l in lines:
                x, y = (l['box'][0] + l['box'][2]) / 2, (l['box'][1] + l['box'][3]) / 2
                if x > left and top < y < bottom:
                    self.assertEqual(sum(R.centre_in(b, l) for b in boxes), 1, (r['file'], r['page'], l['text']))

    def test_group_labels_are_not_courses(self):
        self.assertFalse([e for e in self.events if e['course'].startswith('Group ')])
        self.assertEqual(sum('group_label' in e['flags'] for e in self.events), 5)

    def test_group_is_the_page(self):
        got = R.parse(PDFS)
        self.assertEqual(len({v['group'] for v in got.values()}), 115)


if __name__ == '__main__':
    unittest.main()
