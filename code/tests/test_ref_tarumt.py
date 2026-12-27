"""TAR UMT reference (evaluation side). Cell texts below are made up; the data checks need the local PDFs."""
import glob
import os
import unittest

from stairauto import config, ref_tarumt as R

DATA = os.path.join(os.path.dirname(__file__), '..', '..', 'external-tarumt')
SESSIONS = {'202601': (47, 214, 2122, 0), '202305': (52, 229, 3098, 0), '202205': (48, 203, 2783, 13)}


class Cells(unittest.TestCase):
    def test_wide(self):
        self.assertEqual(R.split_cell([['BXYZ1234(L)'], ['DK ZZQ', 'Name AB']])[:4],
                         ('BXYZ1234(L)', 'DK ZZQ', 'Name AB', 'wide'))

    def test_narrow_teacher_is_the_middle_line(self):
        self.assertEqual(R.split_cell([['BXYZ1234(T)'], ['Name AB'], ['Z901']])[:4],
                         ('BXYZ1234(T)', 'Z901', 'Name AB', 'narrow'))

    def test_wrapped_course_and_venue(self):
        course, venue, teacher, _, flags = R.split_cell([['BXYZ123'], ['4 (T)'], ['Name AB'], ['CC999(COE '], ['lab)']])
        self.assertEqual((course, venue, teacher), ('BXYZ1234 (T)', 'CC999(COE lab)', 'Name AB'))
        self.assertIn('course_wraps', flags)

    def test_no_venue_printed(self):
        self.assertEqual(R.split_cell([['BXYZ1234(T)'], ['Name AB']])[1:3], ('', 'Name AB'))
        self.assertEqual(R.split_cell([['BXYZ1234(B)'], ['Pending'], ['Lecturer']])[1], '')

    def test_combined_class(self):
        for first, printed in (('BXYZ1234/', 'BXYZ1234/BABC4321(T)'), ('BXYZ1234', 'BXYZ1234 BABC4321(T)')):
            course, venue, _, _, flags = R.split_cell([[first], ['BABC4321(T)'], ['Name AB'], ['Z901']])
            self.assertEqual((course, venue), (printed, 'Z901'))
            self.assertIn('combined_class', flags)


@unittest.skipUnless(os.path.isdir(DATA), 'TAR UMT PDFs not present')
class Data(unittest.TestCase):
    def test_counts(self):
        for session, (files, pages, events, excluded) in SESSIONS.items():
            d = os.path.join(DATA, session)
            paths = sorted(glob.glob(os.path.join(d, '**', '*.pdf'), recursive=True),
                           key=lambda p: os.path.relpath(p, d).replace('\\', '/'))
            got = R.extract(paths)
            self.assertEqual((len(paths), sorted(got) == list(range(pages))), (files, True), session)
            self.assertEqual(sum(len(r['events']) for r in got.values()), events, session)
            self.assertEqual(sum(len(r['excluded']) for r in got.values()), excluded, session)
            for r in got.values():
                for e in r['events']:
                    self.assertTrue(all(e[f] for f in config.FIELDS))
                    self.assertTrue(R.VENUE.fullmatch(e['venue'].removesuffix(' (36 pax)')) and not R.VENUE.fullmatch(e['teacher']))
                    self.assertLess(e['start'], e['end'])


if __name__ == '__main__':
    unittest.main()
