"""Iteration 5: roman numerals, time axis with unequal periods, role inference on synthetic batches."""
import re
import unittest
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from stairauto import config, layout_auto, roman, timeaxis


class Roman(unittest.TestCase):
    def test_tokens(self):
        for read, want in (('Elective Ill', 'Elective III'), ('(CS-Elective IlI) MAD', '(CS-Elective III) MAD'),
                           ('Math l', 'Math I'), ('Calculus |l,', 'Calculus II,'), ('(ll)', '(II)'),
                           ('Lab-IV IIB', 'Lab-IV IIB'), ('Part lA', 'Part IA'), ('! !!', 'I II')):
            self.assertEqual(roman.normalise(read), want, read)

    def test_words_and_numbers_kept(self):
        for text in ('Skill Lab', 'all Ill-posed', 'Year 1 Project', 'Room 11', 'D-11', 'CS LAB 1', 'Cell 1l1l', 'Ali'):
            self.assertEqual(roman.normalise(text), text)


class Axis(unittest.TestCase):
    slots = [(510, 560), (565, 615), (620, 670), (670, 720), (725, 775)]      # unequal gaps

    def test_consistent_rows_untouched_and_gap_filled_from_other_pages(self):
        own = {i: v for i, v in enumerate(self.slots) if i != 2}
        out = timeaxis.complete_rows(5, own, [dict(enumerate(self.slots))] * 3)
        self.assertEqual(out, dict(enumerate(self.slots)))

    def test_no_support_stays_empty(self):
        own = {i: v for i, v in enumerate(self.slots) if i != 2}
        self.assertNotIn(2, timeaxis.complete_rows(5, own, []))

    def test_equal_interval_only_when_the_page_is_equal(self):
        equal = {0: (510, 600), 1: (600, 690), 3: (780, 870)}
        self.assertEqual(timeaxis.complete_rows(4, equal, [])[2], (690, 780))

    def test_clashing_row_is_distrusted(self):
        rows = [(510, 560, 1.0, True), (565, 615, 1.0, True), (530, 670, 0.6, True), (670, 720, 1.0, True)]
        self.assertEqual(sorted(timeaxis.trusted(rows)), [0, 1, 3])

    def test_days_need_majority_and_keep_reads(self):
        self.assertEqual(timeaxis.complete_days(5, {0: 1, 1: 2, 3: 4}, []), {0: 1, 1: 2, 2: 3, 3: 4, 4: 5})
        self.assertEqual(timeaxis.complete_days(3, {0: 1}, []), {0: 1})


def batch(course_at, venue_at, teacher_at):
    """Synthetic records: 12 pages, parallel groups share courses; a room hosts many courses, a teacher few."""
    courses = ['Linear Algebra', 'Operating Systems', 'Applied Physics', 'Computer Networks', 'Data Structures',
               'Functional English']
    teachers = ['Dr. Alpha Khan', 'Mr. Beta Shah', 'Ms. Gamma Ali', 'Dr. Delta Noor', 'Engr. Epsilon', 'Zeta Raza']
    records = []
    for page in range(12):
        for k in range(10):
            day, slot = (k // 2), (k % 2) * 3
            c = (k // 2 + page) % 6 if k % 2 == 0 else (k // 2 + page + 1) % 6
            values = {course_at: courses[c], venue_at: f'R-{100 + (page + 3 * k) % 17}', teacher_at: teachers[c]}
            records.append({'page': (page, 0), 'cond': 'clean', 'col': day, 'r0': slot, 'r1': slot + 2, 'n': k,
                            'slots': {s: [0] for s in values}, 'value': values})
    return records


class Blocks(unittest.TestCase):
    def test_wrapped_line_without_ascenders_stays_in_its_block(self):
        font = ImageFont.truetype('arialbd.ttf', 19)
        img = Image.new('L', (470, 180), 255)
        d = ImageDraw.Draw(img)
        d.text((20, 8), 'Data Communication and Computer', font=font, fill=0)
        d.text((20, 31), 'Networks', font=font, fill=0)                 # no descender: lower ink box
        d.text((150, 100), 'Dr. Somebody', font=font, fill=0)
        blocks = layout_auto.blocks_of(np.array(img), (0, 0, 470, 180))
        self.assertEqual([len(b['lines']) for b in blocks], [2, 1])


class Roles(unittest.TestCase):
    def check(self, course_at, venue_at, teacher_at):
        table, _ = layout_auto.assignments(batch(course_at, venue_at, teacher_at))
        best, lead = layout_auto.choose(table)
        self.assertEqual((best['course'], best['venue']), (course_at, venue_at))
        self.assertGreater(lead, layout_auto.MARGIN)

    def test_template_one(self):
        self.check('LT', 'RB', 'CM')

    def test_template_mirrored(self):
        self.check('CM', 'LT', 'RB')

    def test_left_right_swapped(self):
        self.check('RT', 'LB', 'CM')

    def test_method_modules_see_no_reference(self):
        for name in ('layout_auto', 'auto_obs', 'timeaxis', 'roman'):
            src = (Path(config.ROOT) / 'stairauto' / f'{name}.py').read_text(encoding='utf-8')
            self.assertIsNone(re.search(r'import .*\b(metrics|experiment|realtruth\w*|source_real|pymupdf|fitz|r2data|'
                                        r'role_eval|pipeline)\b|truth_|get_text', src), name)


if __name__ == '__main__':
    unittest.main()
