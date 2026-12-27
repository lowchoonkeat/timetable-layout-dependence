"""Iteration-4 layout rules and dash scoring."""
import re
import unittest
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from stairauto import arms2, config, layout_real2, metrics

FONT = ImageFont.truetype('arialbd.ttf', 20)


def cell(width, texts):
    """texts: (x, y, string) drawn in a cell; returns (gray, bands, box)."""
    img = Image.new('L', (width, 100), 255)
    d = ImageDraw.Draw(img)
    for x, y, t in texts:
        d.text((x, y), t, font=FONT, fill=0)
    gray, box = np.array(img), (0, 0, width, 100)
    return gray, layout_real2._text_segments(gray, box), box


def right(width, text):
    return width - 8 - int(FONT.getlength(text))


def course_lines(width, texts):
    gray, bands, box = cell(width, texts)
    course, venue = layout_real2._course_and_venue(gray, bands, box, 2200, 15.0)
    return len(course), venue is not None


class Layout2(unittest.TestCase):
    def test_teacher_on_room_baseline_is_not_course(self):
        texts = [(8, 5, 'Web Technologies'), (8, 30, 'CS-Someone Bravo'), (right(520, 'N-12'), 30, 'N-12')]
        self.assertEqual(course_lines(520, texts), (1, True))

    def test_wrapped_course_on_room_baseline_is_kept(self):
        texts = [(8, 5, 'Oil and Gas Production'), (8, 30, 'Processing'), (right(270, 'N-2'), 30, 'N-2')]
        self.assertEqual(course_lines(270, texts), (2, True))

    def test_centred_tail_is_cut(self):
        tail = 'Nobody Example'
        gray, bands, box = cell(600, [(8, 5, 'Techno'), (int(300 - FONT.getlength(tail) / 2), 5, tail)])
        seg = (bands[0][0][0], bands[0][0][1], bands[0][-1][2], bands[0][0][3])
        self.assertLess(layout_real2._cut_centred_tail(gray, seg, box)[2], 150)

    def test_dash_forms_score_equal_and_old_rule_remains(self):
        a = dict(course='Health \u2014 II', weekday=1, start='08:30', end='10:00', venue='D-1')
        b = dict(a, course='Health \u2013 II')
        self.assertEqual(metrics.label([a], [b]), [False])
        metrics.DASHES_EQUAL = False
        try:
            self.assertEqual(metrics.label([a], [b]), [True])
        finally:
            metrics.DASHES_EQUAL = True

    def test_teacher_tail_and_prefix_variants(self):
        teachers = {arms2.bare('CS-Alpha Bravo')}
        self.assertEqual(arms2.strip_teacher_tail('Lab-Web Technologies CS-VF-Alpha Bravo', teachers),
                         'Lab-Web Technologies')
        self.assertEqual(arms2.strip_teacher_tail('Lab-Web Technologies', teachers), 'Lab-Web Technologies')

    def test_layout_modules_see_no_reference(self):
        for name in ('layout_real2', 'r2obs'):
            src = (Path(config.ROOT) / 'stairauto' / f'{name}.py').read_text(encoding='utf-8')
            self.assertIsNone(re.search(r'import .*\b(metrics|experiment|realtruth|source_real|pymupdf|fitz|r2data|'
                                        r'pipeline)\b|truth_|get_text', src), name)


if __name__ == '__main__':
    unittest.main()
