"""DSU external test: adapter rules, reference helpers, separation of method and reference code."""
import re
import unittest
from pathlib import Path

import cv2
import numpy as np
import pymupdf

from stairauto import config, layout_dsu, realtruth_dsu


def page_gray(page):
    with pymupdf.open(realtruth_dsu.DATA / '19-sepCS.pdf') as doc:
        pix = doc[page].get_pixmap(dpi=config.REAL_DPI, colorspace=pymupdf.csGRAY)
    return np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width).copy()


class Adapter(unittest.TestCase):
    def test_fields_room_course_teacher(self):
        box = (100, 100, 500, 400)
        bands = [[(110, 108, 160, 126)], [(200, 200, 400, 225)], [(230, 228, 370, 253)], [(390, 370, 492, 388)]]
        course, room = layout_dsu.fields(bands, box, 2200, 1700)
        self.assertEqual(room, (110, 108, 160, 126))
        self.assertEqual(course, [(200, 200, 400, 225), (230, 228, 370, 253)])

    def test_adaptation_pages(self):
        ref = realtruth_dsu.extract(realtruth_dsu.ADAPT)
        k = config.REAL_DPI / 72
        for pid in realtruth_dsu.ADAPT:
            found = layout_dsu.analyse(page_gray(pid))
            self.assertEqual((len(found['times']), len(found['header'])), (9, 5))
            self.assertEqual(len(found['events']), len(ref[pid]['events']))
            for cell in found['times']:
                self.assertEqual(len(cell['lines']), 2)
            for cell in found['events']:
                self.assertTrue(all(cell['lines']))

    def test_reference_times(self):
        self.assertEqual([realtruth_dsu.minutes(t) for t in ('08:30', '12:05PM', '01:00', '01:50PM', '11:10AM')],
                         [510, 725, 780, 830, 670])

    def test_method_modules_see_no_reference(self):
        for name in ('layout_dsu', 'ext_obs'):
            src = (Path(config.ROOT) / 'stairauto' / f'{name}.py').read_text(encoding='utf-8')
            self.assertIsNone(re.search(r'import .*\b(metrics|experiment|realtruth\w*|source_real|pymupdf|fitz|r2data|'
                                        r'pipeline)\b|truth_|get_text', src), name)




class Degraded(unittest.TestCase):
    def test_grid_on_degraded_adaptation_pages(self):
        ref = realtruth_dsu.extract(realtruth_dsu.ADAPT)
        for pid in realtruth_dsu.ADAPT:
            gray = page_gray(pid)
            for name, image in (('blur', cv2.GaussianBlur(gray, (0, 0), 1.5)),
                                ('half', cv2.resize(gray, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_LANCZOS4))):
                found = layout_dsu.analyse(image)
                self.assertIsNotNone(found, name)
                self.assertEqual((len(found['times']), len(found['header']), len(found['events'])),
                                 (9, 5, len(ref[pid]['events'])), name)


if __name__ == '__main__':
    unittest.main()
