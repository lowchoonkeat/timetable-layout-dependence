"""Iteration 6: merge rules, fragment features, input check and the withholding path."""
import json
import re
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

import run_ext_new
from stairauto import arms2, config, layout_auto, pipeline

FONT = ImageFont.truetype('arialbd.ttf', 19)


def draw(size, texts):
    img = Image.new('L', size, 255)
    d = ImageDraw.Draw(img)
    for x, y, t in texts:
        d.text((x, y), t, font=FONT, fill=0)
    return np.array(img)


class Merge(unittest.TestCase):
    def test_line_beside_an_offset_venue_stays_in_the_course_block(self):
        gray = draw((235, 88), [(10, 3, 'Business'), (10, 25, 'Communication'), (10, 47, 'Workshop'),
                                (185, 62, 'N-23')])
        blocks = layout_auto.blocks_of(gray, (0, 0, 235, 88))
        self.assertEqual(sorted(len(b['lines']) for b in blocks), [1, 3])
        course = max(blocks, key=lambda b: len(b['lines']))
        self.assertEqual(layout_auto.anchor(course['lines'], (0, 0, 235, 88), 19)[1], 'T')

    def test_single_low_letter_on_the_next_line_joins(self):
        gray = draw((235, 180), [(9, 8, 'Process Instrumentatio'), (9, 30, 'n'), (30, 90, 'Dr. Someone')])
        blocks = layout_auto.blocks_of(gray, (0, 0, 235, 180))
        self.assertEqual([len(b['lines']) for b in blocks], [2, 1])


class Fragments(unittest.TestCase):
    def test_line_evidence(self):
        lines = [(8, 0, 200, 14), (8, 20, 100, 34), (60, 100, 160, 114), (180, 150, 220, 164)]
        count, width, tail = layout_auto.fragments(lines, [0], [3], set())
        self.assertEqual((round(count, 3), tail), (round(2 / 3, 3), 1.0))
        self.assertAlmostEqual(width, (92 + 100) / (192 + 92 + 100 + 40))
        self.assertEqual(layout_auto.fragments(lines, [0, 1], [3], {2}), [0.0, 0.0, 0.0])

    def test_prefix_support_counts_longer_courses_only(self):
        event = lambda c: {'course': c, 'raw': {'frag': [0, 0, 0]}, 'features': []}
        run = object.__new__(arms2.Run)
        run.pages = {'p': [event('Business Communication'), event('Business Communication Workshop'),
                           event('Business Communication Workshop'), event('Business Comm')]}
        run.groups = {'g': ['p']}
        run._fragment_features()
        support = [e['features'][2] for e in run.pages['p']]
        self.assertAlmostEqual(support[0], np.log1p(2))
        self.assertEqual(support[1:], [0.0, 0.0, 0.0])            # no longer course; no cut inside a word


class Check(unittest.TestCase):
    def test_small_text_accepts_nothing(self):
        obs = [{'inst': 1, 'page': 0, 'condition': 'clean', 'text_height': 5.0},
               {'inst': 2, 'page': 0, 'condition': 'clean', 'text_height': 12.0}]
        preds = {(i, 0, 'clean'): [{'eligible': True, 'score': 1.0}] for i in (1, 2)}
        pipeline.check_input(preds, obs, 6.0)
        self.assertEqual([preds[i, 0, 'clean'][0]['eligible'] for i in (1, 2)], [False, True])

    def test_ablation_zeroes_only_its_columns(self):
        pages = {'k': [{'features': [9.0, 1.0, 2.0, 3.0, 4.0]}]}
        self.assertEqual(pipeline.view(pages, (2,))['k'][0]['features'], [9.0, 1.0, 2.0, 0.0, 4.0])
        self.assertEqual(pages['k'][0]['features'], [9.0, 1.0, 2.0, 3.0, 4.0])

    def test_switch_restores_the_old_arms(self):
        before = list(pipeline.TABLE), list(pipeline.GATED_ALL), dict(pipeline.GATED)
        pipeline.fragments_on()
        self.assertIn('M4-nofrag', pipeline.TABLE)
        pipeline.fragments_off()
        self.assertEqual((pipeline.TABLE, pipeline.GATED_ALL, pipeline.GATED), before)


class Withheld(unittest.TestCase):
    def test_no_layout_withholds_without_error(self):
        raw = [{'path': 'x', 'inst': 0, 'page': 0, 'condition': 'clean', 'layout_ok': False, 'header': [],
                'times': [], 'events': [], 'pm_below': 8, 'sharpness': 0.0, 'width': 10, 'height': 10}]
        obs, info = layout_auto.compose(raw)
        self.assertTrue(info['withheld'])
        self.assertIsNone(info['roles'])
        self.assertEqual((obs[0]['events'], obs[0]['layout_ok']), ([], False))


class ExternalScript(unittest.TestCase):
    def test_withheld_batch_is_reported_not_crashed(self):
        raw = [{'path': 'x', 'inst': 0, 'page': 0, 'condition': 'clean', 'layout_ok': False, 'header': [],
                'times': [], 'events': [], 'pm_below': 8, 'sharpness': 0.0, 'width': 10, 'height': 10}]
        info, preds = run_ext_new.predict({'margin': layout_auto.MARGIN}, raw)
        self.assertTrue(info['withheld'])
        self.assertIsNone(preds)

    def test_changed_source_stops_the_run(self):
        with tempfile.TemporaryDirectory() as d:
            frozen = Path(d) / 'f.json'
            frozen.write_text(json.dumps({'sources': {**run_ext_new.source_hashes(), 'stairauto/pipeline.py': '0'}}))
            with self.assertRaises(SystemExit):
                run_ext_new.load_frozen(frozen)

    def test_reference_is_imported_only_after_predictions(self):
        src = (Path(config.ROOT) / 'run_ext_new.py').read_text(encoding='utf-8')
        self.assertGreater(src.index('importlib.import_module'), src.index('pipeline.dump('))
        self.assertIsNone(re.search(r'import .*(realtruth|r2data)', src))


if __name__ == '__main__':
    unittest.main()
