"""Iteration 7: data split, fill removal, line cutting, line-shape check, GPU recognition."""
import unittest

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from stairauto import data7, defill, gpu_rec, layout_auto, obs_i7, pipeline, split26

FONT = ImageFont.truetype('arialbd.ttf', 19)
BOX = (10, 10, 330, 190)


def cell(colour=None, texts=(), background=(255, 255, 255), corner=80):
    """A ruled cell with a solid corner triangle and text; -> (rgb BGR, gray)."""
    img = Image.new('RGB', (340, 200), (255, 255, 255))
    d = ImageDraw.Draw(img)
    d.rectangle([9, 9, 330, 190], fill=background, outline=(0, 0, 0))
    if colour:
        d.polygon([(10, 10), (10 + corner, 10), (10, 10 + corner)], fill=colour)
    for x, y, t in texts:
        d.text((x, y), t, font=FONT, fill=(0, 0, 0))
    rgb = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
    return rgb, cv2.cvtColor(rgb, cv2.COLOR_BGR2GRAY)


def lines(rgb, gray):
    clean, unit = defill.page(rgb, gray, [BOX], [BOX])
    canvas, ox, oy, grown = defill.cell_canvas(defill.unruled(clean, [BOX]), BOX, unit)
    local = (grown[0] - ox, grown[1] - oy, grown[2] - ox, grown[3] - oy)
    blocks = obs_i7.merge_right(layout_auto.blocks_of(canvas, local), local)
    return [[(s[0] + ox, s[1] + oy, s[2] + ox, s[3] + oy) for s in b['lines']] for b in blocks], canvas, ox, oy


class Split(unittest.TestCase):
    def test_split_is_fixed_by_the_group_name(self):
        self.assertEqual([split26.is_dev26(n) for n in ('a', 'b', 'c', 'd')],
                         [__import__('hashlib').sha256(('i7|' + n).encode()).digest()[0] % 2 == 0 for n in 'abcd'])

    def test_dev26_and_cal26_share_no_group(self):
        data = data7.Data7(lambda *a: None)
        dev, cal = {data.group[p] for p in data.dev26}, {data.group[p] for p in data.cal26}
        self.assertFalse(dev & cal)
        self.assertEqual(len(data.dev26) + len(data.cal26), 270)
        self.assertTrue(all(p >= data7.OFFSET for p in data.dev26 + data.cal26))


class Fill(unittest.TestCase):
    def test_corner_triangle_does_not_join_the_text(self):
        for colour in ((0, 128, 128), (255, 120, 0), (200, 240, 200)):
            blocks, canvas, ox, oy = lines(*cell(colour, [(120, 14, 'Data Structures'), (20, 165, 'N-24')]))
            boxes = [s for b in blocks for s in b]
            self.assertEqual(len(boxes), 2, (colour, boxes))
            self.assertTrue(all(s[3] - s[1] < 30 for s in boxes), (colour, boxes))

    def test_text_over_the_fill_is_kept(self):
        rgb, gray = cell((0, 200, 200), [(40, 14, 'Exploring Skills')])
        clean, _ = defill.page(rgb, gray, [BOX], [BOX])
        _, plain = cell(None, [(40, 14, 'Exploring Skills')])
        ink = lambda g: int((g[12:40, 30:250] < 100).sum())
        self.assertGreater(ink(clean), 0.9 * ink(plain))
        self.assertEqual(int((clean[60:80, 12:30] < 200).sum()), 0)     # the fill itself is white

    def test_shaded_cell_is_not_blanked(self):
        rgb, gray = cell(None, [(60, 80, 'Applied Physics')], background=(180, 220, 255))
        clean, _ = defill.page(rgb, gray, [BOX], [BOX])
        self.assertGreater(int((clean[75:105, 60:260] < 100).sum()), 300)
        self.assertGreater(float(np.median(clean[20:60, 20:300])), 240)

    def test_character_on_the_right_border_is_not_cut(self):
        width = int(FONT.getlength('Entrepreneurship'))
        blocks, *_ = lines(*cell(None, [(330 - width, 14, 'Entrepreneurship')]))
        self.assertGreaterEqual(max(s[2] for b in blocks for s in b), 328)

    def test_right_aligned_wrapped_name_is_one_block(self):
        a, b = int(FONT.getlength('Object Oriented ')), int(FONT.getlength('Programing '))
        blocks, *_ = lines(*cell((0, 128, 128), [(326 - a, 14, 'Object Oriented'), (328 - b, 36, 'Programing')]))
        self.assertEqual([len(x) for x in blocks], [2])
        self.assertLess(blocks[0][0][1], blocks[0][1][1])
        self.assertEqual(obs_i7.anchor(blocks[0], BOX, 19)[0], 'R')


class Shape(unittest.TestCase):
    def test_odd_line_boxes_are_not_eligible(self):
        obs = [{'inst': 1, 'page': 0, 'condition': 'clean',
                'events': [{'box': (0, 0, 9, 9), 'odd': 2.6, 'solid': 0.0}, {'box': (10, 0, 19, 9), 'odd': 1.8, 'solid': 0.5},
                           {'box': (20, 0, 29, 9), 'odd': 1.8, 'solid': 0.01}]}]
        preds = {(1, 0, 'clean'): [{'box': c['box'], 'eligible': True, 'score': 0.9} for c in obs[0]['events']]}
        pipeline.check_shape(preds, obs)
        self.assertEqual([e['eligible'] for e in preds[1, 0, 'clean']], [False, False, True])


class Gpu(unittest.TestCase):
    def strips(self):
        out = []
        for text in ('Data Structures', 'N-24', 'Lab-Software Quality Engineering and Management', 'SE Lab-B (C-19)'):
            img = Image.new('L', (int(FONT.getlength(text)) + 20, 30), 255)
            ImageDraw.Draw(img).text((10, 4), text, font=FONT, fill=0)
            out.append(gpu_rec.strip_of(np.array(img), (10, 6, img.width - 10, 25)))
        return out

    def test_repeatable_batch_independent_and_as_on_cpu(self):
        for m in gpu_rec.MODELS:
            self.assertEqual(gpu_rec.session(m)[0].get_providers()[0], 'CUDAExecutionProvider')
            one = gpu_rec.recognise(self.strips(), m)
            self.assertEqual(one, gpu_rec.recognise(self.strips(), m))
            self.assertEqual([t for t, _, _ in one], [t for t, _, _ in gpu_rec.recognise(self.strips(), m, batch=8)])
            self.assertEqual([t for t, _, _ in one], [t for t, _, _ in gpu_rec.recognise(self.strips(), m, cpu=True)])


if __name__ == '__main__':
    unittest.main()
