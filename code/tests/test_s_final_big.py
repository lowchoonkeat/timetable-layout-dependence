"""Round 10, amendment 1: exp_s_final_big on mocks and synthetic images only (no test-school material)."""
import json
import os
import subprocess
import sys
import tempfile
import unittest
import warnings
from pathlib import Path
from unittest import mock

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import exp_s_final_big as big
from stairauto import config, readers


def blank(path, width, height):
    cv2.imencode('.png', np.full((height, width), 255, np.uint8))[1].tofile(str(path))
    return str(path)


class TestMocked(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.work = Path(tmp.name)

    def test_installed_once(self):
        self.assertTrue(hasattr(readers.windows_ocr, 'fit_original'))
        self.assertFalse(hasattr(readers.windows_ocr.fit_original, 'fit_original'))
        before = readers.windows_ocr
        import importlib
        importlib.reload(big)
        self.assertIs(readers.windows_ocr, before)

    def test_small_images_go_through_unchanged(self):
        paths = [blank(self.work / 'a.png', 300, 200), blank(self.work / 'b.png', big.MAX_SIDE, 20)]
        result = {p: [] for p in paths}
        original = mock.Mock(return_value=result)
        got = big.fit_to_engine(original)(paths, self.work, 2)
        self.assertIs(got, result)
        original.assert_called_once_with(paths, self.work, 2)
        self.assertIs(original.call_args.args[0], paths)
        self.assertEqual(sorted(p.name for p in self.work.iterdir()), ['a.png', 'b.png'])

    def test_oversized_paths_and_boxes(self):
        small = blank(self.work / 'small.png', 300, 200)
        wide = blank(self.work / 'w\u00ecde \u8868.png', 12501, 333)
        tall = blank(self.work / 'tall.png', 3, 20001)
        seen = {}

        def original(paths, work, procs=6):
            seen['paths'], seen['procs'] = list(paths), procs
            seen['sizes'] = [big.image_size(p) for p in paths]
            return {p: [{'t': Path(p).name, 'x': 100, 'y': 10, 'w': 50, 'h': 20}] for p in paths}

        limit = Image.MAX_IMAGE_PIXELS
        got = big.fit_to_engine(original)([small, wide, tall], self.work)
        self.assertEqual(Image.MAX_IMAGE_PIXELS, limit)
        self.assertEqual(seen['procs'], 6)
        self.assertEqual(seen['paths'][0], small)
        self.assertNotIn(wide, seen['paths'])
        self.assertNotIn(tall, seen['paths'])
        self.assertEqual(seen['sizes'], [(300, 200), (10000, 266), (1, 10000)])
        self.assertEqual(list(got), [small, wide, tall])
        self.assertEqual(got[small], [{'t': 'small.png', 'x': 100, 'y': 10, 'w': 50, 'h': 20}])
        for path, (fx, fy) in ((wide, (12501 / 10000, 333 / 266)), (tall, (3 / 1, 20001 / 10000))):
            word = got[path][0]
            for key, want in (('x', 100 * fx), ('y', 10 * fy), ('w', 50 * fx), ('h', 20 * fy)):
                self.assertAlmostEqual(word[key], want)

    def test_no_bomb_warning_or_error(self):
        path = blank(self.work / 'a.png', 300, 200)
        with mock.patch.object(Image, 'MAX_IMAGE_PIXELS', 100), warnings.catch_warnings():
            warnings.simplefilter('error')
            self.assertEqual(big.image_size(path), (300, 200))
            self.assertEqual(Image.MAX_IMAGE_PIXELS, 100)

    def test_only_prepare_tcd(self):
        with mock.patch.object(big.exp_s_final, 'main') as frozen:
            for argv in ([], ['prepare', 'excelsior'], ['predict', 'tcd'], ['prepare', 'tcd', '--gpu'], ['run-all']):
                with self.assertRaises(SystemExit):
                    big.main(argv)
            frozen.assert_not_called()
            big.main(['prepare', 'tcd'])
            frozen.assert_called_once_with(['prepare', 'tcd'])


class TestEngine(unittest.TestCase):
    """The real Windows OCR on a synthetic page wider than its limit."""

    def test_oversized_page(self):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            # one straight row: words on a slope make the engine report boxes in de-skewed coordinates
            image = Image.new('L', (12000, 1400), 255)
            draw, font = ImageDraw.Draw(image), ImageFont.truetype('arial.ttf', 220)
            drawn = {}
            for word, at in (('Monday', (600, 600)), ('Lecture', (5200, 600)), ('Library', (10400, 600))):
                draw.text(at, word, 0, font)
                x0, y0, x1, y1 = draw.textbbox(at, word, font=font)
                ink = np.argwhere(np.asarray(image.crop((x0 - 20, y0 - 20, x1 + 20, y1 + 20))) < 128)    # (y, x)
                (top, left), (bottom, right) = ink.min(0), ink.max(0) + 1
                drawn[word] = (x0 - 20 + left, y0 - 20 + top, x0 - 20 + right, y0 - 20 + bottom)
            path = str(work / 'huge.png')
            image.save(path)
            with self.assertRaises(subprocess.CalledProcessError):
                readers.windows_ocr.fit_original([path], work, 1)
            words = {d['t']: d for d in readers.windows_ocr([path], work, 1)[path]}
        self.assertEqual(set(words), set(drawn))
        for word, (x0, y0, x1, y1) in drawn.items():
            d = words[word]
            got = (d['x'], d['y'], d['x'] + d['w'], d['y'] + d['h'])
            off = [round(float(a - b), 1) for a, b in zip(got, (x0, y0, x1, y1))]
            print(f'  {word}: box minus drawn ink {off}')
            self.assertLessEqual(max(map(abs, off)), 12, word)    # 10 pixels of the shrunken image


# The helper never imports exp_s_final_big. It only names it as the main script, which is what spawn reads to decide
# what a child re-imports as __mp_main__; so a patch seen in the child comes from that re-import alone.
HELPER = '''
import json, sys
from concurrent.futures import ProcessPoolExecutor
sys.path[:0] = [ROOT]
import probe
if __name__ == '__main__':
    if sys.argv[1] == 'patched':
        sys.modules['__main__'].__file__ = ROOT + '/exp_s_final_big.py'
    with ProcessPoolExecutor(1) as pool:
        print(json.dumps(pool.submit(probe.look).result()))
'''
PROBE = '''
import sys
def look():
    from stairauto import wide_input            # the module whose call to readers.windows_ocr the CPU step uses
    f = wide_input.readers.windows_ocr
    main = sys.modules.get('__mp_main__')
    return {'wrapped': hasattr(f, 'fit_original'), 'twice': hasattr(getattr(f, 'fit_original', None), 'fit_original'),
            'main': getattr(main, '__file__', None), 'from': f.__globals__['__name__']}
'''


class TestSpawn(unittest.TestCase):
    def look(self, mode):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / 'probe.py').write_text(PROBE, encoding='utf-8')
            (Path(tmp) / 'helper.py').write_text(f'ROOT = {config.ROOT.as_posix()!r}\n{HELPER}', encoding='utf-8')
            run = subprocess.run([sys.executable, str(Path(tmp) / 'helper.py'), mode], capture_output=True, text=True,
                                 env={**os.environ, 'CUDA_VISIBLE_DEVICES': ''}, timeout=300)
        self.assertEqual(run.returncode, 0, run.stderr)
        return json.loads(run.stdout.splitlines()[-1])

    def test_child_gets_the_patch_through_mp_main(self):
        got = self.look('patched')
        self.assertEqual((got['wrapped'], got['twice'], got['from']), (True, False, '__mp_main__'))
        self.assertEqual(Path(got['main']).name, 'exp_s_final_big.py')

    def test_control_child_without_it_is_not_patched(self):
        self.assertFalse(self.look('plain')['wrapped'])


if __name__ == '__main__':
    unittest.main()
