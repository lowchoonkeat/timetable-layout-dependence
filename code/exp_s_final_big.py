"""Round 10, amendment 1 (results/rounds.md): `prepare tcd` for pages too large for Windows OCR.

    exp_s_final_big.py prepare tcd    (.venv)     the frozen prepare step, with readers.windows_ocr wrapped

Two TCD pages give a 2x view with a side over the limit of Windows.Media.Ocr (10000 pixels), and the engine raises.
Only such an image is shrunk to fit (INTER_AREA) before OCR and its word boxes are scaled back; every other image
and all frozen code are unchanged. The wrapper is installed at module level, so that the spawned CPU workers, which
import this script again as __mp_main__, get it too.
"""
import functools
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

import exp_s_final
from stairauto import readers

MAX_SIDE = 10000    # Windows.Media.Ocr.OcrEngine.MaxImageDimension as measured on this PC


def image_size(path):
    """(width, height) from the header only; PIL's decompression-bomb limit neither warns nor raises here."""
    limit, Image.MAX_IMAGE_PIXELS = Image.MAX_IMAGE_PIXELS, None
    try:
        with Image.open(path) as im:
            return im.size
    finally:
        Image.MAX_IMAGE_PIXELS = limit


def shrink(path, size, work):
    """A copy of an oversized image that fits, written to work. Returns (its path, its (width, height))."""
    w, h = size
    new = tuple(max(1, side * MAX_SIDE // max(w, h)) for side in size)
    img = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_UNCHANGED)
    with tempfile.NamedTemporaryFile(dir=work, prefix=f'{Path(path).stem}__fit_', suffix='.png', delete=False) as tmp:
        out = tmp.name
    small = cv2.resize(img, new, interpolation=cv2.INTER_AREA)
    cv2.imencode('.png', small, [cv2.IMWRITE_PNG_COMPRESSION, 1])[1].tofile(out)
    name = Path(path).name.encode('ascii', 'backslashreplace').decode()    # the console may be cp1252
    print(f'  shrunk for Windows OCR: {name} {w}x{h} -> {new[0]}x{new[1]}', flush=True)
    return out, new


def fit_to_engine(original):
    """readers.windows_ocr for images of any size; the same signature and result."""
    @functools.wraps(original)
    def windows_ocr(paths, work, procs=6):
        sizes = {p: image_size(p) for p in paths}
        big = {p: s for p, s in sizes.items() if max(s) > MAX_SIDE}
        if not big:
            return original(paths, work, procs)
        small = {p: shrink(p, s, work) for p, s in big.items()}
        got = original([small[p][0] if p in small else p for p in paths], work, procs)
        out = {}
        for p in paths:
            if p not in small:
                if p in got:
                    out[p] = got[p]
                continue
            copy, (nw, nh) = small[p]
            if copy in got:
                fx, fy = sizes[p][0] / nw, sizes[p][1] / nh
                out[p] = [{**d, 'x': d['x'] * fx, 'y': d['y'] * fy, 'w': d['w'] * fx, 'h': d['h'] * fy}
                          for d in got[copy]]
        return out

    windows_ocr.fit_original = original    # also the mark that it is wrapped already
    return windows_ocr


if not hasattr(readers.windows_ocr, 'fit_original'):
    readers.windows_ocr = fit_to_engine(readers.windows_ocr)


def main(argv):
    if argv != ['prepare', 'tcd']:
        raise SystemExit(f'only "prepare tcd" is accepted (amendment 1), not {argv}')
    exp_s_final.main(argv)


if __name__ == '__main__':
    main(sys.argv[1:])
