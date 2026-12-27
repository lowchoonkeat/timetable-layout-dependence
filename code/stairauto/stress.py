"""Pre-declared stress conditions (secondary analysis only; parameters fixed before any result):
lowres = the 200 dpi page scaled to 0.4 then JPEG quality 30;
occlude = 6 opaque black rectangles per page, 8% of page width x 4% of page height, uniform inside the
ruled table (header row and day column included), seed = page index.
Rendering uses the PDF vector ruling for the table extent, so this is experiment-side code."""
import random

import pymupdf
from PIL import Image, ImageDraw

from . import config, realtruth

CONDITIONS = ('lowres', 'occlude')


def path(split, page, condition):
    ext = 'jpg' if condition == 'lowres' else 'png'
    return config.CACHE / 'real_r2b' / 'stress' / split / f'{page:03d}_0_{condition}.{ext}'


def render(pages, split):
    items = []
    path(split, 0, 'lowres').parent.mkdir(parents=True, exist_ok=True)
    with pymupdf.open(config.REAL_PDF) as doc:
        for p in pages:
            paths = {c: path(split, p, c) for c in CONDITIONS}
            if not all(q.exists() for q in paths.values()):
                pix = doc[p].get_pixmap(dpi=config.REAL_DPI)
                img = Image.frombytes('RGB', (pix.width, pix.height), pix.samples)
                small = img.resize((round(img.width * 0.4), round(img.height * 0.4)), Image.LANCZOS)
                small.save(paths['lowres'], quality=30)
                horiz, vert = realtruth._segments(doc[p])
                k = config.REAL_DPI / 72
                x0, x1 = min(v[0] for v in vert) * k, max(v[0] for v in vert) * k
                y0, y1 = min(h[0] for h in horiz) * k, max(h[0] for h in horiz) * k
                w, h = 0.08 * img.width, 0.04 * img.height
                rng = random.Random(p)
                d = ImageDraw.Draw(img)
                for _ in range(6):
                    x, y = rng.uniform(x0, x1 - w), rng.uniform(y0, y1 - h)
                    d.rectangle([x, y, x + w, y + h], fill=(0, 0, 0))
                img.save(paths['occlude'])
            items += [(p, 0, c, str(q)) for c, q in paths.items()]
    return items
