"""Rasterise PDF pages (pixels only) and create the degraded conditions."""
import pymupdf
from PIL import Image

from . import config, gen


def render(pages, split, tag):
    """pages: page indices. Returns items (group-less): (page, 0, condition, path)."""
    (config.CACHE / tag / 'images' / split).mkdir(parents=True, exist_ok=True)
    items = []
    with pymupdf.open(config.REAL_PDF) as doc:
        for p in pages:
            paths = {c: gen.image_path(split, p, 0, c, tag) for c in config.CONDITIONS}
            if not all(q.exists() for q in paths.values()):
                pix = doc[p].get_pixmap(dpi=config.REAL_DPI)
                img = Image.frombytes('RGB', (pix.width, pix.height), pix.samples)
                for c, q in paths.items():
                    gen.degrade(img, c, q)
            items += [(p, 0, c, str(q)) for c, q in paths.items()]
    return items
