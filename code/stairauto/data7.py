"""Round-7 data roles (truth side): the school-1 split of earlier rounds plus COMSATS 2026 as dev26 / cal26.

COMSATS page ids are shifted by OFFSET so that they never collide with school-1 page numbers.
"""
from . import config, r2data, ref_comsats2026, split26

OFFSET = 10000
PDF = config.ROOT.parent / 'external-comsats2026' / '20260413-1730-classes.pdf'
IMAGES = config.CACHE / 'ext_new' / 'comsats2026' / 'images'     # rendered by the confirmation run; readings are not reused


class Data7(r2data.Data):
    def __init__(self, log):
        super().__init__(log)
        parsed = ref_comsats2026.parse([str(PDF)])
        self.dev26, self.cal26 = [], []
        for pid, record in sorted(parsed.items()):
            page = OFFSET + pid
            self.parsed[page] = (record['events'], [])
            self.group[page] = 'c26:' + record['group']
            (self.dev26 if split26.is_dev26(record['group']) else self.cal26).append(page)


def c26_items(conditions):
    """(inst, page, condition, path) of every COMSATS page image, dev26 and cal26 together (one timetable)."""
    out = []
    for c in conditions:
        for path in sorted(IMAGES.glob(f'*_0_{c}.{"jpg" if c in ("jpeg40", "lowres") else "png"}')):
            out.append((OFFSET + int(path.name.split('_')[0]), 0, c, str(path)))
    return out
