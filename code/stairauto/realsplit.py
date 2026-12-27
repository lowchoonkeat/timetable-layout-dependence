"""Group split by section prefix (programme + intake). Reads page titles only."""
import random
import re

import pymupdf

from . import config


def titles():
    """page index -> section title (the large heading line)."""
    out = {}
    with pymupdf.open(config.REAL_PDF) as doc:
        for i, page in enumerate(doc):
            spans = [s for b in page.get_text('dict')['blocks'] for l in b.get('lines', []) for s in l['spans']
                     if s['bbox'][3] < 90]
            big = max(spans, key=lambda s: s['size'], default=None)
            out[i] = re.sub(r'\s*\(Semester.*', '', big['text']).strip() if big else ''
    return out


def group_of(section):
    m = re.match(r'((?:SP|FA)\d\d-[A-Za-z]+)', section)
    return m[1] if m else re.sub(r'[\d\s]+$', '', section)


def split(pages):
    """pages: page indices that carry events. Whole groups go to one split, fractions by page count."""
    names = titles()
    groups = {}
    for p in pages:
        groups.setdefault(group_of(names[p]), []).append(p)
    keys = sorted(groups)
    random.Random(config.REAL_SEED).shuffle(keys)
    targets = {k: v * len(pages) for k, v in config.REAL_FRACTIONS.items()}
    out = {k: {} for k in targets}
    for g in keys:
        # give the group to the split that is furthest below its target share
        name = max(targets, key=lambda k: (targets[k] - sum(map(len, out[k].values()))) / targets[k])
        out[name][g] = groups[g]
    return out


def split_test(test_groups):
    """Split the test groups into T1 (evaluated this round) and T2 (locked for a final version)."""
    keys = sorted(test_groups)
    random.Random(config.REAL_SEED + 1).shuffle(keys)
    return {name: {g: test_groups[g] for g in keys[i::2]} for i, name in enumerate(('T1', 'T2'))}
