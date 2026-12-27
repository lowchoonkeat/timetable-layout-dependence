"""Experiment R: the real CUI Lahore Spring 2024 timetable PDF. Methods only see rasterised pixels."""
import random

import pymupdf
from PIL import Image, ImageDraw

from . import config, experiment, readers, realpages, realsplit, realtruth


class Real:
    def __init__(self, tag, log, test_set='T1'):
        self.tag, self.log, self.test_set = tag, log, test_set
        self.parsed = realtruth.extract()
        event_pages = [p for p, (e, _) in self.parsed.items() if e]
        self.splits = realsplit.split(event_pages)
        self.splits.update(realsplit.split_test(self.splits.pop('test')))
        self.group = {p: g for s in self.splits.values() for g, pages in s.items() for p in pages}
        # first unit = primary (groups, as planned); page-level CRC is a secondary, dependent-pages analysis
        self.units = {'group': lambda p: self.group[p], 'page': lambda p: p}

    def pages(self, split):
        split = self.test_set if split == 'test' else split
        return sorted(p for pages in self.splits[split].values() for p in pages)

    def load(self, split):
        name = self.test_set if split == 'test' else split
        items = realpages.render(self.pages(split), name, self.tag)
        obs = readers.observe(items, self.tag, name, self.log, real=True)
        for o in obs:
            o['vocab_group'] = 'split'  # transductive vocabulary over all unlabelled pages of this split
        truth = {f'{p}/0': [{f: e[f] for f in config.FIELDS} for e in self.parsed[p][0]] for p in self.pages(split)}
        return obs, truth

    def describe(self):
        by_reason = {}
        for _, x in self.parsed.values():
            for reason, _, _ in x:
                by_reason[reason] = by_reason.get(reason, 0) + 1
        sets = {s: {f: {e[f] for p in self.pages(s) for e in self.parsed[p][0]} for f in ('course', 'venue')}
                for s in self.splits}
        overlap = {}
        for f in ('course', 'venue'):
            for a, b in (('dev', 'cal'), ('dev', 'T1'), ('cal', 'T1'), ('dev', 'T2'), ('cal', 'T2'), ('T1', 'T2')):
                overlap[f'{f} {a}&{b}'] = {'shared': len(sets[a][f] & sets[b][f]), a: len(sets[a][f]),
                                           b: len(sets[b][f])}
        return {
            'evaluated_test_set': self.test_set,
            'pages_total': len(self.parsed), 'pages_with_events': sum(bool(e) for e, _ in self.parsed.values()),
            'pages_without_events': sum(not e for e, _ in self.parsed.values()),
            'events_total': sum(len(e) for e, _ in self.parsed.values()),
            'excluded_cells': by_reason,
            'splits': {s: {'groups': len(g), 'pages': len(self.pages(s)),
                           'events': sum(len(self.parsed[p][0]) for p in self.pages(s)),
                           'excluded_cells': sum(len(self.parsed[p][1]) for p in self.pages(s)),
                           'group_names': sorted(g)} for s, g in self.splits.items()},
            'overlap': overlap}

    def extra(self, results, predictions, counts, truth):
        results['experiment'] = f'R (real PDF, automatically derived reference, test set {self.test_set})'
        results['data'] = self.describe()
        # accepted events that sit in a cell the reference could not parse (they count as wrong)
        scale = {c: config.REAL_DPI / 72 / (2 if c == 'half' else 1) for c in config.CONDITIONS}
        boxes = {p: [b for _, b, _ in self.parsed[p][1] if b] for p in self.pages('test')}
        inside = {}
        for label, name, threshold in experiment.variants({'thresholds': results['thresholds']}, self.units):
            n = 0
            for (p, _, c), events in predictions[name].items():
                for e, ok in zip(events, experiment.accepted_flags(events, threshold)):
                    cx, cy = (e['box'][0] + e['box'][2]) / 2 / scale[c], (e['box'][1] + e['box'][3]) / 2 / scale[c]
                    n += bool(ok and any(b[0] <= cx <= b[2] and b[1] <= cy <= b[3] for b in boxes[p]))
            inside[label] = n
        results['accepted_in_excluded_cells'] = inside


def overlays(n=10, seed=config.REAL_SEED, exclude=()):
    """Render the reference boxes and labels over n random event pages for visual checking."""
    parsed = realtruth.extract()
    pages = sorted(random.Random(seed).sample([p for p, (e, _) in parsed.items() if e and p not in exclude], n))
    out = config.RESULTS / 'ref_overlay'
    out.mkdir(parents=True, exist_ok=True)
    k = 150 / 72
    with pymupdf.open(config.REAL_PDF) as doc:
        for p in pages:
            pix = doc[p].get_pixmap(dpi=150)
            img = Image.frombytes('RGB', (pix.width, pix.height), pix.samples)
            d = ImageDraw.Draw(img)
            for e in parsed[p][0]:
                x0, y0, x1, y1 = [v * k for v in e['box']]
                d.rectangle([x0 + 2, y0 + 2, x1 - 2, y1 - 2], outline=(0, 120, 255), width=3)
                label = f"{e['weekday']} {e['start']}-{e['end']} {e['half'] or ''}\n{e['course']}\n{e['venue']}"
                y = y0 + (y1 - y0) * 0.4
                d.rectangle([x0 + 4, y, x1 - 4, y + 48], fill=(255, 255, 190))
                d.multiline_text((x0 + 6, y), label, fill=(0, 0, 200), spacing=2)
            for reason, box, _ in parsed[p][1]:
                if box:
                    x0, y0, x1, y1 = [v * k for v in box]
                    d.rectangle([x0 + 2, y0 + 2, x1 - 2, y1 - 2], outline=(230, 0, 0), width=4)
                    d.text((x0 + 6, (y0 + y1) / 2), 'EXCLUDED ' + reason, fill=(230, 0, 0))
            img.save(out / f'page{p:03d}.png')
    return pages
