"""Round-2 data roles for experiment R (truth side): dev2 = dev + T1 (5 group folds), cal, T2 (locked)."""
import json
import random

from . import config, r2obs, readers, realpages, realsplit, realtruth, realtruth_r1, stress
from .channel import key

TAG = 'real_98309e82'      # round-1 observations (readers, layout and rendering are unchanged)
SCALES = {'half': 0.5, 'lowres': 0.4}


def scale(condition):
    return config.REAL_DPI / 72 * SCALES.get(condition, 1)


class Data:
    def __init__(self, log):
        self.parsed = realtruth.extract()
        self.old = realtruth_r1.extract()
        # the split is the round-1 split, fixed before the reference was corrected
        splits = realsplit.split([p for p, (e, _) in self.old.items() if e])
        splits.update(realsplit.split_test(splits.pop('test')))
        self.splits = splits
        self.group = {p: g for s in splits.values() for g, pages in s.items() for p in pages}
        self.log = log

    def pages(self, name):
        return sorted(p for pages in self.splits[name].values() for p in pages)

    def observations(self, name):
        """Normal conditions, iteration-4 layout. T2 is only read through observe_t2 after approval."""
        if name == 'T2':
            raise RuntimeError('T2 is locked until the coordinator approves')
        return self._read(realpages.render(self.pages(name), name, TAG), name)

    def observe_t2(self):
        return self._read(realpages.render(self.pages('T2'), 'T2', TAG), 'T2')

    def round1_observations(self, name):
        """Round-1 observations (round-1 layout), used by the round-1 control arms only."""
        obs = json.loads((config.CACHE / TAG / f'obs_{name}.json').read_text(encoding='utf-8'))
        assert sorted({o['inst'] for o in obs}) == self.pages(name)
        return self._pooled(obs)

    def round1_stress(self, name, pages=None):
        items = stress.render(pages or self.pages(name), name)
        return self._pooled(readers.observe(items, TAG, 'stress_' + name, self.log, real=True))

    def round1_t2(self):
        items = realpages.render(self.pages('T2'), 'T2', TAG)
        return self._pooled(readers.observe(items, TAG, 'T2', self.log, real=True))

    @staticmethod
    def _pooled(obs):
        for o in obs:
            o['vocab_group'] = 'pool'
        return obs

    def stress_observations(self, name, pages=None):
        """Stress conditions, secondary analysis only."""
        return self._read(stress.render(pages or self.pages(name), name), 'stress_' + name)

    def _read(self, items, name):
        return self._pooled(r2obs.observe(items, name, self.log))

    def truth(self, pages, parsed=None):
        parsed = parsed or self.parsed
        return {f'{p}/0': [{f: e[f] for f in config.FIELDS} for e in parsed[p][0]] for p in pages}

    def cell_truth(self, obs, cell):
        """Reference event whose ruled box contains the centre of an observed cell, else None."""
        k = scale(obs['condition'])
        cx, cy = (cell['box'][0] + cell['box'][2]) / 2 / k, (cell['box'][1] + cell['box'][3]) / 2 / k
        for e in self.parsed[obs['inst']][0]:
            b = e['box']
            if b[0] <= cx <= b[2] and b[1] <= cy <= b[3]:
                return e
        return None

    def channel_pairs(self, observations, pages, readers_):
        from .arms2 import lines_of
        out = []
        for o in observations:
            if o['inst'] not in pages:
                continue
            for cell in o['events']:
                t = self.cell_truth(o, cell)
                if t is None:
                    continue
                for r in readers_:
                    lines = lines_of(cell, r)
                    out.append((r, 'course', key(t['course']), key(' '.join(x for x in lines[:-1] if x))))
                    out.append((r, 'venue', key(t['venue']), key(lines[-1]) if lines else ''))
        return out

    def in_excluded(self, obs_key, event, reason):
        p, _, c = obs_key
        k = scale(c)
        cx, cy = (event['box'][0] + event['box'][2]) / 2 / k, (event['box'][1] + event['box'][3]) / 2 / k
        return any(r == reason and b and b[0] <= cx <= b[2] and b[1] <= cy <= b[3]
                   for r, b, _ in self.parsed[p][1])
