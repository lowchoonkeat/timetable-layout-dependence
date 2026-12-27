"""Round-2 channel, candidate generation and leakage checks."""
import re
import unittest
from pathlib import Path

from stairauto import arms2, config
from stairauto.channel import Channel, key

W = {r: 1.0 for r in config.READERS}
PARAMS = dict(arms2.DEFAULT, lam=0.25, beta=1.0, gamma=1.0, comp=0)


def cell(values):
    values = list(values) if isinstance(values, (list, tuple)) else [values] * len(config.READERS)
    reads = dict(zip(config.READERS, values))
    return {'raw': {'course': dict(reads), 'venue': dict(reads), 'clean': dict(reads)}}


def channel():
    pairs = []
    for r in config.READERS:
        pairs += [(r, f, s, s) for f in ('course', 'venue') for s in ('O-2', 'O-3', 'D-10', 'Calculus') * 20]
        pairs += [(r, 'venue', 'O-2', '0-2')] * 10
    return Channel(pairs)


def best(field, cells, name):
    f = arms2.Field(cells, name, channel(), W)
    scores = f.scores(PARAMS)
    return [f.form(max(s, key=s.get)) if s else '' for s in scores]


class Round2(unittest.TestCase):
    def test_dash_and_nfkc_key(self):
        self.assertEqual(key('Programming \u2013 \u2161'), key('Programming - II'))

    def test_channel_is_directed(self):
        c = channel()
        self.assertGreater(c.loglik(config.READERS[0], 'venue', 'O-2', '0-2'),
                           c.loglik(config.READERS[0], 'venue', '0-2', 'O-2'))

    def test_legitimate_neighbours_are_not_merged(self):
        for a, b in (('Calculus I', 'Calculus II'), ('B101', 'B107')):
            name = 'course' if ' ' in a else 'venue'
            out = best(None, [cell(a)] * 8 + [cell(b)], name)
            self.assertEqual(out[-1], b)

    def test_room_prefix_shape_is_inferred_from_other_cells(self):
        others = [cell(v) for v in ('D-3', 'D-4', 'N-1', 'N-2', 'A-5', 'B-6', 'D-12', 'C-5') * 3]
        self.assertEqual(best(None, others + [cell('0-2')], 'venue')[-1], 'O-2')

    def test_prefix_completion_only_when_unique_and_seen_elsewhere(self):
        full = 'Applications of Information Technologies'
        garbled = cell(['Applications of Information TecExample', 'Applications of Information TecXy', '', '', ''])
        f = arms2.Field([cell(full)] * 3 + [garbled], 'course', channel(), W)
        self.assertEqual(f.completions(), {3: key(full)})
        g = arms2.Field([cell(full)] * 3 + [cell('Applications of Information Techniques')] * 3 + [garbled],
                        'course', channel(), W)
        self.assertEqual(g.completions(), {})

    def test_method_modules_see_no_reference(self):
        for name in ('arms2', 'channel', 'extra'):
            src = (Path(config.ROOT) / 'stairauto' / f'{name}.py').read_text(encoding='utf-8')
            self.assertIsNone(re.search(r'import .*\b(gen|gen2|metrics|experiment|realtruth|source_real|pymupdf|fitz|'
                                        r'r2data|pipeline)\b|truth_|get_text', src), name)


if __name__ == '__main__':
    unittest.main()
