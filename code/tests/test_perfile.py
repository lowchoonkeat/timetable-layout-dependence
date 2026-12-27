"""Pooling of the per-file batches (secondary analysis)."""
import unittest

import run_ext_i8_perfile as P
from stairauto import experiment


class Pool(unittest.TestCase):
    def test_withheld_file_counts_as_missed(self):
        event = {'course': 'C', 'weekday': 1, 'start': '08:00', 'end': '09:00', 'venue': 'V', 'eligible': True,
                 'box': [0, 0, 1, 1]}
        a = [(0, 0, 'clean', 'a.png')]
        b = [(1, 0, 'clean', 'b.png')]
        pooled = P.pool_preds([({'M4': {(0, 0, 'clean'): [event]}}, a), (None, b)], ['M4'])
        self.assertEqual(sorted(pooled['M4']), [(0, 0, 'clean'), (1, 0, 'clean')])
        truth = [{f: event[f] for f in ('course', 'weekday', 'start', 'end', 'venue')}]
        table, _ = experiment.table_for(pooled['M4'], {'0/0': truth, '1/0': truth}, None, str, ('clean',))
        self.assertAlmostEqual(table['all']['coverage'], 0.5)
        self.assertAlmostEqual(table['all']['F1'], 2 / 3)


if __name__ == '__main__':
    unittest.main()
