"""After the round-8 freeze: the sources in use and in frozen_i8/ are the ones recorded in results/freeze_i8.json."""
import hashlib
import json
import unittest

from stairauto import config

FREEZE = config.RESULTS / 'freeze_i8.json'
ROOT = FREEZE.parent.parent


@unittest.skipUnless(FREEZE.exists(), 'round 8 not frozen yet')
class Freeze(unittest.TestCase):
    def test_current_and_copied_sources_match(self):
        freeze = json.loads(FREEZE.read_text(encoding='utf-8'))
        recorded = {**freeze['sources'], **freeze['analysis_sources']}
        for name, digest in recorded.items():
            for base in (ROOT, ROOT / 'frozen_i8'):
                self.assertEqual(hashlib.sha256((base / name).read_bytes()).hexdigest(), digest, f'{base.name}/{name}')

    def test_copied_files_match_their_sums(self):
        for line in (ROOT / 'frozen_i8' / 'SHA256SUMS.txt').read_text(encoding='utf-8').splitlines():
            digest, name = line.split('  ', 1)
            self.assertEqual(hashlib.sha256((ROOT / 'frozen_i8' / name).read_bytes()).hexdigest(), digest, name)


if __name__ == '__main__':
    unittest.main()
