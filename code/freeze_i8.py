"""Freeze a round-8 iteration: model, thresholds, margin and source hashes to one file, sources to frozen_i8/.

    freeze_i8.py N        (N = the selected iteration of run_i8.py; never overwrites)
"""
import hashlib
import json
import shutil
import sys

from run_i8 import source_hashes
from stairauto import config

OUT = config.RESULTS / 'freeze_i8.json'
ROOT = OUT.parent.parent
FROZEN = ROOT / 'frozen_i8'


def main(iteration):
    if OUT.exists() or FROZEN.exists():
        raise SystemExit(f'{OUT} or {FROZEN} exists; frozen files are never overwritten')
    built = json.loads((config.CACHE / 'auto_i8' / f'model_iter{iteration}.json').read_text(encoding='utf-8'))
    now = source_hashes()
    changed = sorted(k for k in {*now, *built['sources']} if now.get(k) != built['sources'].get(k))
    if changed:
        raise SystemExit(f'sources changed since iteration {iteration} was run: {changed}')
    files = [*ROOT.glob('*.py'), ROOT / 'ocr_win.ps1', *ROOT.glob('requirements-gpu*.txt'),
             *ROOT.glob('stairauto/*.py'), *ROOT.glob('tests/*.py')]
    sums = []
    for f in sorted(files):
        relative = f.relative_to(ROOT)
        (FROZEN / relative).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(f, FROZEN / relative)
        sums.append(f'{hashlib.sha256(f.read_bytes()).hexdigest()}  {relative.as_posix()}')
    (FROZEN / 'SHA256SUMS.txt').write_text('\n'.join(sums) + '\n', encoding='utf-8')
    built['analysis_sources'] = {'ab_test.py': hashlib.sha256((ROOT / 'ab_test.py').read_bytes()).hexdigest()}
    OUT.write_text(json.dumps(built), encoding='utf-8')
    print('written', OUT)
    print('sha256', hashlib.sha256(OUT.read_bytes()).hexdigest())


if __name__ == '__main__':
    main(int(sys.argv[1]))
