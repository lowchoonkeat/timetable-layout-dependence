"""One command for experiment R (real PDF, primary) and experiment S (synthetic, supplement).

    python run_all.py --exp R --dev-only                      development only; never touches cal or test
    python run_all.py --exp R --round 1 --note "..."          dev -> cal -> freeze -> test set T1
    python run_all.py --exp S --round 1 --note "..."
"""
import argparse
import hashlib
import json
import platform
import time

from stairauto import config, experiment, report


def log(*a):
    print(f'[{time.strftime("%H:%M:%S")}]', *a, flush=True)


def source_hashes():
    files = sorted([*config.ROOT.glob('*.py'), *config.ROOT.glob('*.ps1'), *config.ROOT.glob('stairauto/*.py')])
    return {str(p.relative_to(config.ROOT)).replace('\\', '/'): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in files}


def cache_tag(prefix, names):
    """Image/observation caches depend on the generator, layout and reader sources."""
    src = b''.join((config.ROOT / n).read_bytes() for n in names)
    return f'{prefix}_{hashlib.sha256(src).hexdigest()[:8]}'


def run(exp, source, dev_only):
    timing = {}

    def load(split):
        t = time.time()
        out = source.load(split)
        timing['prepare_' + split] = time.time() - t
        log(split, 'page images', len(out[0]), f'{timing["prepare_" + split]:.0f}s')
        return out

    name = f'{exp}_round{source.round}'
    if not dev_only and (config.RESULTS / f'freeze_{name}.json').exists():
        raise SystemExit(f'round {source.round} of experiment {exp} already ran its test; use a new --round')
    obs, truth = load('dev')
    frozen = experiment.train(obs, truth, log)
    if dev_only:
        log('dev-only run finished')
        return
    obs, truth = load('cal')
    frozen = experiment.calibrate(frozen, obs, truth, source.units, log)
    config.RESULTS.mkdir(exist_ok=True)
    freeze = {'frozen_at': time.strftime('%Y-%m-%d %H:%M:%S'), 'tag': source.tag, 'note': source.note,
              'sha256': source_hashes(), 'model': frozen}
    (config.RESULTS / f'freeze_{name}.json').write_text(json.dumps(freeze, indent=1))
    log('frozen; hashes written; now touching test')
    obs, truth = load('test')
    t = time.time()
    results, predictions, counts = experiment.evaluate(frozen, obs, truth, source.units, log)
    timing['evaluate'] = time.time() - t
    source.extra(results, predictions, counts, truth)
    results.update(timing_seconds=timing, tag=source.tag, frozen_at=freeze['frozen_at'],
                   environment={'python': platform.python_version(), 'platform': platform.platform()})
    (config.RESULTS / f'results_{name}.json').write_text(json.dumps(results, indent=1))
    report.write(results, name)
    report.append_round(results, name, freeze, source.note)
    log('done')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--exp', choices=['R', 'S'], required=True)
    ap.add_argument('--dev-only', action='store_true')
    ap.add_argument('--smoke', type=int, default=0, help='S only: N dev institutions (timing check)')
    ap.add_argument('--seed', type=int, default=config.SEED, help='S only: generator seed (new seed per round)')
    ap.add_argument('--round', type=int, default=1)
    ap.add_argument('--note', default='baseline version', help='what changed in this round and why (dev evidence)')
    ap.add_argument('--test-set', choices=['T1', 'T2'], default='T1', help='R only; T2 is locked until approved')
    args = ap.parse_args()
    reader_files = ['stairauto/readers.py', 'ocr_win.ps1']
    if args.exp == 'R':
        from stairauto import source_real
        tag = cache_tag('real', reader_files + ['stairauto/layout_real.py', 'stairauto/realpages.py', 'stairauto/gen.py'])
        source = source_real.Real(tag, log, args.test_set)
    else:
        from stairauto import source_synth
        tag = cache_tag(f'synth_{args.seed}', reader_files + ['stairauto/layout.py', 'stairauto/gen.py'])
        source = source_synth.Synthetic(tag, args.seed, log, args.smoke)
    source.round, source.note = args.round, args.note
    log('cache tag', tag)
    run(args.exp, source, args.dev_only or bool(args.smoke))
