"""Round 2, experiment S (supplement): 5-fold institution CV on synthetic dev (gen2, original seed).

The cal/test seed 20261225 is not generated or touched here.
"""
import argparse
import hashlib
import json
import random
import time

from stairauto import arms2, config, gen2, pipeline, readers
from stairauto.channel import key

TEST_SEED = 20261225


def tag_for(seed):
    names = ['stairauto/readers.py', 'ocr_win.ps1', 'stairauto/layout.py', 'stairauto/gen.py', 'stairauto/gen2.py']
    return f"synth2_{seed}_{hashlib.sha256(b''.join((config.ROOT / n).read_bytes() for n in names)).hexdigest()[:8]}"


def load(split, count, seed, log):
    tag = tag_for(seed)
    items = gen2.generate(split, count, tag, seed)
    obs = readers.observe(items, tag, split, log)
    truth = json.loads((config.CACHE / tag / f'truth_{split}.json').read_text())
    boxes = {}
    for i in range(count):
        layout, pages = gen2.institution(split, i, seed)
        for p, events in enumerate(pages):
            boxes[i, p] = {(e['day'], e['row']): t for e, t in zip(events, truth[f'{i}/{p}'])}
    return obs, truth, boxes


def channel_pairs(obs, boxes, keys, readers_):
    out = []
    for o in obs:
        if pipeline.key_of(o) not in keys:
            continue
        for cell in o['events']:
            t = boxes[o['inst'], o['page']].get((cell['col'], cell['r0']))
            if t is None:
                continue
            for r in readers_:
                lines = arms2.lines_of(cell, r)
                out.append((r, 'course', key(t['course']), key(' '.join(x for x in lines[:-1] if x))))
                out.append((r, 'venue', key(t['venue']), key(lines[-1]) if lines else ''))
    return out


def final(log):
    """S test (seed 20261225), once, after the R freeze and with the same method code."""
    out_file = config.RESULTS / 'results_S_round2b.json'
    if out_file.exists() or not (config.RESULTS / 'freeze_R_round2b.json').exists():
        raise SystemExit('S test needs the R freeze and runs once')
    readers_ = list(config.READERS)
    dev, dev_tr, boxes = load('dev', config.SPLITS['dev'], config.SEED, log)
    model = pipeline.fit(dev, [pipeline.key_of(o) for o in dev], dev_tr,
                         channel_pairs(dev, boxes, {pipeline.key_of(o) for o in dev}, readers_), readers_, set(), log)
    unit = lambda i: i
    cal, cal_tr, _ = load('cal', config.SPLITS['cal'], TEST_SEED, log)
    test, test_tr, _ = load('test', config.SPLITS['test'], TEST_SEED, log)
    cal_preds = pipeline.apply(model, cal, set())
    preds = pipeline.apply(model, test, set())
    th = {}
    for name in pipeline.GATED_ALL:
        th[name] = pipeline.threshold(cal_preds, cal_tr, unit, name)
        for events in preds[name].values():
            pipeline.accept(events, th[name])
    results, boot, repairs = pipeline.report(preds, test_tr, unit)
    out_file.write_text(json.dumps({'seed': TEST_SEED, 'readers': readers_, 'thresholds': th, 'arms': results,
                                    'bootstrap': boot, 'repairs': repairs}, indent=1), encoding='utf-8')
    pipeline.show(results, boot, repairs, log)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--iter', type=int)
    ap.add_argument('--final', action='store_true')
    ap.add_argument('--approved', action='store_true')
    args = ap.parse_args()
    if args.final:
        if not args.approved:
            raise SystemExit('the S test waits for the coordinator approval (--approved)')
        start = time.time()
        return final(lambda *a: print(f'[{time.time() - start:7.1f}s]', *a, flush=True))
    out_file = config.RESULTS / f'r2s_dev_iter{args.iter}.json'
    if out_file.exists():
        raise SystemExit(f'{out_file} exists; results are never overwritten')
    t0 = time.time()
    log = lambda *a: print(f'[{time.time() - t0:7.1f}s]', *a, flush=True)
    obs, truth, boxes = load('dev', config.SPLITS['dev'], config.SEED, log)
    readers_ = list(config.READERS)
    insts = sorted({o['inst'] for o in obs})
    random.Random(config.SEED).shuffle(insts)
    unit = lambda i: i
    pairs_of = lambda keys: channel_pairs(obs, boxes, keys, readers_)
    preds, _, info = pipeline.cross_validate(obs, truth, unit, [set(insts[i::5]) for i in range(5)], pairs_of,
                                          readers_, set(), log)
    results, boot, repairs = pipeline.report(preds, truth, unit)
    out_file.write_text(json.dumps({'iter': args.iter, 'readers': readers_, 'n_institutions': len(insts),
                                    'folds': info, 'arms': results, 'bootstrap': boot, 'repairs': repairs},
                                   indent=1), encoding='utf-8')
    pipeline.show(results, boot, repairs, log)


if __name__ == '__main__':
    main()
