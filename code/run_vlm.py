"""Arm V on experiment R: TRivia-3B reads each T1 page image; output scored like the other arms.

    python run_vlm.py --round 1     (needs results/results_R_round1.json from run_all.py)
"""
import argparse
import hashlib
import json
import time

from stairauto import config, experiment, metrics, source_real, vlm, vlm_events
from stairauto.gen import image_path

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--round', type=int, default=1)
    ap.add_argument('--test-set', choices=['T1', 'T2'], default='T1')
    args = ap.parse_args()
    main = json.loads((config.RESULTS / f'results_R_round{args.round}.json').read_text())
    hashes = {n: hashlib.sha256((config.ROOT / n).read_bytes()).hexdigest()
              for n in ('run_vlm.py', 'stairauto/vlm.py', 'stairauto/vlm_events.py')}
    frozen_at = time.strftime('%Y-%m-%d %H:%M:%S')
    source = source_real.Real(main['tag'], print, args.test_set)
    pages = source.pages('test')
    truth = {p: source.parsed[p][0] for p in pages}
    keys = [(p, c) for p in pages for c in config.CONDITIONS]
    paths = {k: str(image_path(args.test_set, k[0], 0, k[1], main['tag'])) for k in keys}
    start = time.time()
    out = vlm.run(list(paths.values()), config.CACHE / f'vlm_{args.test_set}_round{args.round}.jsonl')
    pred = {(p, 0, c): vlm_events.from_otsl(out[paths[p, c]]['text']) for p, c in keys}
    for events in pred.values():
        for e in events:
            e['eligible'] = True
    tr = {f'{p}/0': truth[p] for p in pages}
    table, counts = experiment.table_for(pred, tr, None, source.units['group'])
    # paired comparison on exactly the same groups and images: re-score the other arms from the frozen round
    frozen = json.loads((config.RESULTS / f'freeze_R_round{args.round}.json').read_text())['model']
    obs = json.loads((config.CACHE / main['tag'] / f'obs_{args.test_set}.json').read_text())
    for o in obs:
        o['vocab_group'] = 'split'
    boot = {}
    for label, name, threshold in experiment.variants(frozen, source.units):
        if label in ('M0', 'M1', 'M2', 'M3', 'M4@0.05'):
            pages_pred = experiment.predict(obs, frozen, name)
            experiment.scored(frozen, name, pages_pred)
            _, other = experiment.table_for(pages_pred, tr, threshold, source.units['group'])
            boot[f'{label}-V F1'] = metrics.bootstrap(other, counts, metrics.stat_f1)
    seconds = [r['seconds'] for r in out.values()]
    result = {'frozen_at': frozen_at, 'sha256': hashes, 'model': 'opendatalab/TRivia-3B', 'table': table,
              'bootstrap': boot, 'images': len(keys), 'mean_seconds_per_image': sum(seconds) / len(seconds),
              'peak_vram_gb': max(r['peak_vram_gb'] for r in out.values()), 'wall_seconds': time.time() - start}
    (config.RESULTS / f'results_V_round{args.round}.json').write_text(json.dumps(result, indent=1))
    pct = lambda x: '-' if x is None else f'{100 * x:.2f}'
    lines = [f'## V (TRivia-3B), R round {args.round}, {args.test_set}, frozen {frozen_at}', '',
             '| condition | F1 | coverage | selective risk | marginal risk | TP | FP | FN |', '|---|---|---|---|---|---|---|---|']
    for c, r in table.items():
        lines.append(f"| {c} | {pct(r['F1'])} | {pct(r['coverage'])} | {pct(r['selective_risk'])} | "
                     f"{pct(r['marginal_risk'])} | {r['TP']} | {r['FP']} | {r['FN']} |")
    lines += ['', 'Paired bootstrap over groups (same images):', '']
    lines += [f"- {k}: {pct(v['diff'])} [{pct(v['low'])}, {pct(v['high'])}]" for k, v in boot.items()]
    lines += ['', 'SHA-256: ' + json.dumps(hashes), '', '']
    with open(config.RESULTS / 'rounds.md', 'a', encoding='utf-8') as fh:
        fh.write('\n'.join(lines))
    print('\n'.join(lines))
