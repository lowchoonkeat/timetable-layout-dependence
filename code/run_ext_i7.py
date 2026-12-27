"""An unseen timetable with the frozen round-7 method and zero adaptation.

    run_ext_i7.py NAME FILE.pdf [FILE.pdf ...] --frozen results/freeze_i7.json --reference MODULE

Same protocol as run_ext_new.py: the source hashes must equal the frozen ones; predictions are written to disk
from page images only; only then is MODULE imported (evaluation side); an existing result is never overwritten.
Must run in .venv-gpu (the recognisers require CUDA).
"""
import argparse
import importlib
import json
from pathlib import Path

import run_ext_new
from run_i7 import source_hashes
from stairauto import arms2, config, layout_auto, obs_i7, pipeline, roman, timeaxis

PARTS = run_ext_new.PARTS
log = run_ext_new.log


def load_frozen(path):
    frozen = json.loads(Path(path).read_text(encoding='utf-8'))
    now = source_hashes()
    changed = sorted(k for k in {*now, *frozen['sources']} if now.get(k) != frozen['sources'].get(k))
    if changed:
        raise SystemExit(f'sources differ from the frozen ones: {changed}')
    return frozen


def predict(frozen, raw):
    """Raw observations of one timetable -> (info, predictions or None when the batch is withheld)."""
    composed, info = layout_auto.compose(raw, margin=frozen['margin'])
    if info['withheld']:
        return info, None
    obs_i7.mark_shapes(composed, raw)
    for o in composed:
        o['vocab_group'] = 'batch'
    obs = roman.apply(composed)
    preds = pipeline.apply(frozen['model'], obs, arms2.teacher_strings(obs))
    for n in pipeline.GATED_ALL:
        for events in preds[n].values():
            pipeline.accept(events, frozen['thresholds'][n])
    return info, preds


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('name')
    ap.add_argument('pdf', nargs='+')
    ap.add_argument('--frozen', required=True)
    ap.add_argument('--reference', required=True)
    args = ap.parse_args(argv)
    out_file = config.RESULTS / f'results_EXT_{args.name}.json'
    if out_file.exists():
        raise SystemExit(f'{out_file} exists; results are never overwritten')
    out = config.CACHE / 'ext_i7' / args.name
    pipeline.shape_on()
    arms2.AXIS = timeaxis.apply
    frozen = load_frozen(args.frozen)

    report = {'pdfs': args.pdf, 'frozen': args.frozen}
    parts = run_ext_new.render(args.pdf, out / 'images')
    files = {}
    for part, _ in PARTS:
        if not parts[part]:
            report[part] = {'skipped': 'no table found, nothing to occlude'}
            continue
        raw = obs_i7.observe(parts[part], part, f'ext_{args.name}', log)
        info, preds = predict(frozen, raw)
        report[part] = {'roles': info, 'images': len(parts[part]), 'withheld': info['withheld']}
        log(part, 'roles', info['roles'], 'margin', round(info['margin'], 3), 'WITHHELD' if preds is None else '')
        if preds is not None:
            files[part] = out / f'preds_{part}.json'
            pipeline.dump(preds, files[part])

    # ---- evaluation side from here on; every prediction is already on disk ----
    parsed = importlib.import_module(args.reference).parse(args.pdf)
    tr = {f'{p}/0': [{f: e[f] for f in config.FIELDS} for e in r['events']] for p, r in parsed.items()}
    unit = lambda p: parsed[p]['group']
    for part, conditions in PARTS:
        if part in files:
            results, boot, repairs = pipeline.report(run_ext_new.load_preds(files[part]), tr, unit, conditions)
            report[part].update(arms=results, bootstrap=boot, repairs=repairs)
            log(part)
            pipeline.show(results, boot, repairs, log)
    out_file.write_text(json.dumps(report, indent=1), encoding='utf-8')
    log('written', out_file)


if __name__ == '__main__':
    main()
