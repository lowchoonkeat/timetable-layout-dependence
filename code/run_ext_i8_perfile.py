"""SECONDARY analysis of an unseen school: the frozen round-8 method, one batch per PDF file, counts pooled.

    run_ext_i8_perfile.py NAME FILE.pdf [FILE.pdf ...] --frozen results/freeze_i8.json --reference MODULE

The images, the OCR and the method are those of run_ext_i8.py; only the batch is one file instead of all files (the
role decision is taken per file). A withheld file keeps its pages with no events, so all its reference events count as
missed. All predictions are on disk before the reference module is imported. An existing result is never overwritten.
Not part of the frozen sources. Must run in .venv-gpu.
"""
import argparse
import importlib
import json

import pymupdf

import run_ext_i8 as ext
import run_ext_new
from stairauto import arms2, config, obs_i8, pipeline, timeaxis, units

log = run_ext_new.log


def page_ranges(pdfs):
    """[(file, range of page ids)] in the numbering of run_ext_new.render and of the reference modules."""
    out, first = [], 0
    for name in pdfs:
        with pymupdf.open(name) as doc:
            out.append((name, range(first, first + len(doc))))
            first += len(doc)
    return out


def pool_preds(batches, arms):
    """[(predictions or None when withheld, items of the batch)] -> one {arm: {image key: events}}; the images of a
    withheld batch are there with no events."""
    out = {name: {} for name in arms}
    for preds, items in batches:
        for name in arms:
            if preds is None:
                out[name].update({(inst, page, cond): [] for inst, page, cond, _ in items})
            else:
                out[name].update(preds[name])
    return out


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
    out = config.CACHE / 'ext_i8' / args.name
    pipeline.shape_on()
    arms2.AXIS = timeaxis.apply
    frozen = ext.load_frozen(args.frozen)
    run_ext_new.table_box = ext.table_box

    report = {'pdfs': args.pdf, 'frozen': args.frozen, 'batch': 'one per file', 'files': {}}
    parts = run_ext_new.render(args.pdf, out / 'images')
    files = {}
    for part, _ in ext.PARTS:
        if not parts[part]:
            report[part] = {'skipped': 'no table found, nothing to occlude'}
            continue
        batches = []
        for n, (name, pids) in enumerate(page_ranges(args.pdf)):
            items = [i for i in parts[part] if i[0] in pids]
            if not items:
                continue
            raw = obs_i8.observe(items, part, f'ext_{args.name}_{n:02d}', log)
            info, preds = ext.predict(frozen, raw)
            report['files'].setdefault(name, {})[part] = {'roles': info, 'images': len(items),
                                                          'withheld': info['withheld']}
            log(part, n, 'withheld', info['withheld'], 'margin', round(info['margin'], 3))
            batches.append((preds, items))
        files[part] = out / f'preds_{part}.json'
        pipeline.dump(pool_preds(batches, pipeline.TABLE), files[part])

    # ---- evaluation side from here on; every prediction is already on disk ----
    parsed = importlib.import_module(args.reference).parse(args.pdf)
    tr = {f'{p}/0': [{f: e[f] for f in config.FIELDS} for e in r['events']] for p, r in parsed.items()}
    unit = lambda p: parsed[p]['group']
    for part, conditions in ext.PARTS:
        if part in files:
            preds = run_ext_new.load_preds(files[part])
            results, boot, repairs = pipeline.report(preds, tr, unit, conditions)
            report[part] = {'arms': results, 'bootstrap': boot, 'repairs': repairs,
                            'timetables': units.timetable_counts(preds, tr, unit, conditions),
                            'withheld_files': [f for f, v in report['files'].items()
                                               if v.get(part, {}).get('withheld')]}
            log(part)
            pipeline.show(results, boot, repairs, log)
    out_file.write_text(json.dumps(report, indent=1), encoding='utf-8')
    log('written', out_file)


if __name__ == '__main__':
    main()
