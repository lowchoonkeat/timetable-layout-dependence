"""The next unseen school: the frozen method with zero adaptation.

    run_ext_new.py NAME FILE.pdf [FILE.pdf ...] --frozen FILE.json --reference MODULE

1. the source hashes must equal those in FILE.json (written by freeze_i6.py); model and thresholds come from it;
2. the method sees page images only and writes its predictions to disk;
3. only then is MODULE imported (evaluation side): parse(pdf_paths) ->
   {page id (0.. in file order): {'events': [...], 'group': str}} from the PDF text layer.
A batch whose roles cannot be decided is reported as withheld.
"""
import argparse
import hashlib
import importlib
import json
import random
import time
from pathlib import Path

import pymupdf
from PIL import Image, ImageDraw

from stairauto import arms2, auto_obs, config, gen, layout, layout_auto, pipeline, roman, timeaxis

T0 = time.time()
PARTS = (('normal', config.CONDITIONS), ('lowres', ('lowres',)), ('occlude', ('occlude',)))


def log(*a):
    print(f'[{time.time() - T0:7.1f}s]', *a, flush=True)


def source_hashes():
    files = [config.ROOT / 'run_ext_new.py', config.ROOT / 'ocr_win.ps1', *sorted((config.ROOT / 'stairauto').glob('*.py'))]
    return {f.relative_to(config.ROOT).as_posix(): hashlib.sha256(f.read_bytes()).hexdigest() for f in files
            if not f.name.startswith('ref_')}


def load_frozen(path):
    frozen = json.loads(Path(path).read_text(encoding='utf-8'))
    now = source_hashes()
    changed = sorted(k for k in {*now, *frozen['sources']} if now.get(k) != frozen['sources'].get(k))
    if changed:
        raise SystemExit(f'sources differ from the frozen ones: {changed}')
    return frozen


def table_box(gray):
    """Extent of the table as layout_auto finds it (no reference)."""
    found = layout_auto.grid(gray)
    if found is None:
        return None
    header, days, events = found
    return layout_auto.union(header + days + events)


def render(pdfs, out):
    """{part: items}: the four normal conditions, lowres, and occlude (6 black boxes inside the found table)."""
    out.mkdir(parents=True, exist_ok=True)
    parts, pid = {name: [] for name, _ in PARTS}, 0
    for name in pdfs:
        with pymupdf.open(name) as doc:
            for page in doc:
                pix = page.get_pixmap(dpi=config.REAL_DPI)
                img = Image.frombytes('RGB', (pix.width, pix.height), pix.samples)
                for c in config.CONDITIONS:
                    path = out / f'{pid:03d}_0_{c}.{"jpg" if c == "jpeg40" else "png"}'
                    if not path.exists():
                        gen.degrade(img, c, path)
                    parts['normal'].append((pid, 0, c, str(path)))
                low = out / f'{pid:03d}_0_lowres.jpg'
                if not low.exists():
                    img.resize((round(img.width * 0.4), round(img.height * 0.4)), Image.LANCZOS).save(low, quality=30)
                parts['lowres'].append((pid, 0, 'lowres', str(low)))
                box = table_box(layout.read_gray(out / f'{pid:03d}_0_clean.png'))
                if box:
                    occ = out / f'{pid:03d}_0_occlude.png'
                    if not occ.exists():
                        x0, y0, x1, y1 = box
                        w, h = 0.08 * img.width, 0.04 * img.height
                        copy, rng = img.copy(), random.Random(pid)
                        d = ImageDraw.Draw(copy)
                        for _ in range(6):
                            x, y = rng.uniform(x0, max(x0, x1 - w)), rng.uniform(y0, max(y0, y1 - h))
                            d.rectangle([x, y, x + w, y + h], fill=(0, 0, 0))
                        copy.save(occ)
                    parts['occlude'].append((pid, 0, 'occlude', str(occ)))
                pid += 1
    return parts


def predict(frozen, raw, read_server=None):
    """Raw observations of one batch -> (info, predictions or None when the batch is withheld)."""
    composed, info = layout_auto.compose(raw, margin=frozen['margin'], read_server=read_server)
    if info['withheld']:
        return info, None
    for o in composed:
        o['vocab_group'] = 'pool'
    obs = roman.apply(composed)
    preds = pipeline.apply(frozen['model'], obs, arms2.teacher_strings(obs), composed)
    for n in pipeline.GATED_ALL:
        for events in preds[n].values():
            pipeline.accept(events, frozen['thresholds'][n])
    return info, preds


def load_preds(path):
    data = json.loads(path.read_text(encoding='utf-8'))
    key = lambda k: (int(k.split('|')[0]), int(k.split('|')[1]), k.split('|')[2])
    return {name: {key(k): v for k, v in pages.items()} for name, pages in data.items()}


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
    out = config.CACHE / 'ext_new' / args.name
    pipeline.fragments_on()
    arms2.AXIS = timeaxis.apply
    frozen = load_frozen(args.frozen)
    server = auto_obs.server_reader()

    report = {'pdfs': args.pdf, 'frozen': args.frozen}
    parts = render(args.pdf, out / 'images')
    files = {}
    for part, _ in PARTS:
        if not parts[part]:
            report[part] = {'skipped': 'no table found, nothing to occlude'}
            continue
        raw = auto_obs.observe(parts[part], f'ext_{args.name}_{part}', log)
        info, preds = predict(frozen, raw, server)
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
            results, boot, repairs = pipeline.report(load_preds(files[part]), tr, unit, conditions)
            report[part].update(arms=results, bootstrap=boot, repairs=repairs)
            log(part)
            pipeline.show(results, boot, repairs, log)
    out_file.write_text(json.dumps(report, indent=1), encoding='utf-8')
    log('written', out_file)


if __name__ == '__main__':
    main()
