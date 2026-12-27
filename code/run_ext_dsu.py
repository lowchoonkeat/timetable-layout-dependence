"""External-school test on the DSU exports (pre-registered in results/rounds.md). Method unchanged.

    run_ext_dsu.py --smoke     code check on the two adaptation pages only (scratch output)
    run_ext_dsu.py --freeze    write results/freeze_EXT_DSU.json
    run_ext_dsu.py             the single run -> results/results_EXT_DSU.json

E1: the existing code end to end (layout_real2 / layout_real). E2: only the layout is replaced by layout_dsu.
Model: freeze_R_round2b.json; thresholds: corrected group@0.05 cal thresholds (COMSATS, so no CRC guarantee here).
"""
import argparse
import hashlib
import json
import platform
import random
import time

import pymupdf
from PIL import Image, ImageDraw

from run_all import source_hashes
from stairauto import (arms2, config, experiment, ext_obs, gen, metrics, pipeline, r2obs, readers, realtruth,
                       realtruth_dsu, stress)

FREEZE = config.RESULTS / 'freeze_EXT_DSU.json'
RESULT = config.RESULTS / 'results_EXT_DSU.json'
MODEL = config.RESULTS / 'freeze_R_round2b.json'
THRESHOLDS = config.RESULTS / 'results_R_round2b_T2_corrected.json'
ROOT_DIR = config.CACHE / 'ext_dsu'
UNCHANGED = ('stairauto/parse.py', 'stairauto/arms.py', 'stairauto/arms2.py', 'stairauto/channel.py',
             'stairauto/pipeline.py', 'stairauto/gate.py', 'stairauto/layout_real2.py')


def log(*a):
    print(f'[{time.strftime("%H:%M:%S")}]', *a, flush=True)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def hashes():
    out = source_hashes()
    for name, _ in realtruth_dsu.FILES:
        out['data:' + name] = sha(realtruth_dsu.DATA / name)
    out['results/' + MODEL.name], out['results/' + THRESHOLDS.name] = sha(MODEL), sha(THRESHOLDS)
    for label, path in (('ppocrv5_server', config.CACHE / 'models' / 'ppocrv5_server' / 'inference.onnx'),
                        ('en_ppocrv5', readers.model_files()['env5'][0]), ('ppv4', readers.model_files()['ppv4'][0])):
        out['model:' + label] = sha(path)
    return out


def method_unchanged():
    """The method files equal the state used for the corrected T2 evaluation."""
    frozen = json.loads(MODEL.read_text(encoding='utf-8'))['sha256']
    changed = json.loads(THRESHOLDS.read_text(encoding='utf-8'))['changed_sources']
    now = source_hashes()
    bad = [n for n in UNCHANGED if now[n] != changed.get(n, frozen.get(n))]
    if bad:
        raise SystemExit(f'method files changed: {bad}')


def render(pages, out):
    """pages: page ids. -> (normal items, stress items); same rendering parameters as T2."""
    (out / 'images').mkdir(parents=True, exist_ok=True)
    normal, hard = [], []
    for name, offset in realtruth_dsu.FILES:
        with pymupdf.open(realtruth_dsu.DATA / name) as doc:
            for i, page in enumerate(doc):
                p = offset + i
                if p not in pages:
                    continue
                pix = page.get_pixmap(dpi=config.REAL_DPI)
                img = Image.frombytes('RGB', (pix.width, pix.height), pix.samples)
                for c in config.CONDITIONS:
                    path = out / 'images' / f'{p:03d}_0_{c}.{"jpg" if c == "jpeg40" else "png"}'
                    if not path.exists():
                        gen.degrade(img, c, path)
                    normal.append((p, 0, c, str(path)))
                low, occ = out / 'images' / f'{p:03d}_0_lowres.jpg', out / 'images' / f'{p:03d}_0_occlude.png'
                if not low.exists() or not occ.exists():
                    img.resize((round(img.width * 0.4), round(img.height * 0.4)), Image.LANCZOS).save(low, quality=30)
                    horiz, vert = realtruth._segments(page)
                    k = config.REAL_DPI / 72
                    x0, x1 = min(v[0] for v in vert) * k, max(v[0] for v in vert) * k
                    y0, y1 = min(h[0] for h in horiz) * k, max(h[0] for h in horiz) * k
                    w, h = 0.08 * img.width, 0.04 * img.height
                    copy, rng = img.copy(), random.Random(p)          # seed = page id
                    d = ImageDraw.Draw(copy)
                    for _ in range(6):
                        x, y = rng.uniform(x0, x1 - w), rng.uniform(y0, y1 - h)
                        d.rectangle([x, y, x + w, y + h], fill=(0, 0, 0))
                    copy.save(occ)
                hard += [(p, 0, 'lowres', str(low)), (p, 0, 'occlude', str(occ))]
    return normal, hard


def pooled(obs):
    for o in obs:
        o['vocab_group'] = 'pool'
    return obs


def observations(items, which, part, out):
    """-> (observations for the round-2 arms, observations for the round-1 control arms or None)."""
    if which == 'E1':
        r2obs.DIR = out / 'e1'
        r2obs.DIR.mkdir(parents=True, exist_ok=True)
        new = r2obs.observe(items, part, log)
        old = readers.observe(items, str(out / 'r1'), part, log, real=True)
        return pooled(new), pooled(old)
    return pooled(ext_obs.observe(items, out / 'e2' / f'obs_{part}.json', log)), None


def add_primary(boot, preds, tr, unit, conditions):
    counts = {n: experiment.table_for(preds[n], tr, None, unit, conditions)[1] for n in ('M4', 'M1')}
    for name, stat in (('F1', metrics.stat_f1), ('coverage', metrics.stat_coverage),
                       ('selective_risk', metrics.stat_selective)):
        boot[f'M4-M1 {name}'] = metrics.bootstrap(counts['M4'], counts['M1'], stat)


def score(preds, keys, thresholds, tr, group, conditions, label):
    chosen = {name: {k: [dict(e) for e in v] for k, v in preds[name].items() if k in keys}
              for name in pipeline.TABLE}
    for name in pipeline.GATED_ALL:
        for events in chosen[name].values():
            pipeline.accept(events, thresholds[name]['group@0.05']['t'])
    unit = lambda p: group[p]
    results, boot, repairs = pipeline.report(chosen, tr, unit, conditions)
    add_primary(boot, chosen, tr, unit, conditions)
    by_page = pipeline.report(chosen, tr, lambda p: p, conditions)[1]
    add_primary(by_page, chosen, tr, lambda p: p, conditions)
    log(label)
    pipeline.show(results, boot, repairs, log)
    return chosen, {'arms': results, 'bootstrap_by_group': boot, 'bootstrap_by_page_not_independent': by_page,
                    'repairs': repairs,
                    'exact_dash_rule': (pipeline.old_rule_tables(chosen, tr, unit) if conditions == config.CONDITIONS
                                        else None)}


def evaluate(pages, out, v_images=None):
    method_unchanged()
    model = json.loads(MODEL.read_text(encoding='utf-8'))['model']
    thresholds = json.loads(THRESHOLDS.read_text(encoding='utf-8'))['thresholds']
    parsed = realtruth_dsu.extract()
    assert realtruth_dsu.invariants(parsed) == []
    group = {p: realtruth_dsu.group_of(r['title'], p) for p, r in parsed.items()}
    test = [p for p in pages if p not in realtruth_dsu.ADAPT] or list(pages)       # smoke: adaptation pages only
    tr = {f'{p}/0': [{f: e[f] for f in config.FIELDS} for e in parsed[p]['events']] for p in test}
    normal, hard = render(pages, out)
    report = {'pool_pages': len(pages), 'test_pages': len(test), 'test_reference_events': sum(map(len, tr.values())),
              'groups': sorted({group[p] for p in test}), 'thresholds_group@0.05': {
                  n: thresholds[n]['group@0.05']['t'] for n in pipeline.GATED_ALL},
              'note': 'Thresholds come from another school (COMSATS): no CRC guarantee on DSU.',
              'environment': platform.platform()}
    for which in ('E1', 'E2'):
        part_out = report[which] = {}
        for part, items, conditions in (('normal', normal, config.CONDITIONS), ('stress', hard, stress.CONDITIONS)):
            obs, r1 = observations(items, which, part, out)
            preds = pipeline.apply(model, obs, arms2.teacher_strings(obs), r1)
            keys = {pipeline.key_of(o) for o in obs if o['inst'] in test}
            chosen, result = score(preds, keys, thresholds, tr, group, conditions, f'{which} {part}')
            result['layout_failed_images'] = sum(not o['layout_ok'] for o in obs if o['inst'] in test)
            result['event_cells_found'] = sum(len(o['events']) for o in obs if o['inst'] in test)
            part_out[part] = result
            pipeline.dump(chosen, out / f'preds_{which}_{part}.json')
    from stairauto import vlm, vlm_events
    paths = {(p, 0, c): path for p, _, c, path in normal if p in test}
    if v_images:
        paths = dict(list(paths.items())[:v_images])
    read = vlm.run(list(paths.values()), out / 'vlm.jsonl')
    pred = {k: vlm_events.from_otsl(read[path]['text']) for k, path in paths.items()}
    for events in pred.values():
        for e in events:
            e['eligible'] = True
    used = {f'{k[0]}/0' for k in pred}
    unit = lambda p: group[p]
    report['V'] = {'images': len(pred), 'table': experiment.table_for(pred, {k: tr[k] for k in used}, None, unit)[0]}
    (out / 'preds_V.json').write_text(json.dumps({'|'.join(map(str, k)): v for k, v in pred.items()}),
                                      encoding='utf-8')
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--smoke', action='store_true')
    ap.add_argument('--freeze', action='store_true')
    args = ap.parse_args()
    all_pages = sorted(realtruth_dsu.extract())
    if args.smoke:
        out = config.CACHE / 'ext_dsu_smoke2'
        report = evaluate(list(realtruth_dsu.ADAPT), out, v_images=1)
        (out / 'smoke.json').write_text(json.dumps(report, indent=1), encoding='utf-8')
        log('smoke written', out)
        return
    if args.freeze:
        if FREEZE.exists() or RESULT.exists() or ROOT_DIR.exists():
            raise SystemExit('freeze, result or cache already exists')
        method_unchanged()
        FREEZE.write_text(json.dumps({'frozen_at': time.strftime('%Y-%m-%d %H:%M:%S'), 'sha256': hashes(),
                                      'model': MODEL.name, 'thresholds': THRESHOLDS.name,
                                      'adaptation_pages': list(realtruth_dsu.ADAPT), 'pages': all_pages}, indent=1),
                          encoding='utf-8')
        log('frozen', FREEZE)
        return
    if RESULT.exists():
        raise SystemExit(f'{RESULT} exists; the external test is run once')
    frozen = json.loads(FREEZE.read_text(encoding='utf-8'))
    now = hashes()
    bad = sorted(n for n in set(now) | set(frozen['sha256']) if now.get(n) != frozen['sha256'].get(n))
    if bad:
        raise SystemExit(f'changed since the freeze: {bad}')
    report = evaluate(all_pages, ROOT_DIR)
    report['frozen_at'] = frozen['frozen_at']
    with open(RESULT, 'x', encoding='utf-8') as fh:
        json.dump(report, fh, indent=1)
    log('written', RESULT)


if __name__ == '__main__':
    main()
