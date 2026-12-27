"""Descriptive analysis of the TAR UMT confirmation runs (evaluation side; reads results and dumped predictions only).

    analyse_tarumt.py SESSION        (202601 | 202305 | 202205)

Nothing of the method is changed: the dumped, already accepted events are scored again with the same functions, the
differences to M0 and M1 get the same group bootstrap, and the accepted wrong events of M4 are sorted by type.
Teacher names are used to recognise a confusion and are never printed.
"""
import collections
import difflib
import glob
import json
import os
import re
import sys
from pathlib import Path

from PIL import Image

import run_ext_new
from stairauto import config, experiment, layout, layout_auto, metrics, pipeline, ref_tarumt

ROOT = Path(__file__).resolve().parent


def pdf_files(session):
    d = ROOT.parent / 'external-tarumt' / session
    return sorted(glob.glob(str(d / '**' / '*.pdf'), recursive=True),
                  key=lambda p: os.path.relpath(p, d).replace('\\', '/'))


def squash(text):
    return re.sub(r'[^a-z0-9]', '', str(text).lower())


def overlap(a, b):
    w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    inter = max(0, w) * max(0, h)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0


def venue_error(got, ref):
    g, v, t = squash(got), squash(ref['venue']), squash(ref['teacher'])
    if not g:
        return 'venue empty'
    if t and len(t) > 2 and (difflib.SequenceMatcher(None, g, t).ratio() >= 0.7 or (g in t and len(g) > 3)):
        return 'teacher read as venue'
    if t and len(t) > 3 and t in g:
        return 'venue with teacher text attached'
    if squash(ref['course'])[:8] in g:
        return 'course read as venue'
    if g == v:
        return 'venue spacing or punctuation'
    if g in v or v in g:
        return 'venue truncated or extended'
    return 'venue characters'


def course_error(got, ref):
    g, c = squash(got), squash(ref['course'])
    base = squash(ref['course'].split('(')[0])
    t = squash(ref['teacher'])
    if not g:
        return 'course empty'
    if g == base:
        return 'course suffix lost'
    if g == c:
        return 'course spacing or punctuation'
    if t and len(t) > 3 and (t in g or difflib.SequenceMatcher(None, g, t).ratio() >= 0.7):
        return 'teacher text in course'
    if squash(ref['venue']) and squash(ref['venue']) in g and len(squash(ref['venue'])) > 3:
        return 'venue text in course'
    if g.startswith(base):
        return 'course suffix wrong or extra text'
    return 'course characters'


def error_types(event, ref):
    want = metrics.norm(ref)
    got = metrics.norm(event)
    out = []
    for field, a, b in zip(config.FIELDS, got, want):
        if a == b:
            continue
        if field == 'course':
            out.append(course_error(a, ref))
        elif field == 'venue':
            out.append(venue_error(a, ref))
        else:
            out.append('time axis: ' + field)
    return out


def detection(session, part, pages):
    """What the image side found, against the reference cells: grid found or not, event cells found (IoU > 0.5),
    and whether the header the grid step chose is the slot header."""
    raw = json.loads((config.CACHE / 'auto_i7' / f'ext_tarumt{session}' / f'raw_{part}.json').read_text(encoding='utf-8'))
    found, total, grid, states = (collections.Counter() for _ in range(4))
    cells = 0
    for o in raw:
        cond = o['condition']
        scale = {'half': 0.5, 'lowres': 0.4}.get(cond, 1.0) * config.REAL_DPI / 72
        refs = pages[o['inst']]['events']
        cells += len(o['events'])
        if cond in ('clean', 'lowres', 'occlude'):
            states['images with reference events' if refs else 'blank images'] += 1
            grid[bool(o['layout_ok']), bool(refs)] += 1
            if o['layout_ok']:
                states['grid reported'] += 1
                gray = layout.read_gray(o['path'])
                header = layout_auto.grid(gray)[0]
                states['of which header = slot header'] += len(header) >= 26 and header[0][1] < 0.2 * gray.shape[0]
        for r in refs:
            box = [v * scale for v in r['box']]
            total[r['layout']] += 1
            found[r['layout']] += any(overlap(box, e['box']) > 0.5 for e in o['events'])
    rates = {k: [found[k], total[k], round(100 * found[k] / total[k], 1)] for k in sorted(total)}
    print(f'  image side: {cells} event cells read; reference cells found {rates}; {dict(states)}; '
          f'(grid found, page has events) {dict(grid)}')
    return {'cells_read': cells, 'reference_cells_found': rates, 'states': dict(states)}


def main(session):
    name = f'tarumt{session}'
    report = json.loads((config.RESULTS / f'results_EXT_{name}.json').read_text(encoding='utf-8'))
    files = pdf_files(session)
    pages = ref_tarumt.extract(files)
    tr = {f'{p}/0': [{f: e[f] for f in config.FIELDS} for e in r['events']] for p, r in pages.items()}
    unit = lambda p: pages[p]['file']
    pipeline.shape_on()
    images = config.CACHE / 'ext_i7' / name / 'images'
    crops = config.RESULTS / f'err_examples_tarumt_{session}'
    summary = {'session': session}
    for part, conditions in run_ext_new.PARTS:
        entry = report[part]
        print(f'\n===== {session} {part}: images {entry["images"]}, withheld {entry["withheld"]}, roles '
              f'{entry["roles"]["roles"]}, margin {entry["roles"]["margin"]:.4f}, cells {entry["roles"]["cells"]}')
        summary[part] = {'roles': entry['roles'], 'withheld': entry['withheld'],
                         'detection': detection(session, part, pages)}
        if 'arms' not in entry:
            continue
        preds = run_ext_new.load_preds(config.CACHE / 'ext_i7' / name / f'preds_{part}.json')
        counts = {}
        for arm in pipeline.TABLE:
            results, counts[arm] = experiment.table_for(preds[arm], tr, None, unit, conditions)
            a = results['all']
            assert abs(a['F1'] - entry['arms'][arm]['all']['F1']) < 1e-9, (arm, 'differs from the stored result')
            risk = '-' if a['selective_risk'] is None else f'{100 * a["selective_risk"]:.2f}'
            print(f'  {arm:10s} F1 {100 * a["F1"]:6.2f}  cov {100 * a["coverage"]:6.2f}  risk {risk:>6s}  '
                  f'ref {a["ref"]} accepted {a["accepted"]}')
        for c in conditions:
            a = entry['arms']['M4'].get(c)
            if a:
                fa = ' '.join(f'{k} {100 * v:.2f}' for k, v in a['field_accuracy'].items())
                print(f'  M4 {c:8s} F1 {100 * a["F1"]:6.2f} cov {100 * a["coverage"]:6.2f} risk '
                      f'{100 * (a["selective_risk"] or 0):.2f} | field {fa}')
        for other in ('M0', 'M1', 'M4-noA', 'M4-noB'):
            row = []
            for label, stat in (('F1', metrics.stat_f1), ('coverage', metrics.stat_coverage),
                                ('selective_risk', metrics.stat_selective)):
                b = metrics.bootstrap(counts['M4'], counts[other], stat)
                row.append(f'{label} {100 * b["diff"]:+.2f} [{100 * b["low"]:+.2f}, {100 * b["high"]:+.2f}]')
            print(f'  M4-{other}: ' + '; '.join(row))

        # M4 accepted and missed events, by cell layout; wrong accepted events by type
        acc, ok, total, found = (collections.Counter() for _ in range(4))
        kinds = collections.defaultdict(list)
        for (pid, sub, cond), events in preds['M4'].items():
            path = images / f'{pid:03d}_0_{cond}.{"jpg" if cond in ("jpeg40", "lowres") else "png"}'
            scale = {'half': 0.5, 'lowres': 0.4}.get(cond, 1.0) * config.REAL_DPI / 72
            refs = pages[pid]['events']
            boxes = [[v * scale for v in r['box']] for r in refs]
            truth = tr[f'{pid}/0']
            for r in refs:
                total[cond, r['layout']] += 1
            accepted = [e for e in events if e['eligible']]
            wrong = metrics.label(accepted, truth)
            left = collections.Counter(metrics.norm(t) for t, _ in zip(truth, refs))
            for e, bad in zip(accepted, wrong):
                best = max(range(len(refs)), key=lambda i: overlap(e['box'], boxes[i]), default=None)
                if best is not None and overlap(e['box'], boxes[best]) < 0.3:
                    best = None
                layout = refs[best]['layout'] if best is not None else 'no reference cell'
                acc[cond, layout] += 1
                if not bad:
                    ok[cond, layout] += 1
                    continue
                if best is None:
                    types = ['no reference cell at that place']
                else:
                    types = error_types(e, refs[best]) or ['duplicate of one reference event']
                for t in types:
                    kinds[t].append((cond, layout, pid, pages[pid]['file'], pages[pid]['page'], e['box'], str(path),
                                     None if best is None else refs[best], e))
        for layout in ('wide', 'narrow', 'no reference cell'):
            n = sum(v for (c, l), v in acc.items() if l == layout)
            good = sum(v for (c, l), v in ok.items() if l == layout)
            ref_n = sum(v for (c, l), v in total.items() if l == layout)
            print(f'  M4 {layout}: ref {ref_n} accepted {n} wrong {n - good} '
                  f'risk {100 * (n - good) / n if n else 0:.2f} correct/ref {100 * good / ref_n if ref_n else 0:.2f}')
        print('  M4 accepted wrong events by type (one event can have several):')
        for t, rows in sorted(kinds.items(), key=lambda kv: -len(kv[1])):
            by = collections.Counter(r[1] for r in rows)
            conds = collections.Counter(r[0] for r in rows)
            print(f'    {len(rows):5d} {t}  layouts {dict(by)}  conditions {dict(conds)}')
            seen, shown = set(), 0
            for cond, layout, pid, fname, page, box, path, ref, e in sorted(rows, key=lambda r: (r[2], r[0])):
                if (layout, fname) in seen or shown >= 3:
                    continue
                seen.add((layout, fname))
                shown += 1
                crops.mkdir(parents=True, exist_ok=True)
                out = crops / f'{part}_{re.sub(r"[^a-z]+", "-", t.lower())}_{shown}.png'
                with Image.open(path) as im:
                    pad = 6
                    im.crop((max(0, box[0] - pad), max(0, box[1] - pad), box[2] + pad, box[3] + pad)).save(out)
                field = 'venue' if 'venue' in t else 'course' if 'course' in t else None
                what = ''
                if ref is not None and field and 'teacher' not in t:
                    what = f' got {e[field]!r} want {ref[field]!r}'
                elif ref is not None and field:
                    what = f' got "<teacher>" want {ref[field]!r}'
                elif ref is not None:
                    what = f' got {e["weekday"]} {e["start"]}-{e["end"]} want {ref["weekday"]} {ref["start"]}-{ref["end"]}'
                print(f'          e.g. page {pid} ({fname} p{page + 1}) {cond} {layout}: {out.relative_to(ROOT)}{what}')
        summary[part]['wrong'] = {t: len(r) for t, r in kinds.items()}
    (config.RESULTS / f'analysis_EXT_{name}.json').write_text(json.dumps(summary, indent=1), encoding='utf-8')


if __name__ == '__main__':
    main(sys.argv[1])
