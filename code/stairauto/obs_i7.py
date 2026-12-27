"""Iteration 7 observation: solid fills removed before lines are cut; recognition on the GPU (image-only).

CPU worker processes find the layout and cut the lines; this process runs the three recognisers on the GPU;
Windows OCR stays on the CPU. Every line is read by all three models. Nothing is reused from earlier caches.
"""
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from . import config, defill, gpu_rec, layout, layout_auto, layout_real2, readers

WIN_CLEAN = True      # Windows OCR also sees the page without fills (decided on dev26, see rounds.md)


def split_tall(canvas, seg, unit):
    """A box much taller than the characters may hold two lines whose gap the blur closed: split it at rows
    without dark ink (a darker threshold than the one that cut it)."""
    x0, y0, x1, y1 = seg
    if y1 - y0 <= 1.8 * unit:
        return [seg]
    dark = canvas[y0:y1, x0:x1] < 128
    rows = np.flatnonzero(dark.any(axis=1))
    if not len(rows):
        return [seg]
    runs = np.split(rows, np.flatnonzero(np.diff(rows) > 1) + 1)
    if len(runs) < 2 or any(r[-1] + 1 - r[0] < 0.6 * unit for r in runs):
        return [seg]
    out = []
    for r in runs:
        a, b = int(r[0]), int(r[-1]) + 1
        cols = np.flatnonzero((canvas[y0 + a:y0 + b, x0:x1] < 175).any(axis=0))
        out.append((x0 + int(cols[0]), y0 + a, x0 + int(cols[-1]) + 1, y0 + b))
    return out


def merge_right(blocks, box):
    """A wrapped right-aligned line ends about one word space short of the line above (the space the break
    removed), which is just outside the alignment tolerance of blocks_of: join such blocks."""
    out = []
    for b in sorted(blocks, key=lambda b: (b['lines'][0][1], b['lines'][0][0])):
        s = b['lines'][0]
        for prev in out:
            p = prev['lines'][-1]
            h, ph = s[3] - s[1], p[3] - p[1]
            size = max(h, ph)
            if (-2 <= s[1] - p[3] <= 0.9 * size and 0.65 <= h / max(1, ph) <= 1.55
                    and abs(s[2] - p[2]) <= 0.8 * size and box[2] - p[2] < 1.2 * size):
                prev['lines'] += b['lines']
                break
        else:
            out.append({'lines': list(b['lines'])})
    return out


def anchor(lines, box, unit):
    """layout_auto.anchor, plus: several lines whose right edges agree and touch the right border are 'R'."""
    h, v = layout_auto.anchor(lines, box, unit)
    if len(lines) > 1 and h != 'R':
        size = float(np.median([s[3] - s[1] for s in lines]))
        spread = [max(e) - min(e) for e in ([s[0] for s in lines], [s[2] for s in lines],
                                            [(s[0] + s[2]) / 2 for s in lines])]
        if (box[2] - max(s[2] for s in lines) < layout_auto.ANCHOR * max(size, unit)
                and spread[1] <= 0.8 * size and spread[0] > 0.8 * size and spread[2] > spread[1]):
            h = 'R'
    return h, v


def analyse(gray, rgb):
    """layout_auto.analyse with lines cut from the page without fills. -> (structure, cleaned page, canvases)."""
    found = layout_auto.grid(gray)
    if found is None:
        return None, gray, {}
    header, days, candidates = found
    clean, unit = defill.page(rgb, gray, candidates, candidates)     # header and day cells stay as they are
    bare = defill.unruled(clean, header + days + candidates)
    times, labels, events, canvases = [], [], [], {}
    for i, box in enumerate(header):
        bands = layout_real2._text_segments(gray, box)
        times.append({'box': box, 'col': i, 'r0': 0, 'r1': 0,
                      'lines': [layout_auto.union(b) for b in bands] or [None]})
    for i, box in enumerate(days):
        lines, images = layout_auto.day_lines(gray, box)
        labels.append({'box': box, 'col': i, 'r0': 0, 'r1': 0, 'lines': lines, 'images': images})
    cut = []
    for box in candidates:
        canvas, ox, oy, grown = defill.cell_canvas(bare, box, unit)
        local = (grown[0] - ox, grown[1] - oy, grown[2] - ox, grown[3] - oy)
        blocks = layout_auto.blocks_of(canvas, local)
        for b in blocks:
            b['lines'] = [t for s in b['lines'] for t in split_tall(canvas, s, unit)]
        blocks = merge_right(blocks, local)
        for b in blocks:             # specks left by blur or by a fill edge are not text lines
            b['lines'] = [s for s in b['lines'] if s[3] - s[1] >= 0.5 * unit and s[2] - s[0] >= 0.3 * unit]
        blocks = [b for b in blocks if b['lines']]
        solid = {}
        for b in blocks:
            moved = [(s[0] + ox, s[1] + oy, s[2] + ox, s[3] + oy) for s in b['lines']]
            for s, m in zip(b['lines'], moved):
                solid[m] = defill.solid_share(canvas, s, unit)
            b['lines'] = moved
        cut.append((blocks, solid, (canvas, ox, oy)))
    heights = [s[3] - s[1] for blocks, _, _ in cut for b in blocks for s in b['lines']]
    size = float(np.percentile(heights, 75)) if heights else 0.0
    for box, (blocks, solid, canvas) in zip(candidates, cut):
        cy = (box[1] + box[3]) / 2
        row = [i for i, d in enumerate(days) if d[1] - 2 <= cy <= d[3] + 2]
        cols = [i for i, s in enumerate(header) if box[0] - 2 <= (s[0] + s[2]) / 2 <= box[2] + 2]
        if len(row) != 1 or not cols or not blocks:
            continue
        day = days[row[0]]
        half = None
        if box[3] - box[1] < 0.75 * (day[3] - day[1]):
            half = f's{int(round(4 * (box[1] - day[1]) / max(1, day[3] - day[1])))}'
        lines, anchors = [], []
        for block in blocks:
            h, v = anchor(block['lines'], box, size)
            lines += block['lines']
            anchors += [[h, v, len(anchors)]] * len(block['lines'])
        canvases[len(events)] = canvas
        events.append({'box': box, 'col': row[0], 'r0': cols[0], 'r1': cols[-1] + 1, 'half': half,
                       'lines': lines, 'anchors': anchors, 'strict': True, 'solid': [solid[s] for s in lines]})
    return {'header': labels, 'times': times, 'events': events}, clean, canvases


def prepare(args):
    path, view_dir, tag = args
    gray = layout.read_gray(path)
    structure, clean, canvases = analyse(gray, defill.read_rgb(path))
    obs = {'path': path, 'pm_below': 8, 'width': gray.shape[1], 'height': gray.shape[0],
           'sharpness': float(cv2.Laplacian(gray, cv2.CV_64F).var()), 'layout_ok': structure is not None,
           'header': [], 'times': [], 'events': []}
    rotated, strips = [], []
    if structure:
        for kind in ('header', 'times', 'events'):
            for n, c in enumerate(structure[kind]):
                crop = gray[c['box'][1]:c['box'][3], c['box'][0]:c['box'][2]]
                c['sharp'] = float(cv2.Laplacian(crop, cv2.CV_64F).var())
                images = c.pop('images', None)
                if kind == 'events':
                    canvas, ox, oy = canvases[n]
                    cut = [gpu_rec.strip_of(canvas, (b[0] - ox, b[1] - oy, b[2] - ox, b[3] - oy))
                           for b in c['lines']]
                else:
                    cut = [gpu_rec.strip_of(img, b) for img, b in zip(images or [gray] * len(c['lines']), c['lines'])]
                strips.append(cut)
                if images:
                    rotated += [(n, i, img) for i, img in enumerate(images)]
                obs[kind].append(c)
    seen = clean if WIN_CLEAN else gray
    views, turned = {}, []
    for v in config.WIN_VIEWS:
        out = os.path.join(view_dir, f'{tag}_{Path(path).stem}__{v}.png')
        cv2.imencode('.png', readers.make_view(seen, v), [cv2.IMWRITE_PNG_COMPRESSION, 1])[1].tofile(out)
        views[v] = out
    for n, i, image in rotated:
        one = {}
        for v in config.WIN_VIEWS:
            out = os.path.join(view_dir, f'{tag}_{Path(path).stem}__day{n}r{i}_{v}.png')
            cv2.imencode('.png', readers.make_view(image, v), [cv2.IMWRITE_PNG_COMPRESSION, 1])[1].tofile(out)
            one[v] = out
        turned.append((n, i, one, image.shape))
    return obs, views, turned, strips


def recognise(prepared):
    """All lines of a batch of prepared images through the three GPU models; fills cell['rec']."""
    cells, strips = [], []
    for obs, _, _, per_cell in prepared:
        for c, cut in zip(obs['header'] + obs['times'] + obs['events'], per_cell):
            cells.append((c, len(cut)))
            strips += cut
    for m in gpu_rec.MODELS:
        out, at = gpu_rec.recognise(strips, m), 0
        for c, n in cells:
            c.setdefault('rec', {})[m] = out[at:at + n]
            at += n
    return len(strips)


def observe(items, name, folder, log=print):
    """items: (inst, page, condition, path) -> raw observations, cached in CACHE/auto_i7/folder."""
    directory = config.CACHE / 'auto_i7' / folder
    directory.mkdir(parents=True, exist_ok=True)
    cache = directory / f'raw_{name}.json'
    if cache.exists():
        data = json.loads(cache.read_text(encoding='utf-8'))
        assert [d['path'] for d in data] == [i[3] for i in items], f'{cache} was made from other images'
        return data
    work = directory / 'views' / name
    work.mkdir(parents=True, exist_ok=True)
    result, spent = [], {'cpu_cut': 0.0, 'gpu_rec': 0.0, 'win_ocr': 0.0, 'lines': 0}
    with ProcessPoolExecutor(10) as pool:
        for start in range(0, len(items), 100):
            part = items[start:start + 100]
            t = time.time()
            prepared = list(pool.map(prepare, [(x[3], str(work), start + n) for n, x in enumerate(part)], chunksize=2))
            spent['cpu_cut'] += time.time() - t
            t = time.time()
            spent['lines'] += recognise(prepared)
            spent['gpu_rec'] += time.time() - t
            t = time.time()
            files = [v for _, views, _, _ in prepared for v in views.values()]
            files += [v for _, _, turned, _ in prepared for _, _, one, _ in turned for v in one.values()]
            words = readers.windows_ocr(files, work)
            spent['win_ocr'] += time.time() - t
            for (inst, page, cond, _), (obs, views, turned, _) in zip(part, prepared):
                obs.update(inst=inst, page=page, condition=cond)
                for kind in ('header', 'times', 'events'):
                    for c in obs[kind]:
                        c['win'] = {v: readers.assign_words(c, words[views[v]], readers.SCALE[v])
                                    for v in config.WIN_VIEWS}
                for n, i, one, shape in turned:
                    cell = obs['header'][n]
                    line = cell['lines'][i]
                    pseudo = {'box': (0, 0, shape[1], shape[0]), 'lines': [line]}
                    for v in config.WIN_VIEWS:
                        cell['win'][v][i] = readers.assign_words(pseudo, words[one[v]], readers.SCALE[v])[0] if line else ''
                result.append(obs)
            for f in files:
                os.remove(f)
            log(f'  observed {name}: {len(result)}/{len(items)}')
    cache.write_text(json.dumps(result), encoding='utf-8')
    (directory / f'time_{name}.json').write_text(json.dumps({**spent, 'images': len(items)}), encoding='utf-8')
    log(f'  {name} timing', {k: round(v, 1) for k, v in spent.items()})
    return result


def mark_shapes(composed, raw):
    """Per composed event: how unlike single text lines its course and venue boxes are.
    cell['odd'] = tallest of them / median event line height of the image; cell['solid'] = largest solid share."""
    for o, r in zip(composed, raw):
        heights = [b[3] - b[1] for c in r['events'] for b in c['lines']]
        unit = float(np.median(heights)) if heights else 1.0
        cells = {tuple(c['box']): c for c in r['events']}
        for cell in o['events']:
            source = cells[tuple(cell['box'])]
            used = [i for i, b in enumerate(source['lines']) for u in cell['lines'] if u
                    and u[0] <= (b[0] + b[2]) / 2 <= u[2] and u[1] <= (b[1] + b[3]) / 2 <= u[3]]
            cell['odd'] = max((source['lines'][i][3] - source['lines'][i][1] for i in used), default=0) / unit
            cell['solid'] = max((source['solid'][i] for i in used), default=0.0)
    return composed
