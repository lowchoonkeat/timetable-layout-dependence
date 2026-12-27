"""Iteration 8 observation: the iteration-7 line cutting on the round-8 grid and fill removal (image-only).

Differences from obs_i7: layout_i8.grid (or the old grid, for the ablation), defill_i8, and a cache per image keyed
by everything the readers see (cleaned page, grey page, grid and line boxes), so that an image whose boxes and lines
did not change is not read again.
"""
import hashlib
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from . import config, defill_i8 as defill, gpu_rec, layout, layout_auto, layout_i8, layout_real2, readers
from .obs_i7 import WIN_CLEAN, anchor, mark_shapes, merge_right, split_tall

GRIDS = {'new': layout_i8.grid, 'old': layout_auto.grid}

def analyse(gray, rgb, grid='new'):
    """layout_auto.analyse with lines cut from the page without fills. -> (structure, cleaned page, canvases)."""
    found = GRIDS[grid](gray)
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


def digest(gray, clean, structure):
    h = hashlib.sha256()
    h.update(repr((gray.shape, WIN_CLEAN, config.WIN_VIEWS, gpu_rec.MODELS)).encode())
    h.update(gray.tobytes())
    h.update(clean.tobytes())
    if structure:
        h.update(json.dumps({k: [[c['box'], c['lines'], c.get('anchors'), c.get('half'), c['col'], c['r0'], c['r1']]
                                 for c in v] for k, v in structure.items()}, default=int).encode())
    return h.hexdigest()


def prepare(args):
    path, view_dir, tag, grid = args
    gray = layout.read_gray(path)
    structure, clean, canvases = analyse(gray, defill.read_rgb(path), grid)
    key = digest(gray, clean, structure)
    stored = config.CACHE / 'auto_i8' / 'byimage' / f'{key}.json'
    if stored.exists():
        return {**json.loads(stored.read_text(encoding='utf-8')), 'path': path, 'key': key, 'done': True}, {}, [], []
    obs = {'key': key, 'path': path, 'pm_below': 8, 'width': gray.shape[1], 'height': gray.shape[0],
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


def observe(items, name, folder, log=print, grid='new'):
    """items: (inst, page, condition, path) -> raw observations, cached in CACHE/auto_i7/folder."""
    directory = config.CACHE / 'auto_i8' / folder
    (config.CACHE / 'auto_i8' / 'byimage').mkdir(parents=True, exist_ok=True)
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
            prepared = list(pool.map(prepare, [(x[3], str(work), start + n, grid) for n, x in enumerate(part)], chunksize=2))
            spent['cpu_cut'] += time.time() - t
            t = time.time()
            fresh = [p for p in prepared if not p[0].get('done')]
            spent['lines'] += recognise(fresh) if fresh else 0
            spent['gpu_rec'] += time.time() - t
            t = time.time()
            files = [v for _, views, _, _ in prepared for v in views.values()]
            files += [v for _, _, turned, _ in prepared for _, _, one, _ in turned for v in one.values()]
            words = readers.windows_ocr(files, work) if files else {}
            spent['win_ocr'] += time.time() - t
            for (inst, page, cond, _), (obs, views, turned, _) in zip(part, prepared):
                obs.update(inst=inst, page=page, condition=cond)
                if obs.pop('done', False):
                    result.append(obs)
                    continue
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
                stored = config.CACHE / 'auto_i8' / 'byimage' / f"{obs['key']}.json"
                stored.write_text(json.dumps({k: v for k, v in obs.items()
                                              if k not in ('path', 'key', 'inst', 'page', 'condition')}), encoding='utf-8')
                result.append(obs)
            for f in files:
                os.remove(f)
            log(f'  observed {name}: {len(result)}/{len(items)}')
    cache.write_text(json.dumps(result), encoding='utf-8')
    (directory / f'time_{name}.json').write_text(json.dumps({**spent, 'images': len(items)}), encoding='utf-8')
    log(f'  {name} timing', {k: round(v, 1) for k, v in spent.items()})
    return result


