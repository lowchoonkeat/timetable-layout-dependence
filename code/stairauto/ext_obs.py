"""Observations on the layout_dsu boxes with the unchanged readers (image-only)."""
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2

from . import config, layout, layout_dsu, r2obs, readers


def prepare(args):
    path, view_dir = args
    gray = layout.read_gray(path)
    structure = layout_dsu.analyse(gray)
    obs = {'path': path, 'pm_below': 8, 'width': gray.shape[1], 'height': gray.shape[0],
           'sharpness': float(cv2.Laplacian(gray, cv2.CV_64F).var()), 'layout_ok': structure is not None,
           'header': [], 'times': [], 'events': []}
    days = []      # rotated crops of the day cells
    if structure:
        for kind in ('header', 'times', 'events'):
            for c in structure[kind]:
                crop = gray[c['box'][1]:c['box'][3], c['box'][0]:c['box'][2]]
                c['sharp'] = float(cv2.Laplacian(crop, cv2.CV_64F).var())
                image = gray
                if c.get('rotate'):
                    image, line = layout_dsu.rotated_day(gray, c['box'])
                    c['lines'] = [line]
                    days.append(image)
                c['rec'] = {m: [readers.recognise_line(image, b, m) for b in c['lines']] for m in config.REC_MODELS}
                obs[kind].append(c)
    views, day_views = {}, []
    for v in config.WIN_VIEWS:
        out = os.path.join(view_dir, f'{Path(path).stem}__{v}.png')
        cv2.imencode('.png', readers.make_view(gray, v), [cv2.IMWRITE_PNG_COMPRESSION, 1])[1].tofile(out)
        views[v] = out
    for n, crop in enumerate(days):
        one = {}
        for v in config.WIN_VIEWS:
            out = os.path.join(view_dir, f'{Path(path).stem}__day{n}_{v}.png')
            cv2.imencode('.png', readers.make_view(crop, v), [cv2.IMWRITE_PNG_COMPRESSION, 1])[1].tofile(out)
            one[v] = out
        day_views.append((one, crop.shape))
    return obs, views, day_views


def observe(items, cache, log=print):
    """items: (inst, page, condition, path) -> observations with all six readers and 'other' text (cached)."""
    if cache.exists():
        data = json.loads(cache.read_text(encoding='utf-8'))
        if [d['path'] for d in data] == [i[3] for i in items]:
            return data
    work = cache.parent / 'views' / cache.stem
    work.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(10) as pool:
        prepared = list(pool.map(prepare, [(p, str(work)) for *_, p in items], chunksize=2))
        files = [v for _, views, _ in prepared for v in views.values()]
        files += [v for *_, days in prepared for one, _ in days for v in one.values()]
        words = readers.windows_ocr(files, work)
        result = []
        for (inst, page, cond, _), (obs, views, day_views) in zip(items, prepared):
            obs.update(inst=inst, page=page, condition=cond)
            for kind in ('times', 'events'):
                for c in obs[kind]:
                    c['win'] = {v: readers.assign_words(c, words[views[v]], readers.SCALE[v])
                                for v in config.WIN_VIEWS}
            for c, (one, shape) in zip(obs['header'], day_views):
                line = c['lines'][0]
                pseudo = {'box': (0, 0, shape[1], shape[0]), 'lines': [line]}
                c['win'] = {v: readers.assign_words(pseudo, words[one[v]], readers.SCALE[v]) if line else ['']
                            for v in config.WIN_VIEWS}
            result.append(obs)
        for f in files:
            os.remove(f)
        log(f'  observed {cache.stem}: {len(result)} images')
        extras = list(pool.map(r2obs._extra_one, [(o, {}) for o in result], chunksize=2))
    for obs, cells in zip(result, extras):
        for cell, e in zip(obs['events'], cells):
            cell['rec']['server'] = e['server']
            cell['other'] = e['other']
    cache.write_text(json.dumps(result), encoding='utf-8')
    log(f'  server/other readings {cache.stem} done')
    return result
