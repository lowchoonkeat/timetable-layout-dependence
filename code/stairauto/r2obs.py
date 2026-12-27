"""Observations for iteration 4: round-1 readers on the layout_real2 boxes (image-only).

Server-model readings of line boxes that are unchanged since the round-2 observation are reused.
"""
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2

from . import config, extra, layout, layout_real2, readers

DIR = config.CACHE / 'real_r2b'
OLD_TAG = 'real_98309e82'


def prepare(args):
    path, view_dir = args
    gray = layout.read_gray(path)
    structure = layout_real2.analyse(gray)
    obs = {'path': path, 'pm_below': 8, 'width': gray.shape[1], 'height': gray.shape[0],
           'sharpness': float(cv2.Laplacian(gray, cv2.CV_64F).var()), 'layout_ok': structure is not None,
           'header': [], 'times': [], 'events': []}
    if structure:
        for kind in ('header', 'times', 'events'):
            for c in structure[kind]:
                crop = gray[c['box'][1]:c['box'][3], c['box'][0]:c['box'][2]]
                c['sharp'] = float(cv2.Laplacian(crop, cv2.CV_64F).var())
                c['rec'] = {m: [readers.recognise_line(gray, b, m) for b in c['lines']] for m in config.REC_MODELS}
                obs[kind].append(c)
    views = {}
    for v in config.WIN_VIEWS:
        out = os.path.join(view_dir, f'{Path(path).stem}__{v}.png')
        cv2.imencode('.png', readers.make_view(gray, v), [cv2.IMWRITE_PNG_COMPRESSION, 1])[1].tofile(out)
        views[v] = out
    return obs, views


def _extra_one(args):
    """Server readings for new line boxes (cached ones are passed in) and the other text of each cell."""
    obs, known = args
    gray = layout.read_gray(obs['path'])
    out = []
    for cell in obs['events']:
        box = cell['box']
        server = []
        for b in cell['lines']:
            k = json.dumps(list(b)) if b else None
            if b is None:
                server.append(['', 0.0, 0.0])
            elif k in known:
                server.append(known[k])
            else:
                extra._server_session()
                server.append(list(readers.recognise_line(gray, b, 'server')))
        used = [b for b in cell['lines'] if b]
        other = []
        for band in layout_real2._text_segments(gray, box):
            for seg in band:
                cy = (seg[1] + seg[3]) / 2
                if any(u[0] - 4 <= (seg[0] + seg[2]) / 2 <= u[2] + 4 and u[1] - 3 <= cy <= u[3] + 3 for u in used):
                    continue
                centred = abs((seg[0] + seg[2]) / 2 - (box[0] + box[2]) / 2) < 0.08 * (box[2] - box[0])
                text = readers.recognise_line(gray, seg, 'env5')[0]
                if text:
                    other.append([text, bool(centred)])
        out.append({'server': server, 'other': other})
    return out


def _known_server_readings():
    """image path -> {line box: server reading} from the round-2 observation."""
    out = {}
    for name in ('dev', 'T1', 'cal'):
        obs_file = config.CACHE / OLD_TAG / f'obs_{name}.json'
        extra_file = config.CACHE / 'real_r2' / f'extra_{name}.json'
        if not (obs_file.exists() and extra_file.exists()):
            continue
        data = json.loads(extra_file.read_text(encoding='utf-8'))
        for o, path, cells in zip(json.loads(obs_file.read_text(encoding='utf-8')), data['paths'], data['cells']):
            assert o['path'] == path
            known = out.setdefault(path, {})
            for cell, e in zip(o['events'], cells):
                for b, reading in zip(cell['lines'], e['server']):
                    if b:
                        known[json.dumps(list(b))] = reading
    for prev in DIR.glob('prev_*.json'):     # earlier observations of this iteration (same crops, same model)
        for o in json.loads(prev.read_text(encoding='utf-8')):
            known = out.setdefault(o['path'], {})
            for cell in o['events']:
                for b, reading in zip(cell['lines'], cell['rec']['server']):
                    if b:
                        known[json.dumps(list(b))] = reading
    return out


def observe(items, name, log=print):
    """items: (inst, page, condition, path) -> observations with all six readers and 'other' text (cached)."""
    cache = DIR / f'obs_{name}.json'
    if cache.exists():
        data = json.loads(cache.read_text(encoding='utf-8'))
        if [d['path'] for d in data] == [i[3] for i in items]:
            return data
    work = DIR / 'views' / name
    work.mkdir(parents=True, exist_ok=True)
    known = _known_server_readings()
    with ProcessPoolExecutor(10) as pool:
        prepared = list(pool.map(prepare, [(p, str(work)) for *_, p in items], chunksize=4))
        words = readers.windows_ocr([v for _, views in prepared for v in views.values()], work)
        result = []
        for (inst, page, cond, _), (obs, views) in zip(items, prepared):
            obs.update(inst=inst, page=page, condition=cond)
            for kind in ('header', 'times', 'events'):
                for c in obs[kind]:
                    c['win'] = {v: readers.assign_words(c, words[views[v]], readers.SCALE[v])
                                for v in config.WIN_VIEWS}
            result.append(obs)
            for v in views.values():
                os.remove(v)
        log(f'  observed {name}: {len(result)} images')
        jobs = [(o, known.get(o['path'], {})) for o in result]
        extras = list(pool.map(_extra_one, jobs, chunksize=2))
    for obs, cells in zip(result, extras):
        for cell, e in zip(obs['events'], cells):
            cell['rec']['server'] = e['server']
            cell['other'] = e['other']
    cache.write_text(json.dumps(result), encoding='utf-8')
    log(f'  server/other readings {name} done')
    return result
