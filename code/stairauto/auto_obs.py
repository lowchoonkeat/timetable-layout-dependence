"""Round-1 readers on every text line found by layout_auto; the server model on the chosen lines (image-only)."""
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2

from . import config, extra, layout, layout_auto, readers

DIR = config.CACHE / 'auto_i6'


def prepare(args):
    path, view_dir = args
    gray = layout.read_gray(path)
    structure = layout_auto.analyse(gray)
    obs = {'path': path, 'pm_below': 8, 'width': gray.shape[1], 'height': gray.shape[0],
           'sharpness': float(cv2.Laplacian(gray, cv2.CV_64F).var()), 'layout_ok': structure is not None,
           'header': [], 'times': [], 'events': []}
    rotated = []            # (day cell index, rotation index, image)
    if structure:
        for kind in ('header', 'times', 'events'):
            for n, c in enumerate(structure[kind]):
                crop = gray[c['box'][1]:c['box'][3], c['box'][0]:c['box'][2]]
                c['sharp'] = float(cv2.Laplacian(crop, cv2.CV_64F).var())
                images = c.pop('images', None)
                sources = images or [gray] * len(c['lines'])
                c['rec'] = {m: [readers.recognise_line(img, b, m) for img, b in zip(sources, c['lines'])]
                            for m in config.REC_MODELS}
                if images:
                    rotated += [(n, i, img) for i, img in enumerate(images)]
                obs[kind].append(c)
    views, turned = {}, []
    for v in config.WIN_VIEWS:
        out = os.path.join(view_dir, f'{Path(path).stem}__{v}.png')
        cv2.imencode('.png', readers.make_view(gray, v), [cv2.IMWRITE_PNG_COMPRESSION, 1])[1].tofile(out)
        views[v] = out
    for n, i, image in rotated:
        one = {}
        for v in config.WIN_VIEWS:
            out = os.path.join(view_dir, f'{Path(path).stem}__day{n}r{i}_{v}.png')
            cv2.imencode('.png', readers.make_view(image, v), [cv2.IMWRITE_PNG_COMPRESSION, 1])[1].tofile(out)
            one[v] = out
        turned.append((n, i, one, image.shape))
    return obs, views, turned


def _server_one(job):
    path, boxes = job
    extra._server_session()
    gray = layout.read_gray(path)
    return [list(readers.recognise_line(gray, b, 'server')) for b in boxes]


def server_reader(known_files=()):
    """read_server callback for layout_auto.compose. known_files: earlier observation files of the same images;
    a reading is reused only for the identical image path and line box (same crop, same model)."""
    known = {}
    for f in (*known_files, config.CACHE / 'auto_i5' / 'server.json',
              config.CACHE / 'auto_i5b' / 'server.json', DIR / 'server.json'):
        if not f.exists():
            continue
        data = json.loads(f.read_text(encoding='utf-8'))
        if isinstance(data, dict):
            for k, v in data.items():
                known.setdefault(k, v)
        else:
            for o in data:
                for cell in o['events']:
                    for b, reading in zip(cell['lines'], cell.get('rec', {}).get('server', [])):
                        if b:
                            known.setdefault(json.dumps([o['path'], list(b)]), reading)

    def read(raw, wanted):
        missing = {}
        for i, n, line in wanted:
            box = list(raw[i]['events'][n]['lines'][line])
            if json.dumps([raw[i]['path'], box]) not in known:
                missing.setdefault(raw[i]['path'], []).append(box)
        if missing:
            print(f'  server model: {sum(map(len, missing.values()))} new lines of {len(wanted)}', flush=True)
            with ProcessPoolExecutor(10) as pool:
                for (path, boxes), out in zip(missing.items(), pool.map(_server_one, missing.items())):
                    for b, reading in zip(boxes, out):
                        known[json.dumps([path, b])] = reading
            store = DIR / 'server.json'
            old = json.loads(store.read_text(encoding='utf-8')) if store.exists() else {}
            old.update({json.dumps([p, b]): known[json.dumps([p, b])] for p, bs in missing.items() for b in bs})
            DIR.mkdir(parents=True, exist_ok=True)
            store.write_text(json.dumps(old), encoding='utf-8')
        for i, n, line in wanted:
            cell = raw[i]['events'][n]
            cell['rec'].setdefault('server', [None] * len(cell['lines']))
            r = known[json.dumps([raw[i]['path'], list(cell['lines'][line])])]
            cell['rec']['server'][line] = list(r) if len(r) > 2 else [*r, r[-1]]     # some old files hold 2 values
        for o in raw:           # cells without a chosen line still need the (empty) server entry
            for cell in o['events']:
                cell['rec'].setdefault('server', [None] * len(cell['lines']))

    return read


def observe(items, name, log=print):
    """items: (inst, page, condition, path) -> raw observations (roles not yet assigned)."""
    DIR.mkdir(parents=True, exist_ok=True)
    cache = DIR / f'raw_{name}.json'
    if cache.exists():
        data = json.loads(cache.read_text(encoding='utf-8'))
        if [d['path'] for d in data] == [i[3] for i in items]:
            return data
    work = DIR / 'views' / name
    work.mkdir(parents=True, exist_ok=True)
    result = []
    with ProcessPoolExecutor(10) as pool:
        for start in range(0, len(items), 200):
            part = items[start:start + 200]
            prepared = list(pool.map(prepare, [(p, str(work)) for *_, p in part], chunksize=2))
            files = [v for _, views, _ in prepared for v in views.values()]
            files += [v for *_, turned in prepared for _, _, one, _ in turned for v in one.values()]
            words = readers.windows_ocr(files, work)
            for (inst, page, cond, _), (obs, views, turned) in zip(part, prepared):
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
    return result
