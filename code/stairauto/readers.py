"""Run the layout analysis and all OCR readers; cache one observation JSON per page image."""
import json
import os
import subprocess
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from . import config, layout, layout_real

SCALE = {'x2': 2, 'x3sharp': 3, 'bin': 2}
_SESSIONS = {}


def make_view(gray, view):
    s = SCALE[view]
    up = cv2.resize(gray, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)
    if view == 'x3sharp':
        up = cv2.addWeighted(up, 1.8, cv2.GaussianBlur(up, (0, 0), 2), -0.8, 0)
    elif view == 'bin':
        up = cv2.threshold(up, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
    return up


def model_files():
    import rapidocr_onnxruntime
    bundled = Path(rapidocr_onnxruntime.__file__).parent / 'models' / 'ch_PP-OCRv4_rec_infer.onnx'
    en = config.CACHE / 'models' / 'en_ppocrv5'
    return {'ppv4': (bundled, None), 'env5': (en / 'inference.onnx', en / 'inference.yml')}


def rec_session(name):
    if name not in _SESSIONS:
        import onnxruntime as ort
        import yaml
        path, yml = model_files()[name]
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.log_severity_level = 3
        sess = ort.InferenceSession(str(path), opts, providers=['CPUExecutionProvider'])
        if yml:
            chars = yaml.safe_load(Path(yml).read_text(encoding='utf-8'))['PostProcess']['character_dict']
        else:
            chars = sess.get_modelmeta().custom_metadata_map['character'].splitlines()
        _SESSIONS[name] = (sess, [''] + list(chars) + [' '])
    return _SESSIONS[name]


def recognise_line(gray, box, name):
    """CTC greedy decoding of one text line. Returns (text, min char probability, mean)."""
    if box is None:
        return '', 0.0, 0.0
    sess, chars = rec_session(name)
    x0, y0, x1, y1 = box
    pad = max(2, (y1 - y0) // 4)
    crop = gray[max(0, y0 - pad):y1 + pad, max(0, x0 - pad - 2):x1 + pad + 2]
    h = 48
    w = max(16, int(round(crop.shape[1] * h / crop.shape[0])))
    crop = cv2.resize(crop, (w, h), interpolation=cv2.INTER_CUBIC)
    canvas = np.zeros((h, max(w, 320)), np.float32)
    canvas[:, :w] = crop.astype(np.float32) / 127.5 - 1.0
    x = np.repeat(canvas[None, None], 3, axis=1)
    probs = sess.run(None, {sess.get_inputs()[0].name: x})[0][0]
    ids, conf = probs.argmax(axis=1), probs.max(axis=1)
    text, used, prev = [], [], 0
    for i, c in zip(ids, conf):
        if i != 0 and i != prev:
            text.append(chars[i] if i < len(chars) else '')
            used.append(float(c))
        prev = i
    if not used:
        return '', 0.0, 0.0
    return ''.join(text).strip(), min(used), float(np.mean(used))


def prepare(args):
    """Worker: layout + line recognisers + write the Windows OCR view images."""
    path, view_dir, real = args
    gray = layout.read_gray(path)
    structure = (layout_real if real else layout).analyse(gray)
    sharp = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    obs = {'path': path, 'pm_below': 8 if real else 0, 'width': gray.shape[1], 'height': gray.shape[0], 'sharpness': sharp,
           'layout_ok': structure is not None, 'header': [], 'times': [], 'events': []}
    if structure:
        for kind in ('header', 'times', 'events'):
            for c in structure[kind]:
                crop = gray[c['box'][1]:c['box'][3], c['box'][0]:c['box'][2]]
                c['sharp'] = float(cv2.Laplacian(crop, cv2.CV_64F).var())
                c['rec'] = {m: [recognise_line(gray, b, m) for b in c['lines']] for m in config.REC_MODELS}
                obs[kind].append(c)
    views = {}
    for v in config.WIN_VIEWS:
        out = os.path.join(view_dir, f'{Path(path).stem}__{v}.png')
        cv2.imencode('.png', make_view(gray, v), [cv2.IMWRITE_PNG_COMPRESSION, 1])[1].tofile(out)
        views[v] = out
    return obs, views


def windows_ocr(paths, work, procs=6):
    """Call ocr_win.ps1 in a few long-running Windows PowerShell 5.1 processes."""
    chunks = [paths[i::procs] for i in range(procs)]

    def run(i):
        if not chunks[i]:
            return []
        lst, out = work / f'list{i}.txt', work / f'out{i}.jsonl'
        lst.write_text('\n'.join(chunks[i]), encoding='utf-8')
        subprocess.run(['powershell.exe', '-NoProfile', '-ExecutionPolicy', 'Bypass', '-File',
                        str(config.ROOT / 'ocr_win.ps1'), '-ListFile', str(lst), '-OutFile', str(out)],
                       check=True)
        return [json.loads(line) for line in out.read_text(encoding='utf-8').splitlines()]

    with ThreadPoolExecutor(procs) as pool:
        return {r['path']: r['words'] or [] for rows in pool.map(run, range(procs)) for r in rows}


def assign_words(cell, words, scale):
    """Text of each line band from page-level OCR words (word centre inside band)."""
    x0, y0, x1, y1 = cell['box']
    bands = cell['lines']
    out = [[] for _ in bands]
    for w in words:
        cx, cy = (w['x'] + w['w'] / 2) / scale, (w['y'] + w['h'] / 2) / scale
        if not (x0 - 2 <= cx <= x1 + 2 and y0 - 2 <= cy <= y1 + 2):
            continue
        present = [k for k, b in enumerate(bands) if b is not None]
        if cell.get('strict'):  # bands are only part of the cell's text (other text is ignored)
            present = [k for k in present if bands[k][0] - 6 <= cx <= bands[k][2] + 6
                       and bands[k][1] - 3 <= cy <= bands[k][3] + 3]
        if not present:
            continue
        i = min(present, key=lambda k: abs((bands[k][1] + bands[k][3]) / 2 - cy))
        out[i].append((w['x'], w['t']))
    return [' '.join(t for _, t in sorted(line)) for line in out]


def observe(items, tag, split, log=print, real=False):
    """items: (inst, page, condition, path). Returns list of observation dicts (cached)."""
    cache = config.CACHE / tag / f'obs_{split}.json'
    if cache.exists():
        data = json.loads(cache.read_text(encoding='utf-8'))
        if [d['path'] for d in data] == [i[3] for i in items]:
            return data
    work = config.CACHE / tag / 'views' / split
    work.mkdir(parents=True, exist_ok=True)
    result, batch = [], 400
    with ProcessPoolExecutor(10) as pool:
        for start in range(0, len(items), batch):
            part = items[start:start + batch]
            prepared = list(pool.map(prepare, [(p, str(work), real) for *_, p in part], chunksize=4))
            words = windows_ocr([v for _, views in prepared for v in views.values()], work)
            for (inst, page, cond, _), (obs, views) in zip(part, prepared):
                obs.update(inst=inst, page=page, condition=cond)
                for kind in ('header', 'times', 'events'):
                    for c in obs[kind]:
                        c['win'] = {v: assign_words(c, words[views[v]], SCALE[v]) for v in config.WIN_VIEWS}
                result.append(obs)
                for v in views.values():
                    os.remove(v)
            log(f'  observed {split}: {len(result)}/{len(items)}')
    cache.write_text(json.dumps(result), encoding='utf-8')
    return result


def lines_of(cell, reader):
    """List of per-line strings for a reader name from config.READERS."""
    kind, name = reader.split('_', 1)
    if kind == 'win':
        return cell['win'][name]
    return [t for t, _, _ in cell['rec'][name]]
