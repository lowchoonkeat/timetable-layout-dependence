"""Round-2 supplementary observation of already rendered page images (image-only, round-1 readers untouched).

Per event cell: 'server' = readings of the same line boxes by PP-OCRv5_server_rec, and
'other' = text of the remaining segments (teacher lines etc.) as [text, centred].
"""
import json
from concurrent.futures import ProcessPoolExecutor

from . import config, layout, layout_real, readers


def _server_session():
    if 'server' not in readers._SESSIONS:
        import onnxruntime as ort
        import yaml
        d = config.CACHE / 'models' / 'ppocrv5_server'
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.log_severity_level = 3
        sess = ort.InferenceSession(str(d / 'inference.onnx'), opts, providers=['CPUExecutionProvider'])
        chars = yaml.safe_load((d / 'inference.yml').read_text(encoding='utf-8'))['PostProcess']['character_dict']
        readers._SESSIONS['server'] = (sess, [''] + list(chars) + [' '])


def one(obs):
    _server_session()
    gray = layout.read_gray(obs['path'])
    out = []
    for cell in obs['events']:
        box = cell['box']
        server = [readers.recognise_line(gray, b, 'server')[:2] for b in cell['lines']]
        used = [b for b in cell['lines'] if b]
        other = []
        for band in layout_real._text_segments(gray, box):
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


def augment(observations, name, log=print):
    """Adds cell['rec']['server'] and cell['other'] in place (cached in CACHE/real_r2/)."""
    cache = config.CACHE / 'real_r2' / f'extra_{name}.json'
    cache.parent.mkdir(parents=True, exist_ok=True)
    paths = [o['path'] for o in observations]
    data = json.loads(cache.read_text(encoding='utf-8')) if cache.exists() else None
    if data is None or data['paths'] != paths:
        with ProcessPoolExecutor(10) as pool:
            cells = list(pool.map(one, observations, chunksize=2))
        data = {'paths': paths, 'cells': cells}
        cache.write_text(json.dumps(data), encoding='utf-8')
        log(f'  extra observation {name}: {len(paths)} images')
    for obs, cells in zip(observations, data['cells']):
        for cell, extra in zip(obs['events'], cells):
            cell['rec']['server'] = extra['server']
            cell['other'] = extra['other']
    return observations
