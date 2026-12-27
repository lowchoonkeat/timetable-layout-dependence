"""The three line recognisers on the GPU, in one process (iteration 7).

Same preprocessing and CTC decoding as readers.recognise_line. Only lines with the same canvas width share a
batch, so that a line's input tensor does not depend on the other lines. A session that is not really on CUDA
is an error: there is no silent fall back to the CPU.
"""
from pathlib import Path

import cv2
import numpy as np

from . import config, readers

MODELS = ('ppv4', 'env5', 'server')
BATCH = 1
_SESSIONS = {}


def model_paths():
    files = dict(readers.model_files())
    d = config.CACHE / 'models' / 'ppocrv5_server'
    files['server'] = (d / 'inference.onnx', d / 'inference.yml')
    return files


def session(name, cpu=False):
    key = name, cpu
    if key not in _SESSIONS:
        import onnxruntime as ort
        import yaml
        path, yml = model_paths()[name]
        opts = ort.SessionOptions()
        opts.log_severity_level = 3
        if cpu:
            opts.intra_op_num_threads = 1
            sess = ort.InferenceSession(str(path), opts, providers=['CPUExecutionProvider'])
        else:
            ort.preload_dlls()
            sess = ort.InferenceSession(str(path), opts, providers=[
                ('CUDAExecutionProvider', {'cudnn_conv_algo_search': 'HEURISTIC', 'use_tf32': 0}), 'CPUExecutionProvider'])
            sess.disable_fallback()
            if sess.get_providers()[0] != 'CUDAExecutionProvider':
                raise RuntimeError(f'CUDA not available for {name}: providers {sess.get_providers()}')
        if yml:
            chars = yaml.safe_load(Path(yml).read_text(encoding='utf-8'))['PostProcess']['character_dict']
        else:
            chars = sess.get_modelmeta().custom_metadata_map['character'].splitlines()
        _SESSIONS[key] = (sess, [''] + list(chars) + [' '])
    return _SESSIONS[key]


def strip_of(image, box):
    """CPU part of the preprocessing: the padded crop resized to height 48 (uint8), or None."""
    if box is None:
        return None
    x0, y0, x1, y1 = box
    pad = max(2, (y1 - y0) // 4)
    crop = image[max(0, y0 - pad):y1 + pad, max(0, x0 - pad - 2):x1 + pad + 2]
    w = max(16, int(round(crop.shape[1] * 48 / crop.shape[0])))
    return cv2.resize(crop, (w, 48), interpolation=cv2.INTER_CUBIC)


def decode(probs, chars):
    ids, conf = probs.argmax(axis=1), probs.max(axis=1)
    text, used, prev = [], [], 0
    for i, c in zip(ids, conf):
        if i != 0 and i != prev:
            text.append(chars[i] if i < len(chars) else '')
            used.append(float(c))
        prev = i
    if not used:
        return ['', 0.0, 0.0]
    return [''.join(text).strip(), min(used), float(np.mean(used))]


def recognise(strips, name, cpu=False, batch=None):
    """strips: list of uint8 line images (or None) -> list of [text, min probability, mean]."""
    sess, chars = session(name, cpu)
    batch = batch or BATCH
    out = [['', 0.0, 0.0] for _ in strips]
    widths = {}
    for i, s in enumerate(strips):
        if s is not None:
            widths.setdefault(max(s.shape[1], 320), []).append(i)
    for width, ids in sorted(widths.items()):
        for start in range(0, len(ids), batch):
            part = ids[start:start + batch]
            x = np.zeros((len(part), 48, width), np.float32)
            for n, i in enumerate(part):
                x[n, :, :strips[i].shape[1]] = strips[i].astype(np.float32) / 127.5 - 1.0
            x = np.repeat(x[:, None], 3, axis=1)
            probs = sess.run(None, {sess.get_inputs()[0].name: x})[0]
            for n, i in enumerate(part):
                out[i] = decode(probs[n], chars)
    return out
