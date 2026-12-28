"""Round 10, wide-input adapter (image-only). Developed and tested on synthetic re-renderings ONLY.

Two things the round-8 reading cannot handle, both decided from what was read on the page itself:
  transposed grid   the top row holds weekday names and the left column does not: the page is analysed again with
                    days along the top and time slots down the left (cells stay upright, their text is not moved);
  start-only / bare-hour headers   most slot labels hold one time (or "8", "8-9") instead of a range: every label is
                    rewritten to "HH:MM - HH:MM"; a single start ends at the next slot's start, the last one after the
                    usual step.
When neither trigger is met the observation of obs_i8 is returned unchanged (the same object). The adapter works on
raw observations, before any arm, so M0, M2b, M4, H and S receive the same input.

    observe(items, name, folder, adapter=True, cpu=False) -> raw observations
    adapt(raw, reread=None)                              -> the same on observations already read
"""
import json
import os
import re
import tempfile
from collections import Counter
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from . import config, defill_i8 as defill, gpu_rec, layout, layout_auto, layout_i8, layout_real2, obs_i8, parse, readers, \
    roles_i8
from .obs_i7 import anchor, merge_right, split_tall

SHARE = 0.6                     # share of the labels that must agree before a trigger fires
_BARE_RANGE = re.compile(r'^\D{0,2}?(\d{1,2})\s*[-\u2013\u2014~]\s*(\d{1,2})\s*([AaPp])?\.?\s*[Mm]?\.?\D{0,2}$')
_SINGLE = re.compile(r'^[^\d]{0,3}?(\d{1,2})(?:\s*[:.;h]\s*([0-5]\d)|([0-5]\d))?\s*([AaPp])?\.?\s*[Mm]?\.?[^\d]{0,3}$')


def _texts(cell, reader):
    if not cell['lines'] or cell['lines'][0] is None:
        return []
    try:
        return [x for x in layout_auto.texts(cell, reader) if x]
    except KeyError:
        return []


def _day_of(cell):
    """Weekday most readers see in the label, or None."""
    votes = Counter(parse.parse_day(' '.join(_texts(cell, r))) for r in layout_auto.READERS)
    day, n = votes.most_common(1)[0]
    return day if day is not None and 2 * n > len(layout_auto.READERS) else None


def transposed(obs):
    """Weekday names along the top and not down the left side."""
    if not obs.get('layout_ok'):
        return False
    top = [c for c in obs['times'] if c['lines'] and c['lines'][0] is not None]
    left = [c for c in obs['header'] if c['lines'] and c['lines'][0] is not None]
    days_top = {_day_of(c) for c in top} - {None}
    if len(days_top) < 3 or sum(_day_of(c) is not None for c in top) < SHARE * len(top):
        return False
    return not left or sum(_day_of(c) is not None for c in left) < (1 - SHARE) * len(left)


# ---------------------------------------------------------------- headers with one time or bare hours

def _minutes(hour, minute, mark):
    """12-hour reading with the pipeline's convention: without a mark, hours below 8 are afternoon."""
    if mark:
        if hour > 12:
            return None
        hour = hour % 12 + (12 if mark.lower() == 'p' else 0)
    elif 0 < hour < 8:
        hour += 12
    return hour * 60 + minute if hour < 24 else None


def one_label(lines):
    """One reader's lines of one slot label -> (start, end or None) if it holds a single time or a bare range."""
    if roles_i8.read_label(lines)[0]:
        return None                                  # an ordinary range: leave it to the pipeline
    text = ' '.join(lines).strip()
    m = _BARE_RANGE.match(text)
    if m:
        start, end = _minutes(int(m[1]), 0, m[3]), _minutes(int(m[2]), 0, m[3])
        if start is None or end is None:
            return None
        if end <= start:
            end += 720
        if m[3] and end - start > 240:
            start += 720
        return (start, end) if 0 <= start < end <= min(1440, start + 240) else None
    m = _SINGLE.match(text)
    if m:
        start = _minutes(int(m[1]), int(m[2] or m[3] or 0), m[4])
        return None if start is None else (start, None)
    return None


def _column(cell):
    """Majority single-time reading of one label cell, or None."""
    votes = Counter(one_label(_texts(cell, r)) for r in layout_auto.READERS)
    votes.pop(None, None)
    if not votes:
        return None
    return votes.most_common(1)[0][0]


def _later(values):
    """Twelve hours are added to a start that would fall back behind the one before it."""
    out, previous = [], None
    for v in values:
        if v and previous is not None and v[0] <= previous and v[0] + 720 < 1440:
            v = (v[0] + 720, None if v[1] is None else v[1] + 720)
        if v:
            previous = v[0]
        out.append(v)
    return out


def _one_line(cell):
    """The label cell holds a single printed line (a period number above a range is two)."""
    return len([x for x in cell['lines'] if x]) == 1


def _slot_numbers(cells):
    """Bare 1, 2, 3, ... in column order: period numbers, not clock hours."""
    found = []
    for cell in sorted(cells, key=lambda c: c['col']):
        votes = Counter(' '.join(_texts(cell, r)).strip() for r in layout_auto.READERS)
        text = votes.most_common(1)[0][0]
        if text.isdigit():
            found.append(int(text))
    return len(found) >= 3 and found == list(range(1, len(found) + 1))


def single_headers(times):
    """True when the slot labels are one-line single times or bare ranges, in increasing order, and hardly any is an
    ordinary range. Cells with two printed lines (a period number above a range, say) never count."""
    cells = [c for c in times if any(_texts(c, r) for r in layout_auto.READERS)]
    if len(cells) < 3:
        return False
    ranged = sum(sum(roles_i8.read_label(_texts(c, r))[0] is not None for r in layout_auto.READERS) >= 2 for c in cells)
    held = [c for c in cells if _one_line(c) and _column(c) is not None]
    if len(held) < SHARE * len(cells) or ranged >= (1 - SHARE) * len(cells) or _slot_numbers(cells):
        return False
    starts = [v[0] for v in _later([_column(c) for c in sorted(held, key=lambda c: c['col'])])]
    rising = sum(20 <= b - a <= 240 for a, b in zip(starts, starts[1:]))
    return rising >= SHARE * (len(starts) - 1)


def ranged_times(times):
    """Every slot label rewritten as 'HH:MM - HH:MM' for every reader (empty where nothing can be said)."""
    order = sorted(range(len(times)), key=lambda i: times[i]['col'])
    consensus = _later([_column(times[i]) for i in order])
    starts = [v[0] if v else None for v in consensus]
    steps = [b - a for a, b in zip(starts, starts[1:]) if a is not None and b is not None and b > a]
    step = int(np.median(steps)) if steps else 60
    out = list(times)
    for n, i in enumerate(order):
        cell = times[i]
        following = starts[n + 1] if n + 1 < len(order) else None

        def text(reader):
            value = one_label(_texts(cell, reader)) or (consensus[n] if consensus[n] else None)
            if value is None:
                return ''
            start, end = value
            if consensus[n] and abs(consensus[n][0] - start) == 720:
                start, end = consensus[n][0], None if end is None else consensus[n][1]
            if end is None:
                end = following if following is not None and following > start else start + step
            return f'{parse.hhmm(start)} - {parse.hhmm(end)}' if 0 <= start < end < 1440 else ''
        lines = [x for x in cell['lines'] if x]
        new = {k: v for k, v in cell.items() if k not in ('lines', 'win', 'rec')}
        new['lines'] = [layout_auto.union(lines) if lines else None]
        new['win'] = {v: [text(f'win_{v}')] for v in cell['win']}
        new['rec'] = {m: [[text(f'rec_{m}'), 1.0, 1.0]] for m in cell['rec']}
        out[i] = new
    return out


# ---------------------------------------------------------------- transposed grid

def analyse_transposed(gray, rgb, grid='new'):
    """obs_i8.analyse with days along the top and slots down the left. Same structure as obs_i8.analyse returns:
    'header' = day labels, 'times' = slot labels, events with col = day index and r0/r1 = slot rows covered."""
    found = obs_i8.GRIDS[grid](gray)
    if found is None:
        return None, gray, {}
    top, left, candidates = found
    clean, unit = defill.page(rgb, gray, candidates, candidates)
    bare = defill.unruled(clean, top + left + candidates)
    times, labels, events, canvases = [], [], [], {}
    for i, box in enumerate(left):
        bands = layout_real2._text_segments(gray, box)
        times.append({'box': box, 'col': i, 'r0': 0, 'r1': 0,
                      'lines': [layout_auto.union(b) for b in bands] or [None]})
    for i, box in enumerate(top):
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
        for b in blocks:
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
        cx = (box[0] + box[2]) / 2
        day = [i for i, d in enumerate(top) if d[0] - 2 <= cx <= d[2] + 2]
        rows = [i for i, s in enumerate(left) if box[1] - 2 <= (s[1] + s[3]) / 2 <= box[3] + 2]
        if len(day) != 1 or not rows or not blocks:
            continue
        lines, anchors = [], []
        for block in blocks:
            h, v = anchor(block['lines'], box, size)
            lines += block['lines']
            anchors += [[h, v, len(anchors)]] * len(block['lines'])
        canvases[len(events)] = canvas
        events.append({'box': box, 'col': day[0], 'r0': rows[0], 'r1': rows[-1] + 1, 'half': None,
                       'lines': lines, 'anchors': anchors, 'strict': True, 'solid': [solid[s] for s in lines]})
    return {'header': labels, 'times': times, 'events': events}, clean, canvases


@contextmanager
def _swap(module, name, value):
    old = getattr(module, name)
    setattr(module, name, value)
    try:
        yield
    finally:
        setattr(module, name, old)


def _cpu_sessions(threads=8):
    """gpu_rec's CPU sessions use one thread; give them a few. Preprocessing and decoding are unchanged."""
    import onnxruntime as ort
    import yaml
    for name, (path, yml) in gpu_rec.model_paths().items():
        if (name, True) in gpu_rec._SESSIONS:
            continue
        opts = ort.SessionOptions()
        opts.log_severity_level = 3
        opts.intra_op_num_threads = min(threads, os.cpu_count() or 1)
        sess = ort.InferenceSession(str(path), opts, providers=['CPUExecutionProvider'])
        chars = (yaml.safe_load(Path(yml).read_text(encoding='utf-8'))['PostProcess']['character_dict'] if yml
                 else sess.get_modelmeta().custom_metadata_map['character'].splitlines())
        gpu_rec._SESSIONS[name, True] = (sess, [''] + list(chars) + [' '])


def read_pages(paths, cpu=False, analyse=None):
    """obs_i8.observe for a few pages, in this process and without writing to the shared reading caches."""
    out = []
    if cpu:
        _cpu_sessions()
    with tempfile.TemporaryDirectory() as work:
        for n, path in enumerate(paths):
            with _swap(obs_i8, 'analyse', analyse or obs_i8.analyse):
                obs, views, turned, strips = obs_i8.prepare((path, work, n, 'new'))
            if obs.pop('done', False):
                out.append(obs)
                continue
            cells = [(c, cut) for c, cut in zip(obs['header'] + obs['times'] + obs['events'], strips)]
            flat = [s for _, cut in cells for s in cut]
            for m in gpu_rec.MODELS:
                got, at = gpu_rec.recognise(flat, m, cpu=cpu), 0
                for c, cut in cells:
                    c.setdefault('rec', {})[m] = got[at:at + len(cut)]
                    at += len(cut)
            files = [*views.values(), *(v for _, _, one, _ in turned for v in one.values())]
            words = readers.windows_ocr(files, Path(work)) if files else {}
            for kind in ('header', 'times', 'events'):
                for c in obs[kind]:
                    c['win'] = {v: readers.assign_words(c, words[views[v]], readers.SCALE[v]) for v in config.WIN_VIEWS}
            for i_cell, i, one, shape in turned:
                cell = obs['header'][i_cell]
                line = cell['lines'][i]
                pseudo = {'box': (0, 0, shape[1], shape[0]), 'lines': [line]}
                for v in config.WIN_VIEWS:
                    cell['win'][v][i] = readers.assign_words(pseudo, words[one[v]], readers.SCALE[v])[0] if line else ''
            out.append(json.loads(json.dumps(obs)))          # the form a cached observation has
    return out


def adapt(raw, reread=None, cpu=False):
    """The adapter on observations already read. reread: path -> observation of the transposed analysis."""
    reread = reread or (lambda path: read_pages([path], cpu, analyse_transposed)[0])
    out = []
    for obs in raw:
        if transposed(obs):
            new = reread(obs['path'])
            obs = {**obs, **{k: v for k, v in new.items() if k not in ('inst', 'page', 'condition', 'path')},
                   'adapted': ['transposed']}
        if obs.get('layout_ok') and single_headers(obs['times']):
            obs = {**obs, 'times': ranged_times(obs['times']), 'adapted': [*obs.get('adapted', []), 'headers']}
        out.append(obs)
    return out


def observe(items, name, folder, log=print, adapter=True, cpu=False):
    """items: (inst, page, condition, path). GPU mode reads through obs_i8.observe (the frozen path and its caches);
    CPU mode reads in this process. adapter=False gives the round-8 observations."""
    if cpu:
        raw = [{**o, 'inst': i[0], 'page': i[1], 'condition': i[2], 'path': i[3]}
               for i, o in zip(items, read_pages([i[3] for i in items], cpu=True))]
    else:
        raw = obs_i8.observe(items, name, folder, log)
    if not adapter:
        return raw
    out = adapt(raw, cpu=cpu)
    log(f'  wide input: {Counter(t for o in out for t in o.get("adapted", []))} of {len(out)} pages')
    return out


def main(argv):
    """exp_s.py observe NAME FILE.pdf [...] [--no-adapter] [--gpu]: clean pages of new PDFs -> cache/s10/obs/."""
    import argparse
    import pymupdf
    ap = argparse.ArgumentParser(prog='exp_s.py observe')
    ap.add_argument('name')
    ap.add_argument('pdf', nargs='+')
    ap.add_argument('--no-adapter', action='store_true')
    ap.add_argument('--gpu', action='store_true')
    args = ap.parse_args(argv)
    out = config.CACHE / 's10' / 'obs' / args.name
    target = out / f'raw_{"plain" if args.no_adapter else "wide"}.json'
    if target.exists():
        raise SystemExit(f'{target} exists')
    (out / 'images').mkdir(parents=True, exist_ok=True)
    items = []
    for name in args.pdf:
        with pymupdf.open(name) as doc:
            for page in doc:
                path = out / 'images' / f'{len(items):03d}_0_clean.png'
                if not path.exists():
                    page.get_pixmap(dpi=config.REAL_DPI).save(path)
                items.append((len(items), 0, 'clean', str(path)))
    raw = observe(items, args.name, 's10', print, not args.no_adapter, not args.gpu)
    target.write_text(json.dumps(raw), encoding='utf-8')
    print('written', target)
