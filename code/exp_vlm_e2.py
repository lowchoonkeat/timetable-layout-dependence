"""E2, BASELINE: a compact local vision-language model reads the whole page image into JSON events. No layout module,
no repair, no gate. Invalid output = missed events. Not a frozen source. Must run in .venv (torch with CUDA and transformers).

    exp_vlm_e2.py select              development pages only (dev2, dev26, DSU) -> results/freeze_e2.json
    exp_vlm_e2.py final bahria        all clean Bahria pages, with the frozen prompt and image size, once
    exp_vlm_e2.py final tarumt        60 clean TAR UMT 202601 pages drawn with seed 0, once

select: two prompts x two image sizes, 5 clean pages of each development set drawn with seed 0; the configuration
with the highest mean of the three per-set F1 values is frozen. No school name or school-specific hint in a prompt.
final: the same pages are also scored for M0 and M4 of the frozen method from its saved predictions.
"""
import hashlib
import json
import random
import sys
import time
from pathlib import Path

import ab_test
from stairauto import config, experiment, units, vlm, vlm_events

MODEL = 'qwen'
PROMPTS = {
    'detailed': ('This image is a class timetable. Extract every class session shown in it as a JSON array. Each '
                 'element has the keys "course", "day", "start", "end", "venue". "course" is the course code or name '
                 'as printed (not a teacher\'s name), "day" is one of Mo, Tu, We, Th, Fr, Sa, Su, "start" and "end" '
                 'are 24-hour times H:MM taken from the time labels of the table, "venue" is the room. A session that '
                 'spans several time slots is one element, from the start of its first slot to the end of its last '
                 'slot. Output only the JSON array.'),
    'short': ('Read this class timetable. Output only a JSON array, one object per class session: {"course": "...", '
              '"day": "Mo|Tu|We|Th|Fr|Sa|Su", "start": "H:MM", "end": "H:MM", "venue": "..."}.'),
}
SIZES = (1800, 3000)                    # max_pixels in units of 28 x 28
MAX_NEW = 6000
NEED_GB = 9.5                           # free GPU memory required before the model is loaded
PER_SET = 5
FREEZE = config.RESULTS / 'freeze_e2.json'
log = lambda *a: print(*a, flush=True)
_model = None


def load_model():
    global _model
    if _model is None:
        import torch
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
        free, total = torch.cuda.mem_get_info()
        if free < NEED_GB * 2 ** 30:
            raise SystemExit(f'only {free / 2 ** 30:.1f} GB of GPU memory free, {NEED_GB} GB needed; not started')
        # out of memory instead of a silent, very slow spill into system memory
        torch.cuda.set_per_process_memory_fraction((free - 0.3 * 2 ** 30) / total)
        processor = AutoProcessor.from_pretrained(vlm.MODELS[MODEL])
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            vlm.MODELS[MODEL], torch_dtype=torch.bfloat16, attn_implementation='sdpa').to('cuda').eval()
        _model = processor, model
    return _model


def read(paths, prompt, size, out_file):
    """{path: row}; one JSON line per image is appended to out_file (resumable)."""
    done = vlm.load(out_file)
    todo = [p for p in paths if p not in done]
    if not todo:
        return done
    import torch
    from PIL import Image
    processor, model = load_model()
    processor.image_processor.max_pixels = size * 28 * 28
    processor.image_processor.size = {'shortest_edge': processor.image_processor.size['shortest_edge'],
                                      'longest_edge': size * 28 * 28}
    with open(out_file, 'a', encoding='utf-8') as fh:
        for n, path in enumerate(todo):
            start = time.time()
            messages = [{'role': 'user', 'content': [{'type': 'image'}, {'type': 'text', 'text': prompt}]}]
            text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = processor(text=[text], images=[Image.open(path).convert('RGB')], return_tensors='pt').to('cuda')
            torch.cuda.reset_peak_memory_stats()
            with torch.inference_mode():
                output = model.generate(**inputs, max_new_tokens=MAX_NEW, do_sample=False)
            new = output[0][inputs['input_ids'].shape[1]:]
            row = {'path': path, 'text': processor.tokenizer.decode(new, skip_special_tokens=True),
                   'seconds': time.time() - start, 'tokens': int(len(new)),
                   'input_tokens': int(inputs['input_ids'].shape[1]),
                   'peak_vram_gb': torch.cuda.max_memory_allocated() / 2 ** 30}
            fh.write(json.dumps(row) + '\n')
            fh.flush()
            if n % 10 == 0:
                log(f'  vlm {n + 1}/{len(todo)} {row["seconds"]:.1f}s in={row["input_tokens"]} out={row["tokens"]} '
                    f'{row["peak_vram_gb"]:.1f}GB')
    return vlm.load(out_file)


def events_of(text):
    events = vlm_events.from_json(text)
    for e in events:
        e['eligible'] = True
    return events


def score(pred, tr, unit):
    table, _ = experiment.table_for(pred, tr, None, unit, ('clean',))
    return table['all']


def dev_pages():
    """{set: (keys, paths, truth, unit)} of the development pages; nothing else is listed."""
    from stairauto import data7, r2data, realpages, ref_dsu_generic
    data = data7.Data7(log)
    out = {}
    rng = random.Random(0)

    items = [i for n in ('dev', 'T1') for i in realpages.render(data.pages(n), n, r2data.TAG) if i[2] == 'clean']
    picked = rng.sample(sorted(items), PER_SET)
    out['dev2'] = picked, data.truth([i[0] for i in picked]), lambda p: data.group[p]

    dev26 = set(data.dev26)
    items = [i for i in data7.c26_items(('clean',)) if i[0] in dev26]
    picked = rng.sample(sorted(items), PER_SET)
    out['dev26'] = picked, data.truth([i[0] for i in picked]), lambda p: data.group[p]

    run = json.loads((config.RESULTS / 'results_EXT_smoke_i8_dsu.json').read_text(encoding='utf-8'))
    parsed = ref_dsu_generic.parse(run['pdfs'])
    images = config.CACHE / 'ext_i8' / 'smoke_i8_dsu' / 'images'
    items = [(p, 0, 'clean', str(images / f'{p:03d}_0_clean.png')) for p in sorted(parsed) if parsed[p]['events']]
    picked = rng.sample(items, PER_SET)
    out['dsu'] = picked, truth_of(parsed, [i[0] for i in picked]), lambda p: parsed[p]['group']
    return out


def truth_of(parsed, pages):
    return {f'{p}/0': [{f: e[f] for f in config.FIELDS} for e in parsed[p]['events']] for p in pages}


def code_hash():
    return {n: hashlib.sha256((config.ROOT / n).read_bytes()).hexdigest()
            for n in ('exp_vlm_e2.py', 'stairauto/vlm.py', 'stairauto/vlm_events.py')}


def select():
    if FREEZE.exists():
        raise SystemExit(f'{FREEZE} exists')
    sets = dev_pages()
    work = config.CACHE / 'e2'
    work.mkdir(parents=True, exist_ok=True)
    table = {}
    for name, prompt in PROMPTS.items():
        for size in SIZES:
            per = {}
            for s, (items, tr, unit) in sets.items():
                # out of memory stops the run (resumable); no size is dropped because the GPU is shared
                out = read([i[3] for i in items], prompt, size, work / f'dev_{name}_{size}.jsonl')
                pred = {i[:3]: events_of(out[i[3]]['text']) for i in items}
                r = score(pred, tr, unit)
                per[s] = {'F1': r['F1'], 'TP': r['TP'], 'FP': r['FP'], 'FN': r['FN']}
            mean = sum(x['F1'] for x in per.values()) / len(per)
            table[f'{name}/{size}'] = {'mean_F1': mean, 'sets': per}
            log(name, size, f'mean F1 {100 * mean:.2f}', {s: round(100 * x['F1'], 2) for s, x in per.items()})
    best = max(table, key=lambda k: table[k]['mean_F1'])
    name, size = best.split('/')
    frozen = {'model': vlm.MODELS[MODEL].name, 'prompt_name': name, 'prompt': PROMPTS[name], 'max_pixels': int(size),
              'max_new_tokens': MAX_NEW, 'dev_table': table, 'sha256': code_hash(),
              'dev_pages': {s: [i[0] for i in v[0]] for s, v in sets.items()},
              'frozen_at': time.strftime('%Y-%m-%d %H:%M:%S')}
    FREEZE.write_text(json.dumps(frozen, indent=1), encoding='utf-8')
    log('frozen', best, hashlib.sha256(FREEZE.read_bytes()).hexdigest())


def final(school):
    out_file = config.RESULTS / f'results_EXT_e2_{school}.json'
    if out_file.exists():
        raise SystemExit(f'{out_file} exists; results are never overwritten')
    frozen = json.loads(FREEZE.read_text(encoding='utf-8'))
    if frozen['sha256'] != code_hash():
        raise SystemExit('the E2 code differs from the frozen one')
    source = {'bahria': 'bahria2026_i8', 'tarumt': 'tarumt202601_i8'}[school]
    run = json.loads((config.RESULTS / f'results_EXT_{source}.json').read_text(encoding='utf-8'))
    images = config.CACHE / 'ext_i8' / source / 'images'
    pages = sorted(int(p.name.split('_')[0]) for p in images.glob('*_0_clean.png'))
    if school == 'tarumt':
        pages = sorted(random.Random(0).sample(pages, 60))
    paths = {p: str(images / f'{p:03d}_0_clean.png') for p in pages}
    work = config.CACHE / 'e2'
    work.mkdir(parents=True, exist_ok=True)
    start = time.time()
    out = read(list(paths.values()), frozen['prompt'], frozen['max_pixels'], work / f'final_{school}.jsonl')
    preds = {'VLM': {(p, 0, 'clean'): events_of(out[paths[p]]['text']) for p in pages}}

    # ---- evaluation side from here on; every output is already on disk ----
    import run_ext_new
    from stairauto import ref_bahria, ref_tarumt
    saved = run_ext_new.load_preds(config.CACHE / 'ext_i8' / source / 'preds_normal.json')
    for arm in ('M0', 'M4'):
        preds[arm] = {(p, 0, 'clean'): saved[arm][p, 0, 'clean'] for p in pages}
    parsed = {'bahria': ref_bahria, 'tarumt': ref_tarumt}[school].parse(run['pdfs'])
    tr = truth_of(parsed, pages)
    unit = lambda p: parsed[p]['group']
    arms = {a: experiment.table_for(preds[a], tr, None, unit, ('clean',))[0]['all'] for a in preds}
    counts = units.timetable_counts(preds, tr, unit, ('clean',))
    rows = [out[paths[p]] for p in pages]
    result = {'school': school, 'frozen': frozen, 'pages': pages, 'arms': arms, 'timetables': counts,
              'bootstrap': {f'{a}-VLM F1': ab_test.difference(counts[a], counts['VLM']) for a in ('M0', 'M4')},
              'output': {'pages': len(rows), 'no_event_pages': sum(not preds['VLM'][p, 0, 'clean'] for p in pages),
                         'truncated_pages': sum(r['tokens'] >= MAX_NEW for r in rows),
                         'mean_seconds': sum(r['seconds'] for r in rows) / len(rows),
                         'peak_vram_gb': max(r['peak_vram_gb'] for r in rows), 'wall_seconds': time.time() - start}}
    out_file.write_text(json.dumps(result, indent=1), encoding='utf-8')
    pct = lambda x: '-' if x is None else f'{100 * x:.2f}'
    for a, r in arms.items():
        log(a, f"F1={pct(r['F1'])} cov={pct(r['coverage'])} risk={pct(r['selective_risk'])} "
               f"field={ {f: pct(v) for f, v in r.get('field_accuracy', {}).items()} }")
    for k, v in result['bootstrap'].items():
        log(k, pct(v['diff']), pct(v['low']), pct(v['high']))
    log(result['output'])
    log('written', out_file)


if __name__ == '__main__':
    if sys.argv[1:] == ['select']:
        select()
    elif len(sys.argv) == 3 and sys.argv[1] == 'final':
        final(sys.argv[2])
    else:
        raise SystemExit(__doc__)
