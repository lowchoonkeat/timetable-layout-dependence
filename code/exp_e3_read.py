"""E3, reading side: run one local vision-language model over a list of page images and keep its raw output.
Not a frozen source. Runs in an environment with torch (CUDA) and transformers.

    exp_e3_read.py pages                  write the development page list (needs the project environment)
    exp_e3_read.py trivia SIZE LIST       TRivia-3B, OTSL prompt, max_pixels = SIZE x 28 x 28
    exp_e3_read.py qwen PROMPT SIZE LIST  Qwen3.5-9B 4-bit (.venv-e3), PROMPT of E2, max_pixels = SIZE x 32 x 32

LIST is a JSON file with {set name: [image paths]} (or a flat list). Output: cache/e3/<model>_<size>_<list>.jsonl,
resumable. The GPU is shared: nothing is loaded unless enough memory is free, and running out of memory stops the
run (exit code 3) instead of spilling into system memory.
"""
import json
import os
import random
import sys
import time
from pathlib import Path

# local model files only, and no code from the Hub: transformers would otherwise fetch and run "kernels" packages
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['USE_HUB_KERNELS'] = '0'

from stairauto import config, vlm

WORK = config.CACHE / 'e3'
QWEN35 = config.CACHE / 'models' / 'Qwen3.5-9B'
PER_SET = 8
MAX_NEW = 6000
NEED_GB = 9.5
log = lambda *a: print(*a, flush=True)


def dev_pages():
    """({set: [(inst, page, 'clean', path)]}, {set: truth}): PER_SET clean pages of each development set, seed 0."""
    from stairauto import data8, r2data, realpages, ref_dsu_generic
    data = data8.Data8(log)
    rng = random.Random(0)
    out = {}
    items = [i for n in ('dev', 'T1') for i in realpages.render(data.pages(n), n, r2data.TAG) if i[2] == 'clean']
    out['dev2'] = rng.sample(sorted(items), PER_SET)
    dev26 = set(data.dev26)
    out['dev26'] = rng.sample(sorted(i for i in data8.data7.c26_items(('clean',)) if i[0] in dev26), PER_SET)
    devT = set(data.devT)
    pool = [i for s in data8.SESSIONS for i in data8.t_items(s, ('clean',)) if i[0] in devT and data.parsed[i[0]][0]]
    out['devT'] = rng.sample(sorted(pool), PER_SET)
    run = json.loads((config.RESULTS / 'results_EXT_smoke_i8_dsu.json').read_text(encoding='utf-8'))
    parsed = ref_dsu_generic.parse(run['pdfs'])
    images = config.CACHE / 'ext_i8' / 'smoke_i8_dsu' / 'images'
    items = [(p, 0, 'clean', str(images / f'{p:03d}_0_clean.png')) for p in sorted(parsed) if parsed[p]['events']]
    out['dsu'] = rng.sample(items, min(PER_SET, len(items)))
    truth = data.truth([i[0] for s in ('dev2', 'dev26', 'devT') for i in out[s]])
    truth.update({f'{i[0]}/0': [{f: e[f] for f in config.FIELDS} for e in parsed[i[0]]['events']] for i in out['dsu']})
    for items in out.values():
        for i in items:
            assert Path(i[3]).exists(), i[3]
    return out, {s: {f'{i[0]}/0': truth[f'{i[0]}/0'] for i in items} for s, items in out.items()}


def write_pages():
    target = WORK / 'dev.json'
    if target.exists():
        raise SystemExit(f'{target} exists')
    out, truth = dev_pages()
    WORK.mkdir(parents=True, exist_ok=True)
    (WORK / 'dev_truth.json').write_text(json.dumps({'items': out, 'truth': truth}, indent=1), encoding='utf-8')
    target.write_text(json.dumps({s: [i[3] for i in v] for s, v in out.items()}, indent=1), encoding='utf-8')
    log('written', target, {s: len(v) for s, v in out.items()})


def paths_of(list_file):
    data = json.loads(Path(list_file).read_text(encoding='utf-8'))
    return [p for v in data.values() for p in v] if isinstance(data, dict) else data


def generate(paths, out_file, model_dir, model_class, prompt, size, quant=None, skip_special=True, patch=28,
             template=None):
    done = vlm.load(out_file)
    todo = [p for p in paths if p not in done]
    log(f'{len(todo)} of {len(paths)} images to read -> {out_file}')
    if not todo:
        return
    import torch
    import transformers
    from PIL import Image
    free, total = torch.cuda.mem_get_info()
    if free < NEED_GB * 2 ** 30:
        log(f'only {free / 2 ** 30:.1f} GB of GPU memory free, {NEED_GB} GB needed; not started')
        raise SystemExit(3)
    torch.cuda.set_per_process_memory_fraction((free - 0.3 * 2 ** 30) / total)
    processor = transformers.AutoProcessor.from_pretrained(model_dir, trust_remote_code=False)
    ip = processor.image_processor
    if hasattr(ip, 'max_pixels'):
        ip.max_pixels = size * patch * patch
    if getattr(ip, 'size', None) and 'longest_edge' in ip.size:
        ip.size = {'shortest_edge': ip.size['shortest_edge'], 'longest_edge': size * patch * patch}
    extra = {'quantization_config': quant} if quant is not None else {}
    try:
        model = getattr(transformers, model_class).from_pretrained(
            model_dir, torch_dtype=torch.bfloat16, attn_implementation='sdpa', trust_remote_code=False,
            device_map={'': 0}, use_kernels=False, **extra).eval()
        with open(out_file, 'a', encoding='utf-8') as fh:
            for n, path in enumerate(todo):
                start = time.time()
                messages = [{'role': 'user', 'content': [{'type': 'image'}, {'type': 'text', 'text': prompt}]}]
                text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                                     **(template or {}))
                inputs = processor(text=[text], images=[Image.open(path).convert('RGB')], return_tensors='pt').to('cuda')
                torch.cuda.reset_peak_memory_stats()
                with torch.inference_mode():
                    output = model.generate(**inputs, max_new_tokens=MAX_NEW, do_sample=False)
                new = output[0][inputs['input_ids'].shape[1]:]
                row = {'path': path, 'text': processor.tokenizer.decode(new, skip_special_tokens=skip_special),
                       'seconds': time.time() - start, 'tokens': int(len(new)),
                       'input_tokens': int(inputs['input_ids'].shape[1]),
                       'peak_vram_gb': torch.cuda.max_memory_allocated() / 2 ** 30}
                fh.write(json.dumps(row) + '\n')
                fh.flush()
                if n % 10 == 0:
                    log(f'  {n + 1}/{len(todo)} {row["seconds"]:.1f}s in={row["input_tokens"]} out={row["tokens"]} '
                        f'{row["peak_vram_gb"]:.1f}GB')
    except RuntimeError as e:
        if 'out of memory' not in str(e).lower():
            raise
        log('out of memory:', str(e)[:200])
        raise SystemExit(3)


if __name__ == '__main__':
    if sys.argv[1] == 'pages':
        write_pages()
    elif sys.argv[1] == 'trivia':
        size, list_file = int(sys.argv[2]), sys.argv[3]
        WORK.mkdir(parents=True, exist_ok=True)
        # OTSL tags are special tokens, so they are kept
        generate(paths_of(list_file), WORK / f'trivia_{size}_{Path(list_file).stem}.jsonl', vlm.MODELS['trivia'],
                 'Qwen2_5_VLForConditionalGeneration', vlm.PROMPT, size, skip_special=False)
    elif sys.argv[1] == 'qwen':
        import torch
        import transformers
        import exp_vlm_e2                     # the two generic whole-page JSON prompts of E2, unchanged
        name, size, list_file = sys.argv[2], int(sys.argv[3]), sys.argv[4]
        WORK.mkdir(parents=True, exist_ok=True)
        quant = transformers.BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4',
                                                bnb_4bit_compute_dtype=torch.bfloat16)
        generate(paths_of(list_file), WORK / f'qwen35_{name}_{size}_{Path(list_file).stem}.jsonl', QWEN35,
                 'Qwen3_5ForConditionalGeneration', exp_vlm_e2.PROMPTS[name], size, quant=quant, patch=32,
                 template={'enable_thinking': False})
    else:
        raise SystemExit(__doc__)
