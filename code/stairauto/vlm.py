"""Arm V: a local table-recognition VLM reads the whole page image. Greedy decoding, no repair, no gate."""
import json
import re
import time

from . import config

MODELS = {'trivia': config.CACHE / 'models' / 'TRivia-3B', 'qwen': config.CACHE / 'models' / 'Qwen2.5-VL-3B-Instruct'}
PROMPT = ('You are an AI specialized in recognizing and extracting table from images. Your mission is to '
          'analyze the table image and generate the result in OTSL format using specified tags. Output only '
          'the results without any other words and explanation.')


def run(paths, out_file, log=print, max_pixels=1800 * 28 * 28, prompt=None, model_name='trivia'):
    """Append {path, text, seconds, tokens} per image to out_file (resumable)."""
    import torch
    from PIL import Image
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

    done = load(out_file)
    todo = [p for p in paths if p not in done]
    if not todo:
        return load(out_file)
    processor = AutoProcessor.from_pretrained(MODELS[model_name], max_pixels=max_pixels)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        MODELS[model_name], torch_dtype=torch.bfloat16, attn_implementation='sdpa').to('cuda').eval()
    with open(out_file, 'a', encoding='utf-8') as fh:
        for n, path in enumerate(todo):
            start = time.time()
            messages = [{'role': 'user', 'content': [{'type': 'image'}, {'type': 'text', 'text': prompt or PROMPT}]}]
            text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = processor(text=[text], images=[Image.open(path).convert('RGB')], return_tensors='pt').to('cuda')
            with torch.inference_mode():
                output = model.generate(**inputs, max_new_tokens=2500, do_sample=False)
            new = output[0][inputs['input_ids'].shape[1]:]
            row = {'path': path, 'text': processor.tokenizer.decode(new, skip_special_tokens=False),
                   'seconds': time.time() - start, 'tokens': int(len(new)),
                   'peak_vram_gb': torch.cuda.max_memory_allocated() / 2 ** 30}
            fh.write(json.dumps(row) + '\n')
            fh.flush()
            if n % 20 == 0:
                log(f'  vlm {n + 1}/{len(todo)} {row["seconds"]:.1f}s {row["tokens"]}tok {row["peak_vram_gb"]:.1f}GB')
    return load(out_file)


def load(out_file):
    try:
        with open(out_file, encoding='utf-8') as fh:
            return {r['path']: r for r in map(json.loads, fh)}
    except FileNotFoundError:
        return {}


JSON_PROMPT = ('This image is a weekly class timetable. Rows are weekdays (Mo to Su), columns are time slots whose '
               'times are printed in the header (times from 1:00 onwards are afternoon). Extract every class session '
               'as a JSON array. Each element: {"course": "...", "day": "Mo|Tu|We|Th|Fr|Sa|Su", "start": "H:MM", '
               '"end": "H:MM", "venue": "..."}. "course" is the course name at the top-left of the cell (not the '
               'teacher name), "venue" is the room at the bottom-right of the cell. A class spanning several columns '
               'starts at the first column start time and ends at the last column end time. Output only the JSON array.')
