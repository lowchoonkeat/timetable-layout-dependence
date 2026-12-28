"""Round 10, method S: the freeze and the one-time confirmatory test (results/rounds.md, "Round 10").

    exp_s_final.py devices            (.venv)     development only: CPU readings against cached GPU readings
    exp_s_final.py devcheck           (.venv)     development only: the arms of this script reproduce results/dev_s.json
    exp_s_final.py freeze             (.venv)     results/freeze_s.json
    exp_s_final.py prepare NAME       (.venv)     excelsior | tcd | laikipia | dryrun: render, observe (CPU; --gpu needs .venv-gpu)
    exp_s_final.py read NAME          (.venv-e3)  Qwen3.5-9B, frozen setting; waits for free GPU memory
    exp_s_final.py predict NAME       (.venv)     every arm to disk; no reference is imported
    exp_s_final.py score              (.venv)     all three schools -> results/results_S.json
    exp_s_final.py score dryrun       (.venv)     the dry run -> cache only
    exp_s_final.py run-all [--gpu]    (.venv)     prepare x3, read x3, predict x3, score; resumable, logged

Every subcommand except devices, devcheck and the dryrun ones refuses to run unless results/freeze_s.json exists and
every hash in it still holds. Nothing is overwritten. Set STAIR_AUTO_CACHE first.
"""
import json
import os
import re
import shutil
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import exp_h
import exp_h_final
from stairauto import config

WORK = config.CACHE / 's10' / 'final'
FREEZE = config.RESULTS / 'freeze_s.json'
PREDS = config.RESULTS / 'preds_s'
OUT = config.RESULTS / 'results_S.json'
DEVICES = config.RESULTS / 'dev_s_devices.json'
DEVCHECK = config.RESULTS / 'dev_s_devcheck.json'
SCHOOLS = ('excelsior', 'tcd', 'laikipia')             # fixed order, also for the bootstrap draws
NAMES = (*SCHOOLS, 'dryrun')
SENSITIVITY_WITHOUT = 'excelsior'
CONFIG_NUMBER = 3
H_NAME = 'signature/0.6/0.3/any'
ARMS = ('M0', 'M2b', 'M4', 'H', 'S', 'S_without_repair', 'M4_repair', 'qwen', 'M0_no_adapter', 'M4_no_adapter')
EXTRA_ARMS = ('qwen_no_empty_room', 'best_of_M4_H')
PAIRS = (('S', 'M4'), ('S', 'H'), ('S', 'qwen'), ('S', 'M0'), ('M4', 'M4_no_adapter'))
RESAMPLES, SEED = 10000, 0
P1_LIMIT = -0.05                                       # both lower limits of S-M4 and S-H above -5 points
BOOTSTRAP_DEFINITION = (
    'F1 per school = pooled TP, FP, FN over all pages of the school. Per school: paired bootstrap over the units of '
    'reference.json (unit ids sorted), difference of pooled F1, 95% percentile interval, 10000 resamples, seed 0. '
    'Pooled: mean over schools of the F1 differences; in each resample the units are drawn inside each school, one '
    'generator (numpy default_rng(0)) serving the schools in the order excelsior, tcd, laikipia (the sensitivity '
    'without Excelsior starts a new generator).')
HYPOTHESES = {'P1': 'lower limits of pooled S-M4 and of pooled S-H both above -0.05 (F1 as a fraction)',
              'P2': 'lower limit of pooled S-M4 above 0', 'read_on': list(SCHOOLS),
              'sensitivity': f'the same without {SENSITIVITY_WITHOUT}', 'words': ['supported', 'not supported']}
CPU_WORKERS, CPU_THREADS = 3, 3
NEED_MIB, WAIT_SECONDS = 10000, 60
pct = lambda x: '-' if x is None else f'{100 * x:.2f}'


def scrub(text):
    """Project paths relative, so that no account name appears in a log."""
    for root in (str(config.ROOT.parent), str(config.ROOT.parent).replace('\\', '/'),
                 str(config.ROOT.parent).replace('\\', '\\\\')):
        text = text.replace(root, '.')
    return re.sub(r'([A-Za-z]:[\\/]+Users[\\/]+)[^\\/\s"\']+', r'\1user', text)


def log(*a):
    print(scrub(' '.join(str(x) for x in a)), flush=True)


sha256 = exp_h_final.sha256


def rel(path):
    return os.path.relpath(path, config.ROOT).replace('\\', '/')


def write_new(path, text):
    """Write a file that must not exist yet (complete or not at all)."""
    if path.exists():
        raise SystemExit(f'{rel(path)} exists; nothing is overwritten')
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f'.tmp{os.getpid()}')
    tmp.write_text(text, encoding='utf-8')
    os.rename(tmp, path)                               # refuses an existing target on Windows


# ---------------------------------------------------------------- freeze

def folder_of(school):
    return config.ROOT.parent / f'external-r10-{school}'


def source_files():
    return sorted([*config.ROOT.glob('*.py'), *(config.ROOT / 'stairauto').glob('*.py'), config.ROOT / 'ocr_win.ps1'])


def page_list(path):
    """[{id, file, page}] and {id: unit} of a reference.json; events are dropped while the file is parsed."""
    data = json.loads(Path(path).read_text(encoding='utf-8'),
                      object_hook=lambda d: {k: v for k, v in d.items() if k not in ('events', 'excluded')})
    pages = [{'id': int(i), 'file': p['file'], 'page': p['page']} for i, p in data['pages'].items()]
    return sorted(pages, key=lambda p: p['id']), {str(i): u for i, u in data['unit'].items()}


def ruled_hashes():
    """{path relative to the project: sha256} as the supervising session wrote them into rounds.md."""
    text = (config.RESULTS / 'rounds.md').read_text(encoding='utf-8')
    return {m[2]: m[1] for m in re.finditer(r'^([0-9a-f]{64}) \*(\S*(?:external-r10-|ref_r10_)\S+)\s*$', text, re.M)}


def freeze():
    if FREEZE.exists():
        raise SystemExit(f'{rel(FREEZE)} exists')
    import exp_e3_read
    import exp_s
    import exp_vlm_e2
    from stairauto import gpu_rec
    exp_h.check_frozen()
    round9 = json.loads(exp_h_final.FREEZE.read_text(encoding='utf-8'))
    changed = [n for n, h in round9['sha256'].items() if sha256(config.ROOT / n) != h]
    if changed:
        raise SystemExit(f'round-9 frozen sources changed: {changed}')
    ruled = ruled_hashes()
    assert len([k for k in ruled if k.endswith('reference.json')]) == len(SCHOOLS), 'hashes in rounds.md not found'
    wrong = [n for n, h in ruled.items() if sha256(config.ROOT.parent / n) != h]
    if wrong:
        raise SystemExit(f'files differ from the hashes ruled in rounds.md: {wrong}')
    log('hashing the model files')
    qwen = exp_h_final.qwen_identity()
    if qwen['sha256'] != round9['qwen']['sha256'] or qwen['revision'] != round9['qwen']['revision']:
        raise SystemExit('the Qwen files differ from the ones of freeze_h')
    setting = {'model': 'Qwen3.5-9B', 'load': '4-bit nf4, bfloat16', 'prompt_name': 'short',
               'prompt': exp_vlm_e2.PROMPTS['short'], 'size': 2000, 'patch': 32,
               'max_new_tokens': exp_e3_read.MAX_NEW, 'enable_thinking': False}
    assert all(round9['qwen'][k] == v for k, v in setting.items()), 'the Qwen setting differs from freeze_h'
    assert exp_s.H_NAME == H_NAME and round9['config_name'] == H_NAME and round9['config'] == exp_h.CONFIGS[H_NAME]
    tests = {}
    for s in SCHOOLS:
        folder = folder_of(s)
        pages, unit = page_list(folder / 'reference.json')
        assert set(unit) == {str(p['id']) for p in pages}
        pdfs = sorted(folder.glob('*.pdf'))
        assert {p['file'] for p in pages} <= {f.name for f in pdfs}
        tests[s] = {'reference_sha256': sha256(folder / 'reference.json'),
                    'pdf_sha256': {f.name: sha256(f) for f in pdfs}, 'pages': pages, 'units': len(set(unit.values()))}
        log(s, 'pages', len(pages), 'units', tests[s]['units'], 'pdfs', len(pdfs))
    frozen = {
        'frozen_at': time.strftime('%Y-%m-%d %H:%M:%S'), 'method': 'S',
        'configuration_number': CONFIG_NUMBER, 'configuration': exp_s.CONFIGS[CONFIG_NUMBER], 'repair': True,
        'adapter': True, 'H_config_name': H_NAME, 'H_config': exp_h.CONFIGS[H_NAME],
        'observation': {'default_device': 'cpu', 'cpu_workers': CPU_WORKERS, 'cpu_threads': CPU_THREADS,
                        'dpi': config.REAL_DPI, 'batch': 'the clean pages of one school, for every arm'},
        'arms': [*ARMS, *EXTRA_ARMS],
        'sources_sha256': {rel(f): sha256(f) for f in source_files()},
        'recognisers_sha256': {rel(p): sha256(p) for pair in gpu_rec.model_paths().values() for p in pair if p},
        'freeze_i8_sha256': sha256(config.RESULTS / 'freeze_i8.json'),
        'freeze_h_sha256': sha256(exp_h_final.FREEZE),
        'dev_sha256': {rel(p): sha256(p) for p in (config.RESULTS / 'dev_s.json', DEVICES, DEVCHECK) if p.exists()},
        'qwen': {**setting, 'revision': qwen['revision'], 'sha256': qwen['sha256']},
        'bootstrap': {'resamples': RESAMPLES, 'seed': SEED, 'definition': BOOTSTRAP_DEFINITION},
        'hypotheses': HYPOTHESES, 'tests': tests}
    write_new(FREEZE, json.dumps(frozen, indent=1))
    log('frozen', sha256(FREEZE))


_checked = None


def check():
    """The freeze with every hash holding, or SystemExit."""
    global _checked
    if _checked is not None:
        return _checked
    if not FREEZE.exists():
        raise SystemExit(f'{rel(FREEZE)} does not exist: freeze first')
    f = json.loads(FREEZE.read_text(encoding='utf-8'))
    t0 = time.time()
    log('verifying the freeze')
    want = {config.ROOT / n: h for n, h in {**f['sources_sha256'], **f['recognisers_sha256'], **f['dev_sha256']}.items()}
    want[config.RESULTS / 'freeze_i8.json'] = f['freeze_i8_sha256']
    want[config.RESULTS / 'freeze_h.json'] = f['freeze_h_sha256']
    for s, t in f['tests'].items():
        want[folder_of(s) / 'reference.json'] = t['reference_sha256']
        want.update({folder_of(s) / n: h for n, h in t['pdf_sha256'].items()})
    model = config.CACHE / 'models' / 'Qwen3.5-9B'
    want.update({model / n: h for n, h in f['qwen']['sha256'].items()})
    changed = [rel(p) for p, h in want.items() if not p.exists() or sha256(p) != h]
    if changed:
        raise SystemExit(f'the files differ from the frozen ones: {changed}')
    log(f'freeze holds ({len(want)} files, {time.time() - t0:.0f}s)', sha256(FREEZE))
    _checked = f
    return f


def guard(name):
    if name not in NAMES:
        raise SystemExit(f'unknown name {name!r}; one of {NAMES}')
    return None if name == 'dryrun' else check()


# ---------------------------------------------------------------- observations

def dsu_pdfs():
    run = json.loads((config.RESULTS / 'results_EXT_smoke_i8_dsu.json').read_text(encoding='utf-8'))
    return run['pdfs']


def pages_of(name):
    """[{id, pdf path, page}] in the fixed order."""
    if name != 'dryrun':
        folder = folder_of(name)
        return [{'id': p['id'], 'pdf': folder / p['file'], 'page': p['page']} for p in check()['tests'][name]['pages']]
    import pymupdf
    out, pid = [], 0
    for pdf in dsu_pdfs():
        with pymupdf.open(pdf) as doc:
            for n in range(len(doc)):
                out.append({'id': pid, 'pdf': pdf, 'page': n})
                pid += 1
    return [p for p in out if p['id'] in exp_h_final.DRY_PAGES]


def render(pages, folder):
    """The clean images exactly as run_ext_new.render makes them."""
    import pymupdf
    from PIL import Image
    from stairauto import gen
    folder.mkdir(parents=True, exist_ok=True)
    paths, docs = {}, {}
    for p in pages:
        path = folder / f"{p['id']:03d}_0_clean.png"
        if not path.exists():
            doc = docs.setdefault(str(p['pdf']), pymupdf.open(p['pdf']))
            pix = doc[p['page']].get_pixmap(dpi=config.REAL_DPI)
            tmp = folder / f"tmp_{p['id']:03d}.png"
            gen.degrade(Image.frombytes('RGB', (pix.width, pix.height), pix.samples), 'clean', tmp)
            os.replace(tmp, path)
        paths[p['id']] = str(path)
    for doc in docs.values():
        doc.close()
    return paths


@contextmanager
def no_reading_cache():
    """obs_i8.prepare would return a stored (GPU) reading of an identical image; a CPU reading must be a CPU one."""
    from stairauto import obs_i8, wide_input
    empty = SimpleNamespace(CACHE=config.CACHE / 's10' / 'no_byimage', WIN_VIEWS=config.WIN_VIEWS)
    with wide_input._swap(obs_i8, 'config', empty):
        yield


def _init_worker(threads):
    import cv2
    from stairauto import wide_input
    cv2.setNumThreads(threads)
    wide_input._cpu_sessions(threads)


def read_cpu(path):
    """-> (observation without the adapter, observation with it), CPU recognisers."""
    from stairauto import wide_input
    with no_reading_cache():
        plain = {**wide_input.read_pages([path], cpu=True)[0], 'path': path}
        wide = wide_input.adapt([plain], cpu=True)[0]
    return plain, wide


def _cpu_page(job):
    pid, path, target = job
    plain, wide = read_cpu(path)
    meta = {'inst': pid, 'page': 0, 'condition': 'clean', 'path': path}
    plain_row = {**plain, **meta}
    wide_row = plain_row if wide is plain else {**wide, **meta}
    write_new(Path(target), json.dumps({'plain': plain_row, 'wide': None if wide is plain else wide_row}))
    return pid


def observe_cpu(paths, folder):
    """{id: image} -> (plain, wide) in id order; one file per page, resumable."""
    per = folder / 'pages'
    per.mkdir(parents=True, exist_ok=True)
    jobs = [(i, p, str(per / f'{i:03d}.json')) for i, p in sorted(paths.items()) if not (per / f'{i:03d}.json').exists()]
    log(f'{len(jobs)} of {len(paths)} pages to read on the CPU')
    if jobs:
        t0 = time.time()
        with ProcessPoolExecutor(CPU_WORKERS, initializer=_init_worker, initargs=(CPU_THREADS,)) as pool:
            for n, pid in enumerate(pool.map(_cpu_page, jobs), 1):
                log(f'  page {pid} ({n}/{len(jobs)}) [{time.time() - t0:.0f}s]')
    rows = [json.loads((per / f'{i:03d}.json').read_text(encoding='utf-8')) for i in sorted(paths)]
    assert [r['plain']['path'] for r in rows] == [paths[i] for i in sorted(paths)], 'pages were read from other images'
    return [r['plain'] for r in rows], [r['wide'] or r['plain'] for r in rows]


def prepare(name, gpu=False):
    guard(name)
    folder = WORK / name
    if (folder / 'raw_wide.json').exists():
        raise SystemExit(f'{rel(folder / "raw_wide.json")} exists')
    t0 = time.time()
    paths = render(pages_of(name), folder / 'images')
    if gpu:
        from stairauto import obs_i8, wide_input
        items = [(i, 0, 'clean', p) for i, p in sorted(paths.items())]
        plain = obs_i8.observe(items, f'final_{name}', 's10_final', log)
        wide = wide_input.adapt(plain, cpu=False)
    else:
        plain, wide = observe_cpu(paths, folder)
    info = {'name': name, 'device': 'gpu' if gpu else 'cpu', 'pages': len(plain),
            'pages_without_grid': sum(not o['layout_ok'] for o in wide),
            'pages_without_grid_no_adapter': sum(not o['layout_ok'] for o in plain),
            'pages_changed_by_adapter': {str(o['inst']): o['adapted'] for o in wide if 'adapted' in o},
            'seconds': time.time() - t0}
    if not (folder / 'raw_plain.json').exists():
        write_new(folder / 'raw_plain.json', json.dumps(plain))
    if not (folder / 'prepare.json').exists():
        write_new(folder / 'prepare.json', json.dumps(info, indent=1))
    write_new(folder / 'raw_wide.json', json.dumps(wide))
    log(name, info)


# ---------------------------------------------------------------- the model reading

def rows_file(name):
    return WORK / name / 'qwen35_short_2000.jsonl'


def image_paths(name):
    raw = json.loads((WORK / name / 'raw_wide.json').read_text(encoding='utf-8'))
    return {o['inst']: o['path'] for o in raw}


def saved_dry_rows():
    """The dry run uses the saved round-9 dry-run output, and only for byte-identical page images."""
    old = WORK.parents[1] / 'h_final' / 'dryrun'
    rows = {exp_h.here(r['path']): r for r in map(json.loads, open(old / 'qwen35_short_2000.jsonl', encoding='utf-8'))}
    out, differ = [], []
    for i, path in sorted(image_paths('dryrun').items()):
        source = str(old / 'images' / f'{i:03d}_0_clean.png')
        if source in rows and Path(source).read_bytes() == Path(path).read_bytes():
            out.append({**rows[source], 'path': path, 'reused_from_round9': True})
        else:
            differ.append(i)
    if differ:
        raise SystemExit(f'pages {differ}: image not byte-identical to the round-9 one; no saved output is used')
    write_new(rows_file('dryrun'), ''.join(json.dumps(r) + '\n' for r in out))
    log('dryrun: all', len(out), 'page images byte-identical to round 9; saved Qwen output reused, the GPU is not used')


def free_mib():
    out = subprocess.run(['nvidia-smi', '--query-gpu=memory.free', '--format=csv,noheader,nounits', '-i', '0'],
                         capture_output=True, text=True, check=True).stdout
    return int(out.split()[0])


def wait_for_gpu():
    last = None
    while True:
        free = free_mib()
        enough = free >= NEED_MIB
        if enough != last:
            log(time.strftime('%m-%d %H:%M:%S'), f'GPU memory free {free} MiB;',
                'enough, loading' if enough else f'waiting for {NEED_MIB} MiB (checked every {WAIT_SECONDS} s)')
            last = enough
        if enough:
            return
        time.sleep(WAIT_SECONDS)


def missing_rows(name):
    from stairauto import vlm
    done = vlm.load(rows_file(name))
    return [p for _, p in sorted(image_paths(name).items()) if p not in done]


def read(name):
    guard(name)
    if not (WORK / name / 'raw_wide.json').exists():
        raise SystemExit(f'prepare {name} first')
    if not missing_rows(name):
        raise SystemExit(f'{rel(rows_file(name))} is complete')
    if name == 'dryrun':
        return saved_dry_rows()
    while todo := missing_rows(name):
        log(name, len(todo), 'pages left to read')
        wait_for_gpu()
        code = subprocess.run([sys.executable, str(config.ROOT / 'exp_s_final.py'), 'read-once', name]).returncode
        if code == 3:                                  # out of memory: the process has ended, the memory is free
            log(time.strftime('%m-%d %H:%M:%S'), 'not enough GPU memory; released, waiting again')
            time.sleep(WAIT_SECONDS)
        elif code:
            raise SystemExit(f'reading failed with exit code {code}')
    log(name, 'all pages read')


def read_once(name):
    """One attempt in its own process, so that leaving it releases the GPU."""
    guard(name)
    try:
        import torch
        import transformers
        import exp_e3_read
        import exp_vlm_e2
        quant = transformers.BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4',
                                                bnb_4bit_compute_dtype=torch.bfloat16)
        exp_e3_read.generate([p for _, p in sorted(image_paths(name).items())], rows_file(name), exp_e3_read.QWEN35,
                             'Qwen3_5ForConditionalGeneration', exp_vlm_e2.PROMPTS['short'], 2000, quant=quant,
                             patch=32, template={'enable_thinking': False})
    except RuntimeError as e:
        if 'out of memory' not in str(e).lower():
            raise
        log('out of memory:', str(e)[:200])
        raise SystemExit(3)


# ---------------------------------------------------------------- arms (no reference anywhere in this section)

def arms_of(frozen, wide, plain, vlm, qwen):
    """Raw observations of one batch -> ({arm: {key: events}}, decisions, info). frozen: exp_h_final.setup()."""
    import exp_s
    import run_ext_i8 as ext
    from stairauto import select_s
    keys = [(o['inst'], o['page'], o['condition']) for o in wide]
    fill = lambda pred: {k: (pred or {}).get(k, []) for k in keys}
    h_config, cfg = exp_h.CONFIGS[H_NAME], exp_s.CONFIGS[CONFIG_NUMBER]
    preds, info = {}, {}

    m_info, m = ext.predict(frozen, wide)
    for a in ('M0', 'M2b', 'M4'):
        preds[a] = fill(m[a] if m else None)
    p_info, p = ext.predict(frozen, plain)
    for a in ('M0', 'M4'):
        preds[a + '_no_adapter'] = fill(p[a] if p else None)
    preds['H'] = fill(exp_h.predict_h(frozen, wide, vlm, h_config)[0])

    records, props, where, _ = select_s.proposals(wide, vlm, frozen['margin'], h_config)
    best, source, decisions = select_s.select(records, props, where, cfg)
    m4_source = ['M4' if x is not None else None for x in props['M4']]

    def run_on(best_, source_, repair):
        result = exp_s.run_roles(frozen, wide, records, best_, repair)
        counted = {k: result[k] for k in ('teachers', 'removed_by_repair')} if result else {}
        return fill(exp_s.assemble({'raw': wide}, records, source_, result)), counted

    preds['S'], info['S_repair'] = run_on(best, source, True)
    preds['S_without_repair'], _ = run_on(best, source, False)
    preds['M4_repair'], info['M4_repair'] = run_on(props['M4'], m4_source, True)
    preds['qwen'] = fill(qwen)
    # code check: the pipeline's roles without repair must be the arm M4 itself
    strip = lambda pred: {k: sorted(json.dumps({f: e[f] for f in (*config.FIELDS, 'eligible')}) for e in v)
                          for k, v in pred.items()}
    info['M4_rebuilt_equals_M4'] = strip(run_on(props['M4'], m4_source, False)[0]) == strip(preds['M4'])
    info.update(M4_withheld=m_info['withheld'], M4_margin=m_info.get('margin'),
                M4_no_adapter_withheld=p_info['withheld'], cells=len(records),
                cells_by_source={str(s): sum(x == s for x in source) for s in ('M4', 'H', None)})
    return preds, decisions, info


def model_output(name, ids):
    """-> ({(inst, page): events for the roles}, {key: whole-page events}, rows)."""
    import exp_vlm_e2
    from stairauto import vlm, vlm_events
    done, paths = vlm.load(rows_file(name)), image_paths(name)
    missing = [i for i in ids if paths[i] not in done]
    if missing:
        raise SystemExit(f'the model output lacks pages {missing}: read {name} first')
    rows = [done[paths[i]] for i in ids]
    return ({(i, 0): vlm_events.from_json(r['text']) for i, r in zip(ids, rows)},
            {(i, 0, 'clean'): exp_vlm_e2.events_of(r['text']) for i, r in zip(ids, rows)}, rows)


def preds_dir(name):
    return WORK / name / 'preds' if name == 'dryrun' else PREDS / name


def predict(name):
    guard(name)
    out = preds_dir(name)
    if (out / 'preds.json').exists():
        raise SystemExit(f'{rel(out / "preds.json")} exists')
    t0 = time.time()
    frozen = exp_h_final.setup()
    wide = json.loads((WORK / name / 'raw_wide.json').read_text(encoding='utf-8'))
    plain = json.loads((WORK / name / 'raw_plain.json').read_text(encoding='utf-8'))
    ids = [o['inst'] for o in wide]
    assert ids == [p['id'] for p in pages_of(name)] == [o['inst'] for o in plain]
    vlm, qwen, rows = model_output(name, ids)
    preds, decisions, info = arms_of(frozen, wide, plain, vlm, qwen)
    assert not [m for m in sys.modules if m.startswith('stairauto.ref_r10')]
    prepared = json.loads((WORK / name / 'prepare.json').read_text(encoding='utf-8'))
    info.update(name=name, prepare=prepared, seconds=time.time() - t0,
                pages_without_grid=sum(not o['layout_ok'] for o in wide),
                pages_without_grid_no_adapter=sum(not o['layout_ok'] for o in plain),
                model_output={'pages_without_events': sum(not v for v in qwen.values()),
                              'truncated_pages': sum(r['tokens'] >= 6000 for r in rows),
                              'mean_seconds': sum(r['seconds'] for r in rows) / len(rows),
                              'peak_vram_gb': max(r['peak_vram_gb'] for r in rows)})
    out.mkdir(parents=True, exist_ok=True)
    for f in ('decisions.json', 'info.json'):
        if (out / f).exists():
            raise SystemExit(f'{rel(out / f)} exists')
    write_new(out / 'decisions.json', json.dumps(decisions, indent=1))
    write_new(out / 'info.json', json.dumps(info, indent=1))
    exp_h_final.put(preds, out / 'preds.json')
    log(name, 'predicted', {a: sum(map(len, v.values())) for a, v in preds.items()})
    for d in decisions:
        log('  selector chose', d['chosen'], {s: round(x, 3) for s, x in d['score'].items()}, 'cells', d['cells'])
    log('written', rel(out / 'preds.json'), {k: info[k] for k in ('M4_rebuilt_equals_M4', 'pages_without_grid')})


# ---------------------------------------------------------------- statistics

def rows_of_counts(counts, units):
    return [{'tp': counts[u]['TP'], 'fp': counts[u]['FP'], 'ref': counts[u]['TP'] + counts[u]['FN']} for u in units]


def total(counts):
    """counts: {unit: {TP, FP, FN}} -> pooled scores."""
    t = {x: sum(c[x] for c in counts.values()) for x in ('TP', 'FP', 'FN')}
    accepted, reference = t['TP'] + t['FP'], t['TP'] + t['FN']
    return {**t, 'F1': 2 * t['TP'] / (accepted + reference) if accepted + reference else 0.0,
            'coverage': accepted / reference if reference else None,
            'selective_risk': t['FP'] / accepted if accepted else None}


def pooled(schools, n=RESAMPLES, seed=SEED):
    """schools: [(counts of a, counts of b)] in the fixed order -> mean over schools of F1(a) - F1(b) and its
    interval, units drawn inside each school. One school gives ab_test.difference."""
    import numpy as np
    from stairauto import metrics
    rng = np.random.default_rng(seed)
    keys = ('tp', 'fp', 'ref')
    draws, points = [], []
    for a, b in schools:
        assert set(a) == set(b), 'the two arms cover different units'
        units = sorted(a)
        A, B = (np.array([[r[k] for k in keys] for r in rows_of_counts(x, units)], float) for x in (a, b))
        idx = rng.integers(0, len(A), (n, len(A)))
        value = lambda M: metrics.stat_f1(dict(zip(keys, M.T)))
        draws.append(value(A[idx].sum(axis=1)) - value(B[idx].sum(axis=1)))
        points.append((value(A.sum(axis=0)[None]) - value(B.sum(axis=0)[None]))[0])
    lo, hi = np.percentile(np.mean(draws, axis=0), [2.5, 97.5])
    return {'diff': float(np.mean(points)), 'low': float(lo), 'high': float(hi)}


def hypotheses(boot):
    """boot: {'S-M4': {...}, 'S-H': {...}} pooled."""
    word = lambda ok: 'supported' if ok else 'not supported'
    return {'P1': word(boot['S-M4']['low'] > P1_LIMIT and boot['S-H']['low'] > P1_LIMIT),
            'P2': word(boot['S-M4']['low'] > 0)}


def best_of(a, b):
    """Hindsight best of two arms per unit (uses the reference: an upper bound only)."""
    f1 = lambda c: total({0: c})['F1']
    return {u: max((a[u], b[u]), key=f1) for u in a}


def evaluate(preds, truth, unit):
    """One school: per arm scores and counts per unit."""
    from stairauto import experiment, units
    preds = dict(preds)
    preds['qwen_no_empty_room'] = {k: [e for e in v if str(e['venue'] or '').strip()] for k, v in preds['qwen'].items()}
    counts = units.timetable_counts(preds, truth, unit, ('clean',))
    arms = {}
    for a, p in preds.items():
        r = experiment.table_for(p, truth, None, unit, ('clean',))[0]['all']
        arms[a] = {k: r[k] for k in ('F1', 'TP', 'FP', 'FN', 'coverage', 'selective_risk', 'field_accuracy')}
    counts['best_of_M4_H'] = best_of(counts['M4'], counts['H'])
    arms['best_of_M4_H'] = {**total(counts['best_of_M4_H']), 'field_accuracy': None}
    return arms, counts


def reference_of(name):
    """-> (truth, unit of the bootstrap). Called only after the predictions are on disk."""
    ids = [p['id'] for p in pages_of(name)]
    if name == 'dryrun':
        from stairauto import ref_dsu_generic
        parsed = ref_dsu_generic.parse(dsu_pdfs())
        events = {i: parsed[i]['events'] for i in ids}
        units = {i: str(parsed[i]['group']) for i in ids}
    else:
        data = json.loads((folder_of(name) / 'reference.json').read_text(encoding='utf-8'))
        events = {i: data['pages'][str(i)]['events'] for i in ids}
        units = {i: str(data['unit'][str(i)]) for i in ids}
    truth = {f'{i}/0': [{f: e[f] for f in config.FIELDS} for e in events[i]] for i in ids}
    return truth, lambda i: units[i]


def summary(per_school, names):
    """Pooled bootstrap and mean F1 over the given schools."""
    boot = {f'{a}-{b}': pooled([(per_school[s]['counts'][a], per_school[s]['counts'][b]) for s in names])
            for a, b in PAIRS}
    mean = {a: sum(per_school[s]['arms'][a]['F1'] for s in names) / len(names) for a in per_school[names[0]]['arms']}
    return {'schools': list(names), 'mean_F1': mean, 'difference': boot, 'hypotheses': hypotheses(boot)}


def score(which=None):
    import run_ext_new
    names = ('dryrun',) if which == 'dryrun' else SCHOOLS
    if which not in (None, 'dryrun'):
        raise SystemExit('score takes no name (all three schools together) or "dryrun"')
    for n in names:
        guard(n)
    out = WORK / 'dryrun' / 'results.json' if which == 'dryrun' else OUT
    if out.exists():
        raise SystemExit(f'{rel(out)} exists; results are never overwritten')
    missing = [n for n in names if not (preds_dir(n) / 'preds.json').exists()]
    if missing:
        raise SystemExit(f'no predictions yet for {missing}; nothing is scored')
    preds = {n: run_ext_new.load_preds(preds_dir(n) / 'preds.json') for n in names}

    # ---- evaluation side from here on; every prediction is already on disk ----
    per_school = {}
    for n in names:
        truth, unit = reference_of(n)
        arms, counts = evaluate(preds[n], truth, unit)
        info = json.loads((preds_dir(n) / 'info.json').read_text(encoding='utf-8'))
        per_school[n] = {
            'pages': len(truth), 'reference_events': sum(map(len, truth.values())), 'units': len(counts['S']),
            'preds_sha256': sha256(preds_dir(n) / 'preds.json'), 'info': info, 'arms': arms, 'counts': counts,
            'decisions': json.loads((preds_dir(n) / 'decisions.json').read_text(encoding='utf-8')),
            'bootstrap': {f'{a}-{b}': pooled([(counts[a], counts[b])]) for a, b in PAIRS}}
    result = {'label': 'DRY RUN (development)' if which == 'dryrun' else 'CONFIRMATORY (round 10)',
              'bootstrap_definition': BOOTSTRAP_DEFINITION, 'hypothesis_definition': HYPOTHESES,
              'schools': per_school, 'pooled': summary(per_school, names)}
    if which != 'dryrun':
        result['freeze_sha256'] = sha256(FREEZE)
        rest = [s for s in names if s != SENSITIVITY_WITHOUT]
        result['sensitivity_without_' + SENSITIVITY_WITHOUT] = summary(per_school, rest)
    write_new(out, json.dumps(result, indent=1))
    show(result)
    log('written', rel(out))


def show(result):
    ci = lambda v: f"{100 * v['diff']:+.2f} [{100 * v['low']:+.2f}, {100 * v['high']:+.2f}]"
    for s, r in result['schools'].items():
        log('==', s, 'pages', r['pages'], 'events', r['reference_events'], 'units', r['units'],
            'pages without grid', r['info']['pages_without_grid'],
            '(without adapter', str(r['info']['pages_without_grid_no_adapter']) + ')')
        log(f"{'arm':20s} {'F1':>6s} {'cov':>6s} {'risk':>6s} {'TP':>5s} {'FP':>5s} {'FN':>5s}  field accuracy")
        for a, x in r['arms'].items():
            fields = ' '.join(f'{f}={pct(v)}' for f, v in (x['field_accuracy'] or {}).items())
            log(f"{a:20s} {pct(x['F1']):>6s} {pct(x['coverage']):>6s} {pct(x['selective_risk']):>6s} "
                f"{x['TP']:5d} {x['FP']:5d} {x['FN']:5d}  {fields}")
        for k, v in r['bootstrap'].items():
            log(f'  {k:20s} {ci(v)}')
    for key in [k for k in result if k == 'pooled' or k.startswith('sensitivity')]:
        p = result[key]
        log('==', key, p['schools'])
        log('  mean F1', {a: pct(v) for a, v in p['mean_F1'].items()})
        for k, v in p['difference'].items():
            log(f'  {k:20s} {ci(v)}')
        log('  P1', p['hypotheses']['P1'], '| P2', p['hypotheses']['P2'])


# ---------------------------------------------------------------- all of it

def run_all(gpu=False):
    check()
    WORK.mkdir(parents=True, exist_ok=True)
    log_file = WORK / 'run_all.log'
    venv = lambda name: str(config.ROOT / name / 'Scripts' / 'python.exe')
    env = {**os.environ, 'PYTHONUNBUFFERED': '1', 'PYTHONIOENCODING': 'utf-8',
           'STAIR_AUTO_CACHE': str(config.CACHE)}

    with open(log_file, 'a', encoding='utf-8') as fh:
        def say(line):
            fh.write(line + '\n')
            fh.flush()
            print(line, flush=True)

        def step(python, *args):
            say(f"{time.strftime('%Y-%m-%d %H:%M:%S')} >> {' '.join(args)}")
            child = subprocess.Popen([python, str(config.ROOT / 'exp_s_final.py'), *args], cwd=config.ROOT, env=env,
                                     stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding='utf-8',
                                     errors='replace')
            for line in child.stdout:
                say(scrub(line.rstrip('\n')))
            if child.wait():
                say(f'{args} failed with exit code {child.returncode}')
                raise SystemExit(child.returncode)

        for s in SCHOOLS:
            if not (WORK / s / 'raw_wide.json').exists():
                step(venv('.venv-gpu' if gpu else '.venv'), 'prepare', s, *(['--gpu'] if gpu else []))
        for s in SCHOOLS:
            if missing_rows(s):
                step(venv('.venv-e3'), 'read', s)
        for s in SCHOOLS:
            if not (PREDS / s / 'preds.json').exists():
                step(venv('.venv'), 'predict', s)
        if not OUT.exists():
            step(venv('.venv'), 'score')
        say(f"{time.strftime('%Y-%m-%d %H:%M:%S')} done")


# ---------------------------------------------------------------- development checks

def devices():
    """Six DSU and six AUCSE development pages with cached GPU readings, read again on the CPU."""
    if DEVICES.exists():
        raise SystemExit(f'{rel(DEVICES)} exists')
    import run_ext_i8 as ext
    from stairauto import experiment, ref_dsu_generic, ref_aucse
    frozen = exp_h_final.setup()
    parsed = ref_dsu_generic.parse(dsu_pdfs())
    sets = {}
    base = exp_h_final.base_of('dryrun')
    sets['dsu'] = (base['raw'], {f'{i}/0': [{f: e[f] for f in config.FIELDS} for e in parsed[i]['events']]
                                 for i in base['pages']})
    base = exp_h_final.base_of('aucse')
    picked = [p for p in (0, 7, 14, 21, 28, 35)]
    truth, _ = exp_h_final.reference('aucse', {**base, 'pages': picked})
    sets['aucse'] = ([o for o in base['raw'] if o['inst'] in picked], truth)

    result = {'note': 'development pages only; CPU readings of this script against the cached GPU readings', 'sets': {}}
    _init_worker(CPU_THREADS)
    for name, (gpu_raw, truth) in sets.items():
        cpu_raw, pages, seconds = [], [], []
        for o in gpu_raw:
            path = exp_h.here(o['path'])
            t0 = time.time()
            plain, wide = read_cpu(path)
            seconds.append(time.time() - t0)
            cpu_raw.append({**wide, 'inst': o['inst'], 'page': o['page'], 'condition': o['condition'], 'path': path})
            pages.append({'page': o['inst'], 'adapted': wide is not plain, **difference_of(o, wide)})
            log(name, pages[-1], f'{seconds[-1]:.0f}s')
        entry = {'pages': pages, 'seconds_per_page_one_process': sum(seconds) / len(seconds), 'arms': {}}
        preds = {d: ext.predict(frozen, raw)[1] for d, raw in (('gpu', gpu_raw), ('cpu', cpu_raw))}
        for arm in ('M0', 'M4'):
            one = {}
            for d, p in preds.items():
                pred = p[arm] if p else {(o['inst'], o['page'], o['condition']): [] for o in gpu_raw}
                r = experiment.table_for(pred, truth, None, lambda i: i, ('clean',))[0]['all']
                one[d] = {k: r[k] for k in ('F1', 'TP', 'FP', 'FN')}
                one[d + '_events'] = sorted(json.dumps([k, [e[f] for f in (*config.FIELDS, 'eligible')]])
                                            for k, v in pred.items() for e in v)
            one['events_identical'] = one.pop('gpu_events') == one.pop('cpu_events')
            entry['arms'][arm] = one
            log(name, arm, one)
        result['sets'][name] = entry
    write_new(DEVICES, json.dumps(result, indent=1))
    log('written', rel(DEVICES))


def difference_of(a, b):
    """What differs between two observations of one image."""
    a, b = (json.loads(json.dumps(x)) for x in (a, b))  # a fresh reading holds tuples, a cached one lists
    out = {'structure_equal': all(
        [(c['box'], c['lines'], c.get('anchors'), c.get('half'), c['col'], c['r0'], c['r1']) for c in a[k]] ==
        [(c['box'], c['lines'], c.get('anchors'), c.get('half'), c['col'], c['r0'], c['r1']) for c in b[k]]
        for k in ('header', 'times', 'events')), 'windows_lines_different': 0, 'gpu_cpu_lines': 0,
        'recogniser_texts_different': 0, 'max_probability_difference': 0.0, 'examples': []}
    if not out['structure_equal']:
        return out
    for k in ('header', 'times', 'events'):
        for x, y in zip(a[k], b[k]):
            out['windows_lines_different'] += sum(s != t for v in x['win'] for s, t in zip(x['win'][v], y['win'][v]))
            for m in x['rec']:
                for s, t in zip(x['rec'][m], y['rec'][m]):
                    out['gpu_cpu_lines'] += 1
                    if s[0] != t[0]:
                        out['recogniser_texts_different'] += 1
                        if len(out['examples']) < 3:
                            out['examples'].append([m, s[0], t[0]])
                    out['max_probability_difference'] = max(out['max_probability_difference'],
                                                            abs(s[1] - t[1]), abs(s[2] - t[2]))
    return out


def devcheck():
    """arms_of on the development batches against the counts saved by exp_s.py run (results/dev_s.json)."""
    if DEVCHECK.exists():
        raise SystemExit(f'{rel(DEVCHECK)} exists')
    import exp_s
    import exp_vlm_e2
    saved = json.loads((config.RESULTS / 'dev_s.json').read_text(encoding='utf-8'))
    frozen = exp_h_final.setup()
    batches = exp_s.load_batches()
    result = {'note': 'development batches (GPU readings); the arms of exp_s_final against results/dev_s.json',
              'batches': {}}
    for n, b in batches.items():
        keys = [(o['inst'], o['page'], o['condition']) for o in b['raw']]
        qwen = {k: [] for k in keys}                   # whole-page arm is not part of dev_s.json
        preds, decisions, info = arms_of(frozen, b['raw'], b['raw'], b['vlm'], qwen)
        same = {a: exp_s.counts_of(preds[a], b) == saved['counts'][a][n]
                for a in ('M0', 'M2b', 'M4', 'M4_repair', 'H', 'S', 'S_without_repair')}
        same['best_of_M4_H'] = best_of(exp_s.counts_of(preds['M4'], b), exp_s.counts_of(preds['H'], b)) \
            == saved['counts']['best_of_M4_H'][n]
        result['batches'][n] = {'equal': same, 'M4_rebuilt_equals_M4': info['M4_rebuilt_equals_M4'],
                                'chosen': [d['chosen'] for d in decisions],
                                'F1': {a: total(exp_s.counts_of(preds[a], b))['F1'] for a in ('M0', 'M4', 'H', 'S')}}
        log(n, 'all equal' if all(same.values()) else f'DIFFERENT {same}', 'S chose', result['batches'][n]['chosen'],
            {a: pct(v) for a, v in result['batches'][n]['F1'].items()},
            'M4 rebuilt', info['M4_rebuilt_equals_M4'])
    result['all_equal'] = all(all(v['equal'].values()) for v in result['batches'].values())
    write_new(DEVCHECK, json.dumps(result, indent=1))
    log('all equal', result['all_equal'], '->', rel(DEVCHECK))


def main(argv):
    gpu = '--gpu' in argv
    argv = [a for a in argv if a != '--gpu']
    command, rest = (argv[0], argv[1:]) if argv else ('', [])
    if command in ('devices', 'devcheck', 'freeze') and not rest:
        {'devices': devices, 'devcheck': devcheck, 'freeze': freeze}[command]()
    elif command == 'run-all' and not rest:
        run_all(gpu)
    elif command == 'prepare' and len(rest) == 1:
        prepare(rest[0], gpu)
    elif command in ('read', 'read-once', 'predict') and len(rest) == 1:
        {'read': read, 'read-once': read_once, 'predict': predict}[command](rest[0])
    elif command == 'score' and len(rest) <= 1:
        score(*rest)
    else:
        raise SystemExit(__doc__)


if __name__ == '__main__':
    main(sys.argv[1:])
