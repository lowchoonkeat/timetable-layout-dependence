"""Write the model (fit on dev2 as layout_auto reads it), the thresholds (cal) and the source hashes to one file.

    freeze_i6.py OUT.json        (needs run_i5_observe.py first; never overwrites)
"""
import json
import sys
from pathlib import Path

import run_ext_new
import run_i5_observe as observe_i5
from stairauto import arms2, auto_obs, config, layout_auto, pipeline, r2data, roman, timeaxis


def build(log=print):
    pipeline.fragments_on()
    arms2.AXIS = timeaxis.apply
    data = r2data.Data(lambda *a: None)
    pools = observe_i5.pools(data)
    server = auto_obs.server_reader(sorted((config.CACHE / 'real_r2b').glob('obs_*.json')))
    composed = {}
    for n in ('dev2', 'cal'):
        composed[n], _ = layout_auto.compose(auto_obs.observe(pools[n], n, log), read_server=server)
        for o in composed[n]:
            o['vocab_group'] = 'pool'
    obs, cal = roman.apply(composed['dev2']), roman.apply(composed['cal'])
    pages = sorted({o['inst'] for o in obs + cal})
    tr = {f'{p}/0': [{f: e[f] for f in config.FIELDS} for e in data.parsed[p][0]] for p in pages}
    keys = {pipeline.key_of(o) for o in obs}
    readers_ = list(config.READERS) + ['rec_server']
    model = pipeline.fit(obs, keys, tr, data.channel_pairs(obs, {k[0] for k in keys}, readers_), readers_,
                         arms2.teacher_strings(obs), lambda *a: None, composed['dev2'])
    union = obs + cal
    preds = pipeline.apply(model, union, arms2.teacher_strings(union), composed['dev2'] + composed['cal'])
    cal_keys = {pipeline.key_of(o) for o in cal}
    thresholds = {n: pipeline.threshold({n: {k: v for k, v in preds[n].items() if k in cal_keys}}, tr,
                                        lambda p: data.group[p], n) for n in pipeline.GATED_ALL}
    return {'sources': run_ext_new.source_hashes(), 'margin': layout_auto.MARGIN, 'model': model,
            'thresholds': thresholds}


if __name__ == '__main__':
    out = Path(sys.argv[1])
    if out.exists():
        raise SystemExit(f'{out} exists; frozen files are never overwritten')
    out.write_text(json.dumps(build()), encoding='utf-8')
    print('written', out)
