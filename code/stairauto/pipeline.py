"""Fit every round-2 arm on labelled training pages and apply it to an observation pool (experiments R, S)."""
from collections import defaultdict

from . import arms, arms2, config, experiment, gate, metrics
from .channel import Channel

ALPHA = 0.05
GRIDS = {'lam': [0.1, 0.25, 0.5, 1.0], 'beta': [0.3, 1.0, 2.0], 'gamma': [0.0, 1.0, 3.0], 'comp': [0, 1],
         'agree': [0.0, 0.5, 1.5, 3.0], 'conf': [0.0, 0.5, 1.5, 3.0], 'pair': [0.0, 0.5, 1.5],
         'over': [0.0, 1.0]}
A_KEYS = ('lam', 'beta', 'gamma', 'comp')
B_KEYS = ('agree', 'conf', 'pair', 'over')
# name -> (uses A, uses B, single-page pool, parameter source)
NEW = {'M2': (True, False, False, 'M2'), 'M2b': (False, True, False, 'M2b'), 'M3': (True, True, False, 'M3'),
       'M2-1page': (True, False, True, 'M2'), 'M3-1page': (True, True, True, 'M3')}
GATED = {'M4': 'M3', 'M4-noA': 'M2b', 'M4-noB': 'M2', 'M4-1page': 'M3-1page'}
R1_ARMS = {'R1-M2': (True, False), 'R1-M3': (True, True), 'R1-M4': (True, True)}   # round-1 code
TABLE = ['M0', 'M1', 'M2', 'M2b', 'M3', 'M4', 'M4-noA', 'M4-noB', 'M2-1page', 'M3-1page', 'M4-1page',
         'R1-M2', 'R1-M3', 'R1-M4']
GATED_ALL = [*GATED, 'R1-M4']


# iteration 6 ablations: gated arm -> fragment features set to zero (0,1 unclaimed; 2 prefix; 3 tail)
DROP = {}
CHECK = {}          # gated arm -> apply the input text-height check
SHAPE = {}          # gated arm -> apply the line-shape check (iteration 7)
# course / venue boxes unlike a single text line: taller than ODD x the image's median event line, or with more
# than SOLID of their area still covered by solid ink. Both lie above everything legitimate on the development
# pages (largest course font on DSU: 1.82 x; solid share there at most 0.013); set on dev2, dev26, DSU only.
ODD, SOLID = 2.0, 0.4


def shape_on():
    """Switch the iteration-7 check on, with its ablation arm M4-noshape."""
    fragments_on()
    if 'M4-noshape' not in GATED:
        GATED['M4-noshape'] = 'M3'
        GATED_ALL.append('M4-noshape')
        TABLE.append('M4-noshape')
    CHECK.update({n: n != 'M4-nocheck' for n in GATED})
    SHAPE.update({n: n not in ('M4-nocheck', 'M4-noshape') for n in GATED})


def check_shape(preds, obs):
    """Events whose line boxes do not look like single text lines are not accepted."""
    for o in obs:
        bad = {tuple(c['box']) for c in o['events'] if c.get('odd', 0.0) > ODD or c.get('solid', 0.0) > SOLID}
        for e in preds.get(key_of(o), []):
            if tuple(e['box']) in bad:
                e['eligible'], e['score'] = False, float('-inf')


def fragments_on():
    """Switch iteration 6 on: fragment features, input check and the three ablation arms."""
    arms2.FRAG = True
    for name in ('M4-noprefix', 'M4-nofrag', 'M4-nocheck'):
        if name not in GATED:
            GATED[name] = 'M3'
            GATED_ALL.append(name)
            TABLE.append(name)
    DROP.update({'M4-noA': (2,), 'M4-noprefix': (2,), 'M4-nofrag': (0, 1, 2, 3)})
    CHECK.update({n: n != 'M4-nocheck' for n in GATED})


def fragments_off():
    arms2.FRAG = False
    for name in ('M4-noprefix', 'M4-nofrag', 'M4-nocheck'):
        if name in GATED:
            del GATED[name]
            GATED_ALL.remove(name)
            TABLE.remove(name)
    if 'M4-noshape' in GATED:
        del GATED['M4-noshape']
        GATED_ALL.remove('M4-noshape')
        TABLE.remove('M4-noshape')
    DROP.clear()
    CHECK.clear()
    SHAPE.clear()


def view(pages, drop):
    """Events with some of the four trailing fragment features zeroed (a constant column gets no weight)."""
    if not drop:
        return pages
    return {k: [{**e, 'features': e['features'][:-4] + [0.0 if i in drop else v
                                                        for i, v in enumerate(e['features'][-4:])]}
                for e in events] for k, events in pages.items()}


def key_of(o):
    return o['inst'], o['page'], o['condition']


def fit_gate(pages, tr, keys):
    X, y = [], []
    for k in keys:
        events = pages[k]
        for e, wrong in zip(events, metrics.label(events, tr[f'{k[0]}/{k[1]}'])):
            if e['eligible']:
                X.append(e['features'])
                y.append(not wrong)
    return gate.fit(X, y)


def snapshot(pages, model):
    """Predictions with their gate score."""
    out = {}
    for k, events in pages.items():
        values = gate.score(model, [e['features'] for e in events]) if model and events else [0.0] * len(events)
        out[k] = [{**{f: e[f] for f in config.FIELDS}, 'box': e['box'], 'eligible': e['eligible'],
                   'score': float(v) if e['eligible'] else float('-inf')} for e, v in zip(events, values)]
    return out


def tune(run, tr, keys, names):
    params = dict(arms2.DEFAULT)

    def value(p):
        run.decode(p)
        return experiment.extraction_f1({k: run.pages[k] for k in keys}, tr)
    best = value(params)
    for _ in range(2):
        changed = False
        for name in names:
            for v in GRIDS[name]:
                if v == params[name]:
                    continue
                f1 = value({**params, name: v})
                if f1 > best + 1e-9:
                    best, params, changed = f1, {**params, name: v}, True
        if not changed:
            break
    return params, best


def reader_weights(obs_train, tr, readers_):
    """Per-field log-odds of each reader's field accuracy on the training pages (as in round 1)."""
    table = {}
    uniform = {f: {r: 1.0 for r in readers_} for f in config.FIELDS}
    for r in readers_:
        per = {}
        for o in obs_train:
            events = arms2.page_events(arms2.Page(o, readers_, set()), uniform, r, False, False)
            metrics.add(per, metrics.page_counts(events, [arms.complete(e) for e in events],
                                                 tr[f"{o['inst']}/{o['page']}"]))
        s = metrics.summarise(per)
        table[r] = {'F1': s['F1'], 'field_accuracy': s['field_accuracy']}
    order = sorted(readers_, key=lambda r: -table[r]['F1'])
    return order, experiment.reader_weights(table, order), table


def fit(obs, train_keys, tr, pairs, readers_, teachers, log, r1_obs=None):
    """obs: the whole (unlabelled) pool; train_keys: page images whose reference may be used."""
    train_keys = set(train_keys)
    obs_train = [o for o in obs if key_of(o) in train_keys]
    order, weights, table = reader_weights(obs_train, tr, readers_)
    r1_obs = r1_obs or obs
    r1_order, r1_weights, _ = reader_weights([o for o in r1_obs if key_of(o) in train_keys], tr, list(config.READERS))
    model = {'order': order, 'weights': weights, 'r1_order': r1_order, 'r1_weights': r1_weights,
             'reader_F1': {r: table[r]['F1'] for r in order}, 'pairs': pairs, 'params': {}, 'gates': {},
             'readers': list(readers_)}
    channel = Channel(pairs)
    log('  reader order', order)
    keys = sorted(train_keys)
    runs = {}
    for name, (a, b, single, source) in NEW.items():
        run = arms2.Run(obs, weights, order[0], channel, votes=True, use_a=a, use_b=b, single_page=single,
                        teachers=teachers if a else set())
        if name == source:
            names = (A_KEYS if a else ()) + (B_KEYS if b else ())
            model['params'][name], f1 = tune(run, tr, keys, names)
            log(f'  {name}: train F1 {f1:.4f}', {k: model['params'][name][k] for k in names})
        run.decode(model['params'][source])
        run.featurise()
        runs[name] = run
    for name, base in GATED.items():
        model['gates'][name] = fit_gate(view(runs[base].pages, DROP.get(name)), tr, keys)
    heights = [o['text_height'] for o in obs if o.get('text_height')]
    model['min_height'] = 0.8 * min(heights) if CHECK and heights else 0.0
    full = arms.run_arm(r1_obs, r1_weights, r1_order[0], votes=True, use_a=True, use_b=True)
    model['gates']['R1-M4'] = fit_gate(full, tr, keys)
    return model


def apply(model, obs, teachers, r1_obs=None):
    """{arm: {image key: scored events}} for every image of the pool. r1_obs: observations for the round-1
    control arms (they keep the round-1 layout); default is obs itself."""
    preds = {}
    weights, order = model['weights'], model['order']
    for name, votes in (('M0', False), ('M1', True)):
        run = arms2.Run(obs, weights, order[0], None, votes=votes, use_a=False, use_b=False, teachers=set())
        run.decode(arms2.DEFAULT)
        preds[name] = snapshot(run.pages, None)
    channel = Channel(model['pairs'])
    for name, (a, b, single, source) in NEW.items():
        run = arms2.Run(obs, weights, order[0], channel, votes=True, use_a=a, use_b=b, single_page=single,
                        teachers=teachers if a else set())
        run.decode(model['params'][source])
        run.featurise()
        preds[name] = snapshot(run.pages, None)
        for gated, base in GATED.items():
            if base == name:
                preds[gated] = snapshot(view(run.pages, DROP.get(gated)), model['gates'][gated])
                if CHECK.get(gated):
                    check_input(preds[gated], obs, model['min_height'])
                if SHAPE.get(gated):
                    check_shape(preds[gated], obs)
    for name, (a, b) in R1_ARMS.items():
        full = arms.run_arm(r1_obs or obs, model['r1_weights'], model['r1_order'][0], votes=True, use_a=a, use_b=b)
        preds[name] = snapshot(full, model['gates'].get(name))
    return preds


def check_input(preds, obs, limit):
    """Images whose text is smaller than anything like the training data accept nothing."""
    for o in obs:
        if o.get('text_height') is not None and o['text_height'] < limit:
            for e in preds.get(key_of(o), []):
                e['eligible'], e['score'] = False, float('-inf')


def threshold(preds, tr, unit, name, alpha=ALPHA):
    return gate.crc_threshold(experiment.by_unit(preds[name], tr, unit), alpha)


def accept(events, t):
    for e in events:
        e['eligible'] = e['eligible'] and e['score'] >= t


def cross_validate(obs, tr, unit, folds, pairs_of, readers_, teachers, log, r1_obs=None, stress=None,
                   unlabelled=()):
    """unlabelled: units that stay in the pool (image-only context) but are never trained on, thresholded on or
    predicted here. folds: list of sets of unit ids held out. stress: (observations, round-1 observations) of the stress
    conditions; they are only predicted (never fitted or thresholded on).
    Returns (out-of-fold predictions, out-of-fold stress predictions, per-fold records)."""
    preds, hard, info = defaultdict(dict), defaultdict(dict), []
    for n, held in enumerate(folds):
        train_keys = {key_of(o) for o in obs if unit(o['inst']) not in held and unit(o['inst']) not in unlabelled}
        log(f'fold {n}: {len(train_keys)} training images')
        model = fit(obs, train_keys, tr, pairs_of(train_keys), readers_, teachers, log, r1_obs)
        for name, pages in apply(model, obs, teachers, r1_obs).items():
            preds[name].update({k: v for k, v in pages.items() if unit(k[0]) in held})
        if stress:
            for name, pages in apply(model, stress[0], arms2.teacher_strings(stress[0]), stress[1]).items():
                hard[name].update({k: v for k, v in pages.items() if unit(k[0]) in held})
        info.append({'fold': n, 'held': sorted(map(str, held)), 'order': model['order'], 'params': model['params'],
                     'reader_F1': model['reader_F1']})
        log(f'fold {n} done')
    # thresholds: CRC on the out-of-fold scores of the other folds' units (calibration data is not touched)
    fold_of = {u: n for n, held in enumerate(folds) for u in held}
    for name in GATED_ALL:
        for n, record in enumerate(info):
            others = {name: {k: v for k, v in preds[name].items() if fold_of[unit(k[0])] != n}}
            record.setdefault('thresholds', {})[name] = threshold(others, tr, unit, name)
        for table in (preds, hard) if stress else (preds,):
            for k, events in table[name].items():
                accept(events, info[fold_of[unit(k[0])]]['thresholds'][name])
    return preds, hard, info


def report(preds, tr, unit, conditions=config.CONDITIONS):
    """Tables, group bootstrap and field repair counts for predictions whose 'eligible' means accepted."""
    results, counts = {}, {}
    for name in TABLE:
        results[name], counts[name] = experiment.table_for(preds[name], tr, None, unit, conditions)
    boot = {}
    for a, b in (('M2', 'M1'), ('M2b', 'M1'), ('M3', 'M2'), ('M3', 'M2b'), ('M3', 'R1-M3'), ('M2', 'R1-M2'),
                 ('M4', 'R1-M4'), ('M1', 'M0'), ('M2', 'M2-1page'), ('M3', 'M3-1page')):
        boot[f'{a}-{b} F1'] = metrics.bootstrap(counts[a], counts[b], metrics.stat_f1)
    for b in ('M4-noA', 'M4-noB', 'M3', 'M4-1page', 'R1-M4'):
        for stat_name, stat in (('F1', metrics.stat_f1), ('coverage', metrics.stat_coverage),
                                ('selective_risk', metrics.stat_selective)):
            boot[f'M4-{b} {stat_name}'] = metrics.bootstrap(counts['M4'], counts[b], stat)
    repairs = {
        'A (M1->M2)': experiment.repair_stats(preds['M1'], preds['M2'], tr, config.FIELDS),
        'B (M1->M2b)': experiment.repair_stats(preds['M1'], preds['M2b'], tr, config.FIELDS),
        'B on top of A (M2->M3)': experiment.repair_stats(preds['M2'], preds['M3'], tr, config.FIELDS),
        'round1 -> round2 (R1-M3->M3)': experiment.repair_stats(preds['R1-M3'], preds['M3'], tr, config.FIELDS)}
    return results, boot, repairs


def old_rule_tables(preds, tr, unit):
    """The same accepted events scored with the earlier exact-dash rule."""
    metrics.DASHES_EQUAL = False
    try:
        return {name: experiment.table_for(preds[name], tr, None, unit)[0] for name in TABLE}
    finally:
        metrics.DASHES_EQUAL = True


def dump(preds, path):
    import json
    path.write_text(json.dumps(
        {name: {'|'.join(map(str, k)): [{f: e[f] for f in (*config.FIELDS, 'eligible', 'box')} for e in ev]
                for k, ev in preds[name].items()} for name in TABLE}), encoding='utf-8')


def show(results, boot, repairs, log):
    import json
    for name in TABLE:
        a = results[name]['all']
        risk = a['selective_risk']
        log(f"{name:9s} F1={a['F1']:.4f} cov={a['coverage']:.4f} selrisk={'-' if risk is None else round(risk, 4)} "
            f"marg={a['marginal_risk']:.4f}")
    for k, v in boot.items():
        log(k, v)
    log(json.dumps(repairs))
