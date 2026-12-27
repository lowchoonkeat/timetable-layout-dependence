"""Train (dev) -> calibrate (cal) -> evaluate (test). Shared by experiments R (real) and S (synthetic).

`units` maps a CRC-unit name to a function inst -> unit id; the first one is also the bootstrap unit.
"""
import json
from collections import defaultdict

import numpy as np
from scipy.optimize import linear_sum_assignment

from . import arms, config, gate, metrics

ARMS = {  # votes, A, B, gated, single-page vocabulary
    'M0': (False, False, False, False, False),
    'M1': (True, False, False, False, False),
    'M2': (True, True, False, False, False),
    'M3': (True, True, True, False, False),
    'M4': (True, True, True, True, False),
    'M4-noA': (True, False, True, True, False),
    'M4-noB': (True, True, False, True, False),
    'M2-1page': (True, True, False, False, True),
    'M3-1page': (True, True, True, False, True),
    'M4-1page': (True, True, True, True, True),
}


def truth(tag, split):
    return json.loads((config.CACHE / tag / f'truth_{split}.json').read_text())


def predict(observations, frozen, name):
    votes, a, b, _, single = ARMS[name]
    return arms.run_arm(observations, frozen['weights'], frozen['order'][0], votes=votes, use_a=a, use_b=b,
                        single_page=single)


def reader_weights(table, order):
    """Per-field log-odds of each reader's dev field accuracy (ordered by dev rank)."""
    def weight(a):
        a = min(0.98, max(0.02, a))
        return max(0.05, float(np.log(a / (1 - a))))
    return {f: {r: weight(table[r]['field_accuracy'][f]) for r in order} for f in config.FIELDS}


def extraction_f1(pages, tr):
    tp = pred = ref = 0
    for (i, p, _), events in pages.items():
        t = tr[f'{i}/{p}']
        tp += metrics.label(events, t).count(False)
        pred += len(events)
        ref += len(t)
    return 2 * tp / max(1, pred + ref)


def train(observations, tr, log):
    # single readers on dev: decides the M0 engine and the voting weights
    table = {}
    uniform = {f: {x: 1.0 for x in config.READERS} for f in config.FIELDS}
    for r in config.READERS:
        pages = arms.run_arm(observations, uniform, r, votes=False, use_a=False, use_b=False)
        per = {}
        for (i, p, _), events in pages.items():
            metrics.add(per, metrics.page_counts(events, [arms.complete(e) for e in events], tr[f'{i}/{p}']))
        s = metrics.summarise(per)
        table[r] = {'F1': s['F1'], 'field_accuracy': s['field_accuracy']}
        log('  dev reader', r, f"F1={s['F1']:.4f}", {k: round(v, 4) for k, v in s['field_accuracy'].items()})
    order = sorted(config.READERS, key=lambda r: -table[r]['F1'])
    frozen = {'order': order, 'weights': reader_weights(table, order), 'dev_reader_table': table,
              'gates': {}, 'thresholds': {}, 'dev_F1': {}}
    for name, spec in ARMS.items():
        pages = predict(observations, frozen, name)
        frozen['dev_F1'][name] = extraction_f1(pages, tr)
        log('  dev', name, f"extraction F1={frozen['dev_F1'][name]:.4f}")
        if spec[3]:
            X, y = [], []
            for (i, p, _), events in pages.items():
                for e, wrong in zip(events, metrics.label(events, tr[f'{i}/{p}'])):
                    if e['eligible']:
                        X.append(e['features'])
                        y.append(not wrong)
            frozen['gates'][name] = gate.fit(X, y)
            log('   gate trained on', len(y), 'events,', len(y) - sum(y), 'wrong')
    return frozen


def scored(frozen, name, pages):
    """Attach gate score to every event (-inf when the hard gate fails)."""
    model = frozen['gates'].get(name)
    for events in pages.values():
        if not events:
            continue
        values = gate.score(model, [e['features'] for e in events]) if model else np.zeros(len(events))
        for e, v in zip(events, values):
            e['score'] = float(v) if e['eligible'] else float('-inf')


def by_unit(pages, tr, unit, threshold=float('-inf')):
    """(scores, wrong, ref) per CRC unit, pooled over conditions."""
    data = defaultdict(lambda: ([], [], [0]))
    for (i, p, _), events in pages.items():
        scores, wrong, ref = data[unit(i)]
        ref[0] += len(tr[f'{i}/{p}'])
        for e, w in zip(events, metrics.label(events, tr[f'{i}/{p}'])):
            if e['eligible'] and e['score'] >= threshold:
                scores.append(e['score'])
                wrong.append(w)
    return [(data[k][0], data[k][1], data[k][2][0]) for k in sorted(data, key=str)]


def calibrate(frozen, observations, tr, units, log):
    for name, spec in ARMS.items():
        if not spec[3]:
            continue
        pages = predict(observations, frozen, name)
        scored(frozen, name, pages)
        frozen['thresholds'][name] = {}
        for unit_name, unit in units.items():
            per = by_unit(pages, tr, unit)
            table = frozen['thresholds'][name][unit_name] = {}
            for alpha in config.ALPHAS:
                n = len(per)
                t = gate.crc_threshold(per, alpha)
                loss = float(gate.institution_losses(per, t).mean())
                table[str(alpha)] = {'t': t, 'n_units': n, 'feasible': bool(1 / (n + 1) <= alpha),
                                     'cal_mean_loss': loss}
                log('  cal', name, unit_name, 'alpha', alpha, 'n', n, 'threshold', round(t, 4),
                    'cal mean loss', round(loss, 5), '' if 1 / (n + 1) <= alpha else 'INFEASIBLE')
    return frozen


def variants(frozen, units):
    """label, arm, threshold (None = accept every event passing the hard gate)."""
    primary = list(units)[0]
    for name, spec in ARMS.items():
        if not spec[3]:
            yield name, name, None
            continue
        for unit_name in units:
            for alpha in config.ALPHAS:
                info = frozen['thresholds'][name][unit_name][str(alpha)]
                suffix = '' if unit_name == primary else f'[{unit_name}-CRC]'
                yield f'{name}@{alpha}{suffix}', name, info['t']


def accepted_flags(events, threshold):
    if threshold is None:
        return [e['eligible'] for e in events]
    return [e['eligible'] and e['score'] >= threshold for e in events]


def table_for(pages, tr, threshold, unit, conditions=config.CONDITIONS):
    per_unit = defaultdict(dict)
    per_cond = defaultdict(lambda: defaultdict(dict))
    for (i, p, c), events in pages.items():
        counts = metrics.page_counts(events, accepted_flags(events, threshold), tr[f'{i}/{p}'])
        metrics.add(per_unit[unit(i)], counts)
        metrics.add(per_cond[c][unit(i)], counts)
    loss = lambda group: [min(1.0, c['fp'] / max(1, c['ref'])) for c in group.values()]
    out, total = {}, {}
    for c in conditions:
        summed = {}
        for counts in per_cond[c].values():
            metrics.add(summed, counts)
        if summed:
            out[c] = metrics.summarise(summed, loss(per_cond[c]))
            metrics.add(total, summed)
    out['all'] = metrics.summarise(total, loss(per_unit))
    return out, [per_unit[k] for k in sorted(per_unit, key=str)]


def repair_stats(before, after, tr, fields):
    """Field-level effect of a repair step, events paired by position."""
    out = {f: {'wrong_to_right': 0, 'right_to_wrong': 0, 'wrong_to_wrong': 0} for f in fields}
    for k, events in after.items():
        truth_events = tr[f'{k[0]}/{k[1]}']
        base = before[k]
        if len(base) != len(events) or not events or not truth_events:
            continue
        P, T = [metrics.norm(e) for e in base], [metrics.norm(t) for t in truth_events]
        same = np.array([[sum(a == b for a, b in zip(p, t)) for t in T] for p in P])
        for i, j in zip(*linear_sum_assignment(-same)):
            new = metrics.norm(events[i])
            for field in fields:
                idx = config.FIELDS.index(field)
                if new[idx] != P[i][idx]:
                    kind = ('wrong_to_right' if new[idx] == T[j][idx] else
                            'right_to_wrong' if P[i][idx] == T[j][idx] else 'wrong_to_wrong')
                    out[field][kind] += 1
    return out


def comparisons(counts, extra=()):
    out = {}
    pairs = [('M1', 'M0'), ('M2', 'M1'), ('M3', 'M2'), ('M3', 'M0'), ('M2', 'M2-1page'), ('M3', 'M3-1page'), *extra]
    for a, b in pairs:
        if a in counts and b in counts:
            out[f'{a}-{b} F1'] = metrics.bootstrap(counts[a], counts[b], metrics.stat_f1)
    for alpha in config.ALPHAS:
        for label in [k for k in counts if k.startswith(f'M4@{alpha}')]:
            suffix = label[len(f'M4@{alpha}'):]
            for other in ('M3', f'M4-noA@{alpha}{suffix}', f'M4-noB@{alpha}{suffix}', f'M4-1page@{alpha}{suffix}'):
                for stat_name, stat in (('selective_risk', metrics.stat_selective),
                                        ('coverage', metrics.stat_coverage), ('F1', metrics.stat_f1)):
                    out[f'{label}-{other} {stat_name}'] = metrics.bootstrap(counts[label], counts[other], stat)
    return out


def evaluate(frozen, observations, tr, units, log):
    predictions, results = {}, {'arms': {}}
    for name in ARMS:
        predictions[name] = predict(observations, frozen, name)
        scored(frozen, name, predictions[name])
    for key in ('order', 'weights', 'dev_reader_table', 'thresholds', 'dev_F1'):
        results[key] = frozen[key]
    unit = list(units.values())[0]
    counts = {}
    for label, name, threshold in variants(frozen, units):
        results['arms'][label], counts[label] = table_for(predictions[name], tr, threshold, unit)
        a = results['arms'][label]['all']
        log(f"  test {label}: F1={a['F1']:.4f} cov={a['coverage']:.4f} selrisk={a['selective_risk']} "
            f"marg={a['marginal_risk']:.5f}")
    results['bootstrap'] = comparisons(counts)
    results['repairs'] = {
        'A (M1->M2)': repair_stats(predictions['M1'], predictions['M2'], tr, ('course', 'venue')),
        'A single-page (M1->M2-1page)': repair_stats(predictions['M1'], predictions['M2-1page'], tr, ('course', 'venue')),
        'B (M2->M3)': repair_stats(predictions['M2'], predictions['M3'], tr, ('weekday', 'start', 'end'))}
    results['layout_failures'] = sum(not o['layout_ok'] for o in observations)
    results['test_pages'] = len(observations)
    results['bootstrap_units'] = len(counts['M0'])
    return results, predictions, counts
