"""results/summary.md and two figures from a results dict."""
import json

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt

from . import config

CONDS = (*config.CONDITIONS, 'all')


def pct(x):
    return '-' if x is None else f'{100 * x:.2f}'


def arm_table(results):
    lines = ['| arm | condition | F1 | TP | FP | FN | coverage | selective risk | marginal risk | harm (empty) | harm (existing) | '
             + ' | '.join('acc ' + f for f in config.FIELDS) + ' |',
             '|' + '---|' * (11 + len(config.FIELDS))]
    for arm, table in results['arms'].items():
        for c in CONDS:
            r = table[c]
            lines.append('| ' + ' | '.join([arm, c, pct(r['F1']), str(r['TP']), str(r['FP']), str(r['FN']),
                         pct(r['coverage']), pct(r['selective_risk']), pct(r['marginal_risk']),
                         pct(r['harm_empty']), pct(r['harm_existing'])]
                         + [pct(r['field_accuracy'][f]) for f in config.FIELDS]) + ' |')
    return '\n'.join(lines)


def write(results, exp):
    out = [f"# STAIR-Auto test summary {exp}: experiment {results['experiment']} (values in %)", '',
           f"cache tag {results['tag']}, frozen {results['frozen_at']}, test page images {results['test_pages']}, "
           f"bootstrap units {results['bootstrap_units']}, layout failures {results['layout_failures']}, "
           f"reader order {results['order']}", '',
           '## Test table', '', arm_table(results), '', '## Paired bootstrap over units (95%, percentage points)', '',
           '| comparison | diff | low | high |', '|---|---|---|---|']
    for k, v in results['bootstrap'].items():
        out.append(f"| {k} | {pct(v['diff'])} | {pct(v['low'])} | {pct(v['high'])} |")
    out += ['', '## Repair effects on test (field counts)', '',
            '| step | field | wrong->right | right->wrong | wrong->wrong |', '|---|---|---|---|---|']
    for step, fields in results['repairs'].items():
        for f, c in fields.items():
            out.append(f"| {step} | {f} | {c['wrong_to_right']} | {c['right_to_wrong']} | {c['wrong_to_wrong']} |")
    out += ['', '## Single readers on dev', '', '| reader | F1 | ' + ' | '.join(config.FIELDS) + ' |',
            '|' + '---|' * (2 + len(config.FIELDS))]
    for r, v in results['dev_reader_table'].items():
        out.append(f"| {r} | {pct(v['F1'])} | " + ' | '.join(pct(v['field_accuracy'][f]) for f in config.FIELDS) + ' |')
    out += ['', '## CRC calibration', '', '| arm | unit | alpha | n units | feasible | threshold (logit) | cal mean loss |',
            '|---|---|---|---|---|---|---|']
    for arm, units in results['thresholds'].items():
        for unit, table in units.items():
            for alpha, v in table.items():
                out.append(f"| {arm} | {unit} | {alpha} | {v['n_units']} | {v['feasible']} | {v['t']:.4f} | "
                           f"{pct(v['cal_mean_loss'])} |")
    for key in ('data', 'accepted_in_excluded_cells'):
        if key in results:
            out += ['', f'## {key}', '', '```json', json.dumps(results[key], indent=1), '```']
    out += ['', 'Timing (s): ' + str({k: round(v) for k, v in results.get('timing_seconds', {}).items()})]
    (config.RESULTS / f'summary_{exp}.md').write_text('\n'.join(out) + '\n', encoding='utf-8')
    figures(results, exp)


def figures(results, exp):
    arms = [a for a in ('M0', 'M1', 'M2', 'M3', 'M4@0.05') if a in results['arms']]
    fig, ax = plt.subplots(figsize=(9, 4.5))
    w = 0.8 / len(arms)
    for i, a in enumerate(arms):
        ax.bar([x + i * w for x in range(len(CONDS))], [100 * results['arms'][a][c]['F1'] for c in CONDS], w, label=a)
    ax.set_xticks([x + 0.4 - w / 2 for x in range(len(CONDS))], CONDS)
    ax.set_ylabel('exact event F1 of accepted output (%)')
    ax.set_ylim(0, 110)
    ax.set_title(f'{exp}: test')
    ax.legend(ncol=len(arms), fontsize=8, loc='upper center')
    fig.tight_layout()
    fig.savefig(config.RESULTS / f'f1_by_condition_{exp}.png', dpi=150)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 5))
    for a, table in results['arms'].items():
        r = table['all']
        if r['selective_risk'] is None:
            continue
        marker = 'o' if '@' not in a else 's' if '@0.02' in a else '^'
        ax.scatter(100 * r['coverage'], 100 * r['selective_risk'], s=36, marker=marker, label=a)
    ax.set_xlabel('accepted coverage (% of reference events)')
    ax.set_ylabel('selective risk (% of accepted events wrong)')
    ax.set_title(f'{exp}: test, all conditions pooled')
    ax.legend(fontsize=6, bbox_to_anchor=(1.01, 1), loc='upper left')
    fig.tight_layout()
    fig.savefig(config.RESULTS / f'coverage_risk_{exp}.png', dpi=150)
    plt.close(fig)


def append_round(results, name, freeze, note):
    """results/rounds.md is append-only."""
    lines = [f"## {name} (frozen {freeze['frozen_at']})", '', f'Change / reason: {note}', '',
             f"Test set: {results['experiment']}; tag {results['tag']}", '', 'Source SHA-256:', '']
    lines += [f'- {k}: `{v}`' for k, v in freeze['sha256'].items()]
    lines += ['', 'All conditions pooled (%):', '',
              '| arm | F1 | coverage | selective risk | marginal risk | TP | FP | FN |', '|---|---|---|---|---|---|---|---|']
    for arm, table in results['arms'].items():
        r = table['all']
        lines.append(f"| {arm} | {pct(r['F1'])} | {pct(r['coverage'])} | {pct(r['selective_risk'])} | "
                     f"{pct(r['marginal_risk'])} | {r['TP']} | {r['FP']} | {r['FN']} |")
    lines += ['', f'Full tables: results_{name}.json, summary_{name}.md', '', '']
    with open(config.RESULTS / 'rounds.md', 'a', encoding='utf-8') as fh:
        fh.write('\n'.join(lines))
