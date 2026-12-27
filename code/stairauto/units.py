"""Per-timetable TP / FP / FN of every arm (unit = a whole timetable, all its pages), for paired comparisons."""
from . import config, experiment


def timetable_counts(preds, tr, unit, conditions=config.CONDITIONS):
    """{arm: {timetable: {TP, FP, FN}}}; same page counting as experiment.table_for, so the sums are the pooled
    counts."""
    out = {}
    for name, pages in preds.items():
        units = sorted({unit(k[0]) for k in pages if k[2] in conditions}, key=str)
        per = experiment.table_for(pages, tr, None, unit, conditions)[1] if units else []
        out[name] = {str(u): {'TP': c.get('tp', 0), 'FP': c.get('fp', 0), 'FN': c.get('ref', 0) - c.get('tp', 0)}
                     for u, c in zip(units, per)}
    return out
