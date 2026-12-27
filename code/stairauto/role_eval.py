"""Evaluation side only: which position slot really holds the course and the venue (from the reference)."""
from collections import Counter

from .confusion import distance, skeleton


def true_slots(records, truths):
    """records: layout_auto.cell_values; truths: reference event (or None) per record.
    -> (course slot, venue slot): the slot whose text is closest to the reference in most cells."""
    out = []
    for field in ('course', 'venue'):
        votes = Counter()
        for r, t in zip(records, truths):
            if t is None:
                continue
            want = skeleton(t[field])
            scored = [(distance(skeleton(v), want) / max(1, len(want)), s) for s, v in r['value'].items() if v]
            if scored and min(scored)[0] < 0.5:
                votes[min(scored)[1]] += 1
        out.append(votes.most_common(1)[0][0] if votes else None)
    return tuple(out)
