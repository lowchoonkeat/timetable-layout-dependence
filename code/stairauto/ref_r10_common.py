"""Evaluation side only (round 10): helpers shared by the four ref_r10_* reference readers. PDF text layer and ruling
only; no OCR, no method output, no method module. NOT verified gold."""
import os
import random
import re
from collections import Counter

import pymupdf

DAYS = {'mo': 1, 'tu': 2, 'we': 3, 'th': 4, 'fr': 5, 'sa': 6, 'su': 7}
DAY = re.compile(r'(mo|tu|we|th|fr|sa|su)(n|e|d|u|r|i|t|s|day|nday|sday|esday|dnesday|rsday|ursday|iday|urday)*', re.I)
CLOCK = re.compile(r'(\d{1,2}):(\d\d)\s*([ap])m', re.I)


def day_of(text):
    t = text.strip()
    return DAYS[t[:2].lower()] if DAY.fullmatch(t) else None


def tidy(text):
    return ' '.join(text.split())


def minutes(m):
    """match of CLOCK -> minutes after midnight"""
    return (int(m[1]) % 12 + (12 if m[3].lower() == 'p' else 0)) * 60 + int(m[2])


def hhmm(v):
    return f'{v // 60:02d}:{v % 60:02d}'


def text_lines(page):
    out = []
    for b in page.get_text('dict')['blocks']:
        for l in b.get('lines', []):
            spans = [s for s in l['spans'] if s['text'].strip()]
            if spans:
                out.append({'box': l['bbox'], 'spans': spans, 'text': ''.join(s['text'] for s in l['spans'])})
    return out


def inside(box, line, slack=0.0):
    x, y = (line['box'][0] + line['box'][2]) / 2, (line['box'][1] + line['box'][3]) / 2
    return box[0] - slack <= x <= box[2] + slack and box[1] - slack <= y <= box[3] + slack


def words_of(paths):
    words = set()
    for p in paths:
        with pymupdf.open(p) as doc:
            for page in doc:
                words.update(w[4].strip('();,').lower() for w in page.get_text('words'))
    return words


def join(texts, words, notes=None):
    """Lines of one wrapped field: a space between lines, none if the two halves form a word printed whole elsewhere."""
    if not texts:
        return ''
    out = texts[0]
    for prev, line in zip(texts, texts[1:]):
        glue = ' '
        if prev[-1:].isalnum() and line[:1].isalnum():
            half = re.split(r'[\s();,]', prev)[-1]
            first = re.split(r'[\s();,]', line)[0]
            if (half + first).lower() in words and not (half.lower() in words and first.lower() in words):
                glue = ''
                if notes is not None:
                    notes.append('word_broken')
        out = out + glue + line
    return tidy(out)


def new_page():
    return {'title': '', 'events': [], 'excluded': [], 'notes': [], 'cells': 0, 'break4': 0, 'break6': 0}


def event(course, venue, day, start, end, box, notes):
    return {'course': course, 'weekday': day, 'start': hhmm(start), 'end': hhmm(end), 'venue': venue,
            'box': [round(v, 1) for v in box], 'flags': notes}


def key_of(events):
    return tuple(sorted((e['course'], e['venue'], e['weekday'], e['start'], e['end']) for e in events))


def finish(records, cap=120, seed=0):
    """records: [(file, page number, full page text, record)] in file order. Drops exact duplicate pages (same text
    apart from the 'Page n, published ...' footer) and, above `cap` pages with events, draws `cap` of them (seed 0).
    -> (pages {pid: record}, info)"""
    seen, keep, dup = set(), [], []
    for f, n, text, r in records:
        k = tidy(re.sub(r'(Page \d+, )?[Pp]ublished [^\n]*', '', text))
        if k in seen:
            dup.append(f'{f}:{n}')
            continue
        seen.add(k)
        keep.append({**r, 'file': f, 'page': n})
    with_events = [r for r in keep if r['events']]
    drawn = with_events
    if len(with_events) > cap:
        idx = sorted(random.Random(seed).sample(range(len(with_events)), cap))
        drawn = [with_events[i] for i in idx]
    same = Counter(key_of(r['events']) for r in drawn)
    info = {'pages_read': len(records), 'exact_duplicate_pages_dropped': dup, 'pages_without_events': len(keep) - len(with_events),
            'pages_with_events_before_draw': len(with_events), 'pages_drawn': len(drawn),
            'drawn': [f"{r['file']}:{r['page']}" for r in drawn] if len(with_events) > cap else None,
            'pages_with_the_same_events_as_an_earlier_page': sum(v - 1 for v in same.values())}
    return {i: r for i, r in enumerate(drawn)}, info


def counts(pages, info, unit_of):
    ev = [e for r in pages.values() for e in r['events']]
    cells = sum(r['cells'] for r in pages.values())
    ex = Counter(x[0] for r in pages.values() for x in r['excluded'])
    b4, b6 = sum(r['break4'] for r in pages.values()), sum(r['break6'] for r in pages.values())
    return {**info, 'event_cells': cells, 'events_with_room': len(ev), 'excluded': dict(ex),
            'break_whole_slot_span': b4, 'break_one_event_per_cell': b6,
            'break_share': round((b4 + b6) / cells, 4) if cells else 0,
            'units': len({unit_of(r) for r in pages.values()}),
            'notes': dict(Counter(n for r in pages.values() for e in r['events'] for n in e['flags']))}
