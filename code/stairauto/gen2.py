"""Round-2 synthetic institutions: a room holds one course at a time (combined classes are the same
course on several pages) and courses repeat weekly. The structure (share of combined room slots and of
courses met twice) copies what was counted on the real dev split, so S is weak evidence for B (R1/R2)."""
import json
import random

from . import config, gen

SHARED = 16 / 562          # room-time slots that appear on several pages (real dev reference)
TWICE = 217 / 287          # (page, course) pairs met exactly twice per week (real dev reference)
SHARE_DRAW, TWICE_DRAW = 0.09, 0.94   # draw probabilities that reproduce SHARED / TWICE in the output


def clashes(pages):
    """(day, row, venue) triples used by two different courses."""
    held, bad = {}, 0
    for events in pages:
        for e in events:
            for r in range(e['row'], e['row'] + e['dur']):
                bad += held.setdefault((e['day'], r, e['venue']), e['course']) != e['course']
    return bad


def institution(split, index, seed_base=config.SEED):
    layout, old = gen.institution(split, index, seed_base)      # same layout and catalogue
    rng = random.Random(seed_base + config.SPLIT_OFFSET[split] + index + 7919)
    courses = sorted({e['course'] for p in old for e in p})
    venues = sorted({e['venue'] for p in old for e in p})
    family = [c for c in courses if any(c in f for f in gen.FAMILIES)]
    rare_c = rng.sample([c for c in courses if c not in family], 2)
    rare_v = rng.sample(venues, 2)
    core_c = [c for c in courses if c not in rare_c]
    core_v = [v for v in venues if v not in rare_v]
    wv = [rng.choice([1, 2, 3, 5]) for _ in core_v]
    days, nrows = layout['days'], layout['nrows']
    held, pages, everything = {}, [], []
    for p in range(config.PAGES):
        occupied, events = set(), []
        target = rng.randint(8, 12)
        menu = rng.sample(core_c, len(core_c))
        tries, taken = 0, 0
        while len(events) < target and tries < 2000:
            tries += 1
            if everything and rng.random() < SHARE_DRAW:          # combined class with an earlier page
                e = rng.choice(everything)
                slots = {(e['day'], r) for r in range(e['row'], e['row'] + e['dur'])}
                if not slots & occupied:
                    occupied |= slots
                    events.append(dict(e, shared=True))
                continue
            course = menu[taken % len(menu)]
            taken += 1
            times = 2 if rng.random() < TWICE_DRAW else 1
            venue = rng.choices(core_v, wv)[0]
            for _ in range(min(times, target - len(events))):
                for _attempt in range(200):
                    day, dur = rng.randrange(days), rng.choice([1, 1, 2, 2, 3])
                    row = rng.randrange(nrows - dur + 1)
                    slots = {(day, r) for r in range(row, row + dur)}
                    room = {(day, r, venue) for r in range(row, row + dur)}
                    if not slots & occupied and not any(held.get(k, course) != course for k in room):
                        # a room already taken by this course means a combined class: keep those rare
                        if any(k in held for k in room):
                            continue
                        occupied |= slots
                        held.update({k: course for k in room})
                        events.append(dict(day=day, row=row, dur=dur, course=course, venue=venue))
                        break
        pages.append(events)
        everything += events
    # entries that occur exactly once in the whole institution (a rare room is never used otherwise)
    slots = [(p, i) for p in range(config.PAGES) for i, e in enumerate(pages[p])
             if not e.get('shared') and not any(o is not e and all(o[k] == e[k] for k in ('day', 'row', 'venue'))
                                                for q in pages for o in q)]
    single = [(p, i) for p, i in slots if sum(o['course'] == pages[p][i]['course'] for o in pages[p]) == 1]
    chosen = rng.sample(single, min(len(single), len(rare_c)))
    chosen += rng.sample([x for x in slots if x not in chosen], len(rare_c) + len(rare_v) - len(chosen))
    for value, (p, i) in zip(rare_c, chosen[:2]):
        pages[p][i]['course'] = value
    for value, (p, i) in zip(rare_v, chosen[2:]):
        pages[p][i]['venue'] = value
    return layout, pages


def generate(split, count, tag, seed_base=config.SEED):
    (config.CACHE / tag / 'images' / split).mkdir(parents=True, exist_ok=True)
    truth, items = {}, []
    for i in range(count):
        layout, pages = institution(split, i, seed_base)
        assert not clashes(pages)
        for p, events in enumerate(pages):
            truth[f'{i}/{p}'] = gen.truth_events(layout, events)
            paths = {c: gen.image_path(split, i, p, c, tag) for c in config.CONDITIONS}
            if not all(q.exists() for q in paths.values()):
                img = gen.render(layout, events, f'Class Timetable {split.upper()}-{i:03d} / Group {p + 1}')
                for c, q in paths.items():
                    gen.degrade(img, c, q)
            items += [(i, p, c, str(q)) for c, q in paths.items()]
    (config.CACHE / tag / f'truth_{split}.json').write_text(json.dumps(truth))
    return items
