"""Synthetic institution / timetable generator. Truth is written to a separate file
that only metrics.py and the dev/calibration labelling step read."""
import json
import random

from PIL import Image, ImageDraw, ImageFilter, ImageFont

from . import config

FONTS = {'arial': 'arial.ttf', 'calibri': 'calibri.ttf', 'times': 'times.ttf',
         'verdana': 'verdana.ttf', 'tahoma': 'tahoma.ttf'}
DAYS = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday']

FAMILIES = [['Chemistry I', 'Chemistry II', 'Chemistry III'], ['Calculus I', 'Calculus II'],
            ['Physics I', 'Physics II'], ['English II', 'English III'],
            ['Accounting I', 'Accounting II'], ['Studio Practice I', 'Studio Practice III'],
            ['Data Science A', 'Data Science B']]
COURSES = ['Database Systems', 'Software Engineering', 'Operating Systems', 'Computer Networks',
           'Discrete Mathematics', 'Human Computer Interaction', 'Web Application Development',
           'Object-Oriented Programming', 'Artificial Intelligence', 'Information Security',
           'Business Statistics', 'Principles of Marketing', 'Organisational Behaviour',
           'Illustration Fundamentals', 'Modern Malaysian Studies', 'Ethnic Relations',
           'Introduction to Cloud Computing', 'Mobile Application Design and Testing',
           'Microeconomics', 'Macroeconomics', 'Industrial Training Seminar', 'Linear Algebra',
           'Mass Communication Theory', 'Integrated Marketing Communications',
           'Fundamentals of Electrical Engineering', 'Numerical Methods', 'Company Law',
           'Project Management', 'Digital Logic Design', 'Public Speaking']
VENUE_PAIRS = [['B101', 'B107'], ['O-2', 'O-3'], ['O-10', 'Q-10'], ['LT1', 'LT7'], ['A201', 'A210'],
               ['DK1', 'DK8'], ['Lab 1', 'Lab 7'], ['S05', 'S50']]
VENUES = ['KS1', 'M001', 'PA5', 'V8', 'R208', 'H3', 'Hall 2', 'Q-5', 'SB8', 'G108', 'IT-3', 'N105',
          'Z11', 'C302', 'E-8', 'Studio 5', 'BK2', 'TR-15']
TIME_STYLES = ['colon', 'colon_stack', 'ampm_stack', 'military', 'dot']


def fmt_time(minutes, style):
    h, m = divmod(minutes, 60)
    if style == 'military':
        return f'{h:02d}{m:02d}'
    if style == 'ampm_stack':
        return f"{(h - 1) % 12 + 1}:{m:02d} {'AM' if h < 12 else 'PM'}"
    if style == 'dot':
        return f'{h:02d}.{m:02d}'
    return f'{h:02d}:{m:02d}'


def institution(split, index, seed_base=config.SEED):
    """Catalogue, layout and PAGES timetables of one institution (deterministic)."""
    rng = random.Random(seed_base + config.SPLIT_OFFSET[split] + index)
    family = rng.choice(FAMILIES)
    courses = list(family) + rng.sample(COURSES, 16 - len(family))
    pair = rng.choice(VENUE_PAIRS)
    o_pair = ['O-2', 'O-3'] if 'O-2' not in pair else ['O-10', 'Q-10']
    venues = list(dict.fromkeys(pair + o_pair + rng.sample(VENUES, 8)))
    core_c, rare_c = courses[:len(family)] + courses[len(family):14], courses[14:]
    core_v, rare_v = venues[:10], venues[10:12]
    wc = [rng.choice([1, 2, 3, 5]) for _ in core_c]
    wv = [rng.choice([1, 2, 3, 5]) for _ in core_v]
    days = rng.choice([5, 5, 6])
    step = rng.choice([60, 60, 60, 90])
    nrows = 10 if step == 60 else 7
    layout = dict(font=rng.choice(sorted(FONTS)), size=rng.randint(17, 20), days=days, nrows=nrows,
                  step=step, first=rng.choice([420, 480, 510]), time_style=rng.choice(TIME_STYLES),
                  colw=rng.randint(196, 232), rowh=rng.randint(84, 94), timew=rng.randint(140, 165),
                  day_style=rng.choice(['full', 'upper', 'abbr']),
                  fill=rng.choice([(255, 255, 255), (232, 240, 255), (255, 244, 224), (232, 248, 232)]),
                  line=rng.choice([(30, 30, 30), (80, 80, 80), (60, 60, 110)]),
                  lw=rng.choice([2, 3]), margin=rng.randint(20, 40))
    pages = []
    for _ in range(config.PAGES):
        occupied = set()
        events = []
        target = rng.randint(8, 12)
        while len(events) < target:
            day = rng.randrange(days)
            dur = rng.choice([1, 1, 2, 2, 3])
            row = rng.randrange(nrows - dur + 1)
            slots = {(day, r) for r in range(row, row + dur)}
            if slots & occupied:
                continue
            occupied |= slots
            events.append(dict(day=day, row=row, dur=dur,
                               course=rng.choices(core_c, wc)[0], venue=rng.choices(core_v, wv)[0]))
        pages.append(events)
    # Entries that occur exactly once in the whole institution.
    slots = [(p, e) for p in range(config.PAGES) for e in range(len(pages[p]))]
    chosen = rng.sample(slots, len(rare_c) + len(rare_v))
    for value, (p, e) in zip(rare_c, chosen[:len(rare_c)]):
        pages[p][e]['course'] = value
    for value, (p, e) in zip(rare_v, chosen[len(rare_c):]):
        pages[p][e]['venue'] = value
    return layout, pages


def wrap(text, font, width):
    lines, cur = [], ''
    for word in text.split():
        cand = (cur + ' ' + word).strip()
        if cur and font.getlength(cand) > width:
            lines.append(cur)
            cur = word
        else:
            cur = cand
    return lines + [cur]


def render(layout, events, title):
    L = layout
    font = ImageFont.truetype(FONTS[L['font']], L['size'])
    m, tw, cw, rh, hh = L['margin'], L['timew'], L['colw'], L['rowh'], 40
    top = m + 40
    width = m * 2 + tw + cw * L['days']
    height = top + hh + rh * L['nrows'] + m
    img = Image.new('RGB', (width, height), 'white')
    d = ImageDraw.Draw(img)
    black = (10, 10, 10)
    d.text((m, m), title, font=font, fill=black)

    def x(c):
        return m if c == 0 else m + tw + cw * (c - 1)

    def y(r):
        return top + hh + rh * r

    def centred(lines, x0, y0, x1, y1, f):
        lh = f.size * 1.35
        yy = (y0 + y1 - lh * len(lines)) / 2
        for line in lines:
            d.text(((x0 + x1 - f.getlength(line)) / 2, yy), line, font=f, fill=black)
            yy += lh

    d.rectangle([x(0), top, width - m, height - m], outline=L['line'], width=L['lw'])
    for c in range(1, L['days'] + 1):
        d.line([x(c), top, x(c), height - m], fill=L['line'], width=L['lw'])
        name = DAYS[c - 1]
        name = name.upper() if L['day_style'] == 'upper' else name[:3] if L['day_style'] == 'abbr' else name
        centred([name], x(c), top, x(c) + cw, top + hh, font)
    covered = {(e['day'], r) for e in events for r in range(e['row'] + 1, e['row'] + e['dur'])}
    for r in range(L['nrows'] + 1):
        d.line([x(0), y(r), x(1), y(r)], fill=L['line'], width=L['lw'])
        for c in range(L['days']):
            if (c, r) not in covered:
                d.line([x(c + 1), y(r), x(c + 1) + cw, y(r)], fill=L['line'], width=L['lw'])
    for r in range(L['nrows']):
        a = L['first'] + L['step'] * r
        s, e = fmt_time(a, L['time_style']), fmt_time(a + L['step'], L['time_style'])
        style = L['time_style']
        lines = [s, e] if style.endswith('stack') else [f'{s} - {e}' if style == 'dot' else f'{s}-{e}']
        centred(lines, x(0), y(r), x(1), y(r + 1), font)
    for ev in events:
        x0, y0 = x(ev['day'] + 1), y(ev['row'])
        x1, y1 = x0 + cw, y0 + rh * ev['dur']
        pad = L['lw'] + 1
        d.rectangle([x0 + pad, y0 + pad, x1 - pad, y1 - pad], fill=L['fill'])
        f, size = font, L['size']
        lines = wrap(ev['course'], f, cw - 16)
        while len(lines) > 2 and size > 12:
            size -= 1
            f = ImageFont.truetype(FONTS[L['font']], size)
            lines = wrap(ev['course'], f, cw - 16)
        centred(lines + [ev['venue']], x0, y0, x1, y1, f)
    return img


def degrade(img, condition, path):
    if condition == 'blur':
        img = img.filter(ImageFilter.GaussianBlur(1.5))
    elif condition == 'half':
        img = img.resize((img.width // 2, img.height // 2), Image.LANCZOS)
    if condition == 'jpeg40':
        img.save(path, quality=40)
    else:
        img.save(path)


def image_path(split, inst, page, condition, tag):
    ext = 'jpg' if condition == 'jpeg40' else 'png'
    return config.CACHE / tag / 'images' / split / f'{inst:03d}_{page}_{condition}.{ext}'


def truth_events(layout, events):
    out = []
    for e in events:
        start = layout['first'] + layout['step'] * e['row']
        end = start + layout['step'] * e['dur']
        out.append({'course': e['course'], 'weekday': e['day'] + 1,
                    'start': f'{start // 60:02d}:{start % 60:02d}',
                    'end': f'{end // 60:02d}:{end % 60:02d}', 'venue': e['venue']})
    return out


def generate(split, count, tag, seed_base=config.SEED):
    """Render images and write truth_<split>.json. Returns list of (inst, page, condition, path)."""
    (config.CACHE / tag / 'images' / split).mkdir(parents=True, exist_ok=True)
    truth, items = {}, []
    for i in range(count):
        layout, pages = institution(split, i, seed_base)
        for p, events in enumerate(pages):
            truth[f'{i}/{p}'] = truth_events(layout, events)
            paths = {c: image_path(split, i, p, c, tag) for c in config.CONDITIONS}
            if not all(q.exists() for q in paths.values()):
                img = render(layout, events, f'Class Timetable {split.upper()}-{i:03d} / Group {p + 1}')
                for c, q in paths.items():
                    degrade(img, c, q)
            items += [(i, p, c, str(q)) for c, q in paths.items()]
    (config.CACHE / tag / f'truth_{split}.json').write_text(json.dumps(truth))
    return items
