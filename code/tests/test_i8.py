"""Round 8: grid, slot labels, roles per cell template. All strings and names are made up."""
import itertools
import random
import unittest

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from stairauto import data8, layout_auto, layout_i8, parse, roles_i8

FONT = ImageFont.truetype('arial.ttf', 16)


def grid_image(columns=28, width=2339, height=1654, col=66, footer=True):
    """Narrow half-hour header cells (below 3% of the page width), day rows, one lesson per row."""
    img = Image.new('L', (width, height), 255)
    d = ImageDraw.Draw(img)
    x0, day, top, head, row = 40, 270, 150, 150, 180
    xs = [x0, x0 + day] + [x0 + day + col * i for i in range(1, columns + 1)]
    ys = [top, top + head] + [top + head + row * i for i in range(1, 7)]
    for y in ys:
        d.line([(x0, y), (xs[-1], y)], fill=0, width=3)
    for x in xs:
        d.line([(x, ys[0]), (x, ys[-1])], fill=0, width=3)
    for i in range(columns):
        d.text((xs[i + 1] + 8, top + 20), f'{8 + i // 2}', font=FONT, fill=0)
    for r, name in enumerate(('Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat')):
        d.text((x0 + 60, ys[r + 1] + 80), name, font=FONT, fill=0)
        a = 1 + 3 * r                                  # a lesson of four columns: no vertical lines inside
        d.rectangle([xs[a] + 2, ys[r + 1] + 3, xs[a + 4] - 2, ys[r + 2] - 3], fill=255)
        d.text((xs[a] + 60, ys[r + 1] + 70), 'ABCD1234', font=FONT, fill=0)
    if footer:
        d.rectangle([x0, ys[-1] + 4, xs[-1], ys[-1] + 30], outline=0, width=2)
    return np.array(img)


class Grid(unittest.TestCase):
    def test_narrow_header_cells_are_the_header(self):
        gray = grid_image()
        old = layout_auto.grid(gray)          # the page-width minimum loses the header
        self.assertTrue(old is None or min(b[1] for b in old[0]) > 300)
        header, days, events = layout_i8.grid(gray)
        self.assertEqual((len(header), len(days)), (28, 6))
        self.assertLess(max(b[1] for b in header), 200)
        self.assertTrue(all(b[1] > header[0][3] - 20 for b in events))

    def test_half_scale(self):
        gray = np.array(Image.fromarray(grid_image()).resize((1169, 827), Image.LANCZOS))
        header, days, _ = layout_i8.grid(gray)
        self.assertEqual((len(header), len(days)), (28, 6))


class Labels(unittest.TestCase):
    def test_marked_ranges(self):
        for text, want in (('8-8.30am', (480, 510)), ('12-12.30pm', (720, 750)), ('11.30-12noon', (690, 720)),
                           ('3.30-4 pm', (930, 960)), ('1-1.30pm', (780, 810)), ('8.30- 9pm', (1230, 1260)),
                           ('11-12.30pm', (660, 750))):
            self.assertEqual(roles_i8.marked_range(text), want, text)
        for text in ('08:00', '8:00-9:00', 'Room 12-3', '2024-25 pm2'):
            self.assertIsNone(roles_i8.marked_range(text), text)

    def test_mark_wins_over_the_twelve_hour_lines(self):
        self.assertEqual(roles_i8.read_label(['8-8.30pm', '08:00', '08:30']), ((1200, 1230), True))
        self.assertEqual(roles_i8.read_label(['', '01:00', '01:30']), ((780, 810), False))

    def test_order_only_for_unmarked(self):
        got = roles_i8.in_order([((1170, 1200), True), ((480, 510), False), ((540, 570), False)])
        self.assertEqual(got, [(1170, 1200), (1200, 1230), (1260, 1290)])
        morning = [((480, 510), False), ((510, 540), False), ((780, 810), False)]
        self.assertEqual(roles_i8.in_order(morning), [v for v, _ in morning])
        self.assertEqual(roles_i8.in_order([((1140, 1170), False), ((660, 690), False)])[1], (660, 690))


ROOMS = ['Z901', 'Z902', 'B201', 'Z903A', 'DK 0', 'TA999', 'Z905', 'Z906']
PEOPLE = ['Lim AB', 'Tan CD', 'Chong Ee', 'Wong FG', 'Ng Hi', 'Lee JK', 'Goh LM', 'Chin Nop', 'Yap QR', 'Foo ST',
          'Ooi UV', 'Teh WX']         # six lecturers, six tutors
COURSES = [f'{p}{n}(L)' for p, n in zip(['BXAA', 'BXBB', 'BXCC', 'BXDD'] * 3,
                                     range(1013, 1013 + 12 * 110, 110))]


def timetable(layouts, pages=12, seed=1, share=None):
    """records as layout_auto.cell_values gives them. layouts: list of {field: slot}; a lesson is taught in one
    of them at random; a course keeps its teacher and room on every page of its page set."""
    rng = random.Random(seed)
    lessons = [(c, ROOMS[i % 4], PEOPLE[i % 6], i % 5, i) for i, c in enumerate(COURSES)]   # rooms serve three courses
    records = []
    for p in range(pages):
        for c, room, person, col, i in lessons:
            if (p + i) % 3 == 0:
                continue
            for again in range(2):          # the same course twice on a page: lecture and tutorial
                lay = rng.choices(layouts, weights=share)[0] if share else rng.choice(layouts)
                room_now = room if not again else rng.choice(ROOMS[4:])     # tutorials: any small room
                who = person if not again else PEOPLE[6 + (i + p % 2) % 6]           # tutors differ from lecturers
                value = {lay['course']: c, lay['venue']: room_now, lay['teacher']: who}
                records.append({'page': (p, 0), 'cond': 'clean', 'col': (col + again) % 5, 'r0': i % 4 * 2,
                                'r1': i % 4 * 2 + 2, 'n': len(records), 'slots': {s: [0] for s in value},
                                'value': value})
    return records


NARROW = {'course': 'CT', 'teacher': 'CM', 'venue': 'CB'}       # teacher in the middle, room at the bottom
WIDE = {'course': 'CM', 'venue': 'LB', 'teacher': 'RB'}         # room bottom left, teacher bottom right


class Roles(unittest.TestCase):
    def check(self, records, layouts):
        best, info = roles_i8.assign(records, 0.10)
        for r, x in zip(records, best):
            lay = next(l for l in layouts if set(l.values()) == set(r['value']))
            self.assertIsNotNone(x, info['templates'])
            self.assertEqual((x['course'], x['venue'], x['teacher']),
                             (lay['course'], lay['venue'], (lay['teacher'],)), info['templates'])
        return info

    def test_mixed_narrow_and_wide_cells(self):
        records = timetable([NARROW, WIDE])
        info = self.check(records, [NARROW, WIDE])
        self.assertEqual(len(info['templates']), 2)
        # one assignment for all cells cannot do this: no venue slot covers 60% of the cells
        table, _ = layout_auto.assignments(records)
        self.assertEqual(table, [])

    def test_unbalanced_templates(self):
        self.check(timetable([NARROW, WIDE], share=[0.2, 0.8]), [NARROW, WIDE])

    def test_fixed_places_stay_as_before(self):
        lay = {'course': 'CM', 'venue': 'LT', 'teacher': 'RB'}
        records = timetable([lay])
        self.check(records, [lay])
        table, _ = roles_i8.evidence(records)
        old, lead = layout_auto.choose(table, roles_i8.TERMS)
        best, info = roles_i8.assign(records, 0.10)
        self.assertEqual(best[0], old)
        self.assertAlmostEqual(info['margin'], lead)

    def test_missing_teacher_joins_the_full_template(self):
        records = timetable([NARROW])
        for r in records[::7]:
            del r['value'][NARROW['teacher']]
        seeds, where = roles_i8.templates(records)
        self.assertEqual((seeds, set(where)), ([frozenset(NARROW.values())], {0}))

    def test_rare_unrelated_pattern_is_withheld(self):
        records = timetable([NARROW])
        records += [{**records[0], 'value': {'LT': 'x', 'RT': 'y'}, 'slots': {}}] * 3
        seeds, where = roles_i8.templates(records)
        self.assertEqual(where[-3:], [None] * 3)


class Direction(unittest.TestCase):
    def records(self):
        """Six classes share one course at one time, each with its own tutor and room."""
        out = []
        for page in range(6):
            for slot, course in enumerate(('AA101', 'BB202', 'CC303')):
                out.append({'page': (page, 0), 'cond': 'clean', 'col': 0, 'r0': 2 * slot, 'r1': 2 * slot + 2,
                            'value': {'CM': course, 'LB': f'R{page}{slot}', 'RB': f'{PEOPLE[page]}{slot}'}})
        return out

    def test_parallel_classes_tell_course_from_teacher(self):
        right = roles_i8.direction(self.records(), 'CM', ('RB',))
        swapped = roles_i8.direction(self.records(), 'RB', ('CM',))
        self.assertGreater(right, 0.9)
        self.assertLess(swapped, 0.55)
        self.assertEqual(roles_i8.direction(self.records(), 'CM', ()), 0.5)


class Split(unittest.TestCase):
    def test_devT_calT(self):
        data = data8.Data8(lambda *a: None)
        dev, cal = {data.group[p] for p in data.devT}, {data.group[p] for p in data.calT}
        self.assertFalse(dev & cal)
        self.assertEqual((len(dev), len(cal), len(data.devT) + len(data.calT)), (51, 49, 432))
        self.assertFalse(any('202601' in g for g in dev | cal))


if __name__ == '__main__':
    unittest.main()
