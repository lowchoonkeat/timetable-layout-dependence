"""Round 10: selector, repair and wide-input adapter. Synthetic data, no OCR; the last test reads cached development
observations (strings are compared, never printed) and is skipped when the cache is absent."""
import json
import tempfile
import unittest
from pathlib import Path

from stairauto import arms2, config, select_s, teacher_fix, wide_input, wide_synth

CFG = {'group': 'batch', 'terms': 'EUSDRK'}


def record(page, col, r0, value):
    return {'page': (page, 0), 'cond': 'clean', 'col': col, 'r0': r0, 'r1': r0 + 1, 'n': 0, 'slots': {}, 'value': value}


def timetable():
    """Cells with a course on top (CM), a room at the bottom (CB) and a person in the middle (MM)."""
    courses = ['Linear Algebra', 'Data Structures', 'Operating Systems', 'Human Values']
    people = ['Alpha Person', 'Beta Person', 'Gamma Person', 'Delta Person']
    rooms = ['R-101', 'R-102', 'R-103']
    records = []
    for page in range(6):
        for n in range(6):
            k = (page + n) % 4
            records.append(record(page, n % 3, n, {'CM': courses[k], 'MM': people[k], 'CB': rooms[(page + 2 * n) % 3]}))
    return records


ROOM = {'course': 'CM', 'venue': 'CB', 'teacher': ('MM',)}
PERSON = {'course': 'CM', 'venue': 'MM', 'teacher': ('CB',)}


class Selector(unittest.TestCase):
    def run_select(self, m4, h, cfg=CFG, where=None):
        records = timetable()
        n = len(records)
        props = {'M4': m4 if isinstance(m4, list) else [m4] * n, 'H': h if isinstance(h, list) else [h] * n}
        return records, select_s.select(records, props, where or [0] * n, cfg)

    def test_rooms_beat_people_either_way(self):
        for m4, h, winner in ((ROOM, PERSON, 'M4'), (PERSON, ROOM, 'H')):
            _, (best, source, decisions) = self.run_select(m4, h)
            self.assertEqual(decisions[0]['chosen'], winner)
            self.assertTrue(all(x == ROOM for x in best))

    def test_tie_goes_to_the_pipeline(self):
        _, (_, source, decisions) = self.run_select(ROOM, ROOM)
        self.assertEqual(decisions[0]['chosen'], 'M4')

    def test_fallback_and_withhold(self):
        partial = [ROOM] * 30 + [None] * 6
        _, (best, source, _) = self.run_select(PERSON, partial)
        self.assertEqual(sum(x is None for x in best), 6)
        _, (best, source, _) = self.run_select(PERSON, partial, {**CFG, 'fallback': True})
        self.assertEqual(source[-6:], ['M4'] * 6)
        _, (best, _, decisions) = self.run_select(PERSON, PERSON, {**CFG, 'withhold': 0.9})
        self.assertIsNone(decisions[0]['chosen'])
        self.assertTrue(all(x is None for x in best))

    def test_templates_are_decided_separately(self):
        records = timetable()
        where = [0] * 18 + [1] * 18
        m4 = [ROOM] * 18 + [PERSON] * 18
        h = [PERSON] * 18 + [ROOM] * 18
        best, source, decisions = select_s.select(records, {'M4': m4, 'H': h}, where, {**CFG, 'group': 'template'})
        self.assertEqual([d['chosen'] for d in decisions], ['M4', 'H'])
        self.assertTrue(all(x == ROOM for x in best))


def cell(course_lines, other):
    lines = [*course_lines, 'R-101']
    return {'win': {v: list(lines) for v in ('x2', 'x3sharp', 'bin')},
            'rec': {m: [[x, 1.0, 1.0] for x in lines] for m in ('ppv4', 'env5')},
            'other': [[text, True] for text in other]}


def obs(cells):
    return [{'inst': 0, 'page': 0, 'condition': 'clean', 'events': cells}]


class Repair(unittest.TestCase):
    def test_course_part_is_not_a_teacher(self):
        cells = [cell([''], ['Mathematics Seven', 'Alpha Person'])] * 3       # wrapped course part as a centred line
        cells += [cell(['Engineering Mathematics Seven'], ['Alpha Person'])] * 3
        o = obs(cells)
        part, person = arms2.bare('Mathematics Seven'), arms2.bare('Alpha Person')
        self.assertIn(part, arms2.teacher_strings(o))
        kept = teacher_fix.teacher_strings(o)
        self.assertNotIn(part, kept)
        self.assertIn(person, kept)

    def test_real_teachers_stay(self):
        cells = [cell(['Linear Algebra'], ['Alpha Person'])] * 4 + [cell(['Linear Algebra Alpha Person'], [])] * 2
        cells += [cell(['Data Structures'], ['Beta Person'])] * 4
        o = obs(cells)
        self.assertEqual(teacher_fix.teacher_strings(o), arms2.teacher_strings(o))


def labels(texts):
    return [{'box': (i * 100, 0, i * 100 + 90, 40), 'col': i, 'r0': 0, 'r1': 0, 'sharp': 1.0,
             'lines': [[i * 100, 0, i * 100 + 80, 30] if t else None],
             'win': {v: [t] for v in ('x2', 'x3sharp', 'bin')},
             'rec': {m: [[t, 1.0, 1.0]] for m in ('ppv4', 'env5')}} for i, t in enumerate(texts)]


def texts(cells):
    return [c['win']['x2'][0] for c in cells]


class WideInput(unittest.TestCase):
    def test_start_only(self):
        t = labels(['08:00', '09:30', '11:00', '12:30'])
        self.assertTrue(wide_input.single_headers(t))
        self.assertEqual(texts(wide_input.ranged_times(t)),
                         ['08:00 - 09:30', '09:30 - 11:00', '11:00 - 12:30', '12:30 - 14:00'])

    def test_bare_hours_and_bare_ranges(self):
        t = labels(['10', '11', '12', '1', '2'])
        self.assertTrue(wide_input.single_headers(t))
        self.assertEqual(texts(wide_input.ranged_times(t))[-3:], ['12:00 - 13:00', '13:00 - 14:00', '14:00 - 15:00'])
        t = labels(['8-9', '9-10', '10-11', '11-12', '12-1', '1-2'])
        self.assertTrue(wide_input.single_headers(t))
        self.assertEqual(texts(wide_input.ranged_times(t))[-2:], ['12:00 - 13:00', '13:00 - 14:00'])

    def test_ordinary_headers_do_not_trigger(self):
        for row in (['08:00 - 09:00', '09:00 - 10:00', '10:00 - 11:00'], ['8.30-9.30 am', '9.30-10.30 am', '2-3 pm'],
                    ['0800-0900', '0900-1000', '1000-1100'], ['Room', 'Name', 'Total']):
            self.assertFalse(wide_input.single_headers(labels(row)), row)

    def test_period_numbers_do_not_trigger(self):
        self.assertFalse(wide_input.single_headers(labels(['1', '2', '3', '4', '5'])))
        two = labels(['1', '2', '3', '4'])
        for c in two:                              # a period number above a range that could not be read
            c['lines'] = c['lines'] * 2                # two printed lines
            c['win'] = {v: [t[0], '9:30-50:30'] for v, t in c['win'].items()}
            c['rec'] = {m: [t[0], ['9:30-50:30', 1.0, 1.0]] for m, t in c['rec'].items()}
        self.assertFalse(wide_input.single_headers(two))

    def test_transposed_trigger(self):
        day = labels(['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday'])
        clock = labels(['08:00 - 09:00', '09:00 - 10:00', '10:00 - 11:00'])
        self.assertTrue(wide_input.transposed({'layout_ok': True, 'times': day, 'header': clock}))
        self.assertFalse(wide_input.transposed({'layout_ok': True, 'times': clock, 'header': day}))

    def test_untriggered_observation_is_the_same_object(self):
        o = {'layout_ok': True, 'path': 'x', 'times': labels(['08:00 - 09:00'] * 3),
             'header': labels(['Monday', 'Tuesday', 'Wednesday']), 'events': []}
        def never(path):
            raise AssertionError('read again')
        self.assertIs(wide_input.adapt([o], never)[0], o)

    def test_transposed_geometry(self):
        from stairauto import defill_i8, layout
        events = [{'course': 'Linear Algebra', 'venue': 'R-101', 'weekday': d, 'start': s, 'end': e}
                  for d, s, e in ((1, '08:00', '09:00'), (2, '09:00', '11:00'), (3, '08:00', '09:00'),
                                  (4, '11:00', '12:00'), (5, '12:00', '13:00'))]
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'p.png'
            truth = wide_synth.render(events, 'transposed', path)
            found = wide_input.analyse_transposed(layout.read_gray(str(path)), defill_i8.read_rgb(str(path)))[0]
        self.assertEqual(len(found['events']), len(truth))
        got = sorted((e['col'] + 1, e['r0'], e['r1']) for e in found['events'])
        want = sorted((x['weekday'], int(x['start'][:2]) - 8, int(x['end'][:2]) - 8) for x in truth)
        self.assertEqual(got, want)

    def test_development_observations_are_untouched(self):
        files = [p for name in ('h_dev', 'h_final', 'ext_tarumt202601_i8', 'ext_bahria2026_i8', 'ext_smoke_i8_dsu')
                 for p in sorted((config.CACHE / 'auto_i8' / name).glob('raw_*.json'))]
        if not files:
            self.skipTest('no cached observations (set STAIR_AUTO_CACHE)')
        def never(path):
            raise AssertionError('a development page was taken for a transposed grid')
        pages = 0
        for f in files:
            raw = json.loads(f.read_text(encoding='utf-8'))
            out = wide_input.adapt(raw, never)
            pages += len(raw)
            self.assertEqual(sum(a is not b for a, b in zip(raw, out)), 0, f'{f.parent.name}/{f.name}')
        print(f'\n  {pages} cached page images unchanged by the adapter')


if __name__ == '__main__':
    unittest.main()
