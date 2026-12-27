import ast
import copy
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from stairauto import arms, config, gate, parse  # noqa: E402
from stairauto.confusion import compatible, distance  # noqa: E402


def event(course, venue, day=1, start='09:00', end='10:00'):
    return dict(course=course, venue=venue, weekday=day, start=start, end=end)


class CRC(unittest.TestCase):
    def setUp(self):
        # 100 institutions, 10 reference events each; institution k has one wrong event of score k/100
        self.per = [([k / 100, 5.0], [True, False], 10) for k in range(100)]

    def test_formula(self):
        for alpha in (0.02, 0.05):
            t = gate.crc_threshold(self.per, alpha)
            n = len(self.per)
            bound = lambda th: n / (n + 1) * gate.institution_losses(self.per, th).mean() + 1 / (n + 1)
            self.assertLessEqual(bound(t), alpha)
            below = max(s for scores, w, _ in self.per for s, bad in zip(scores, w) if bad and s < t)
            self.assertGreater(bound(below), alpha)  # widest admissible threshold

    def test_too_few_institutions_accepts_nothing(self):
        self.assertEqual(gate.crc_threshold(self.per[:10], 0.02), float('inf'))

    def test_loss_monotone_and_clipped(self):
        losses = [gate.institution_losses(self.per, t).mean() for t in (0, .3, .6, 1.1)]
        self.assertEqual(losses, sorted(losses, reverse=True))
        self.assertEqual(gate.institution_losses([([1, 1, 1], [True] * 3, 1)], 0)[0], 1.0)


class Confusion(unittest.TestCase):
    def test_confusions_are_cheap(self):
        self.assertLess(distance('Chemistry I', 'Chemistry |'), 0.5)
        self.assertLess(distance('O-2', '0-2'), 0.5)
        self.assertLess(distance('Learning', 'Leaming'), 0.5)
        self.assertTrue(compatible('Chemistry |', 'Chemistry I', 'course'))
        self.assertTrue(compatible('0-2', 'O-2', 'venue'))
        self.assertTrue(compatible('BIOI', 'B101', 'venue'))

    def test_legitimate_neighbours_never_merge(self):
        for a, b, f in [('Chemistry I', 'Chemistry II', 'course'), ('Chemistry II', 'Chemistry III', 'course'),
                        ('Calculus I', 'Calculus II', 'course'), ('Data Science A', 'Data Science B', 'course'),
                        ('Chemistry', 'Chemistry I', 'course'), ('B101', 'B107', 'venue'), ('O-2', 'O-3', 'venue'),
                        ('O-10', 'Q-10', 'venue'), ('Lab 1', 'Lab 7', 'venue'), ('S05', 'S50', 'venue'),
                        ('A201', 'A210', 'venue'), ('LT1', 'LT7', 'venue')]:
            self.assertFalse(compatible(a, b, f), (a, b))
            self.assertFalse(compatible(b, a, f), (b, a))


class Constraints(unittest.TestCase):
    def test_t01(self):
        self.assertEqual(arms.constraints([event('a', 'b', start='10:00', end='09:00')]), [False])
        self.assertEqual(arms.constraints([event('a', 'b')]), [True])

    def test_c01(self):
        overlap = [event('a', 'b', end='11:00'), event('c', 'd', start='10:00', end='12:00'),
                   event('e', 'f', day=2)]
        self.assertEqual(arms.constraints(overlap), [False, False, True])
        self.assertEqual(arms.constraints([event('a', 'b'), event('c', 'd', start='10:00', end='11:00')]),
                         [True, True])

    def test_time_parsing(self):
        self.assertEqual(parse.parse_times('08.00 - 09.00'), (480, 540))
        self.assertEqual(parse.parse_times('O8:OO-O9:3O'), (480, 570))
        self.assertEqual(parse.parse_times('12:00 PM 1:00 PM'), (720, 780))
        self.assertEqual(parse.parse_times('0800-0900'), (480, 540))


class Leakage(unittest.TestCase):
    """Prediction code must not import the generator or metrics, nor read truth files."""

    def test_static(self):
        root = config.ROOT / 'stairauto'
        for name in ('arms.py', 'layout.py', 'layout_real.py', 'readers.py', 'parse.py', 'confusion.py', 'gate.py', 'vlm.py', 'vlm_events.py'):
            src = (root / name).read_text(encoding='utf-8')
            imported = set()
            for node in ast.walk(ast.parse(src)):
                if isinstance(node, ast.ImportFrom):
                    imported |= {node.module or ''} | {a.name for a in node.names}
                if isinstance(node, ast.Import):
                    imported |= {a.name for a in node.names}
            self.assertFalse(imported & {'gen', 'metrics', 'experiment', 'realtruth', 'source_real', 'pymupdf', 'fitz'}, name)
            self.assertNotIn('truth_', src, name)
            self.assertNotIn('get_text', src, name)

    def test_features_ignore_extra_truth_keys(self):
        cell = {'col': 0, 'r0': 0, 'r1': 1, 'sharp': 1.0, 'lines': [[0, 0, 9, 9], [0, 10, 9, 19]],
                'win': {v: ['Physics I', 'B101'] for v in config.WIN_VIEWS},
                'rec': {m: [['Physics I', .9, .9], ['B101', .9, .9]] for m in config.REC_MODELS}}
        one = lambda t: {'col': 0, 'lines': [], 'win': {v: [t] for v in config.WIN_VIEWS},
                         'rec': {m: [[t, .9, .9]] for m in config.REC_MODELS}}
        obs = {'inst': 0, 'page': 0, 'condition': 'clean', 'layout_ok': True, 'sharpness': 1.0,
               'header': [one('Monday')], 'times': [one('09:00-10:00')], 'events': [cell]}
        tainted = copy.deepcopy(obs)
        tainted['truth'] = tainted['events'][0]['truth'] = {'course': 'X'}
        weights = {f: {r: 1.0 for r in config.READERS} for f in config.FIELDS}
        run = lambda o: arms.run_arm([o], weights, 'rec_env5', votes=True, use_a=True, use_b=True)
        a, b = run(obs), run(tainted)
        self.assertEqual([e['features'] for e in a[(0, 0, 'clean')]], [e['features'] for e in b[(0, 0, 'clean')]])


class SourceVariants(unittest.TestCase):
    def test_stable_source_typo_survives(self):
        read = lambda t: {'raw': {'course': {r: t for r in config.READERS}}, 'course': t}
        vocab = arms.Vocabulary([[read('Communication Skills') for _ in range(9)] + [read('Comunication Skills')]],
                                'course', {r: 1.0 for r in config.READERS})
        self.assertEqual(arms.repair(read('Comunication Skills'), 'course', vocab), 'Comunication Skills')


class Alternatives(unittest.TestCase):
    def test_half_cells_do_not_clash(self):
        a = dict(event('Lab A', 'L1'), raw={'half': 'top'})
        b = dict(event('Lab B', 'L2'), raw={'half': 'bottom'})
        self.assertEqual(arms.constraints([a, b]), [True, True])
        self.assertEqual(arms.constraints([a, dict(b, raw={'half': 'top'})]), [False, False])


if __name__ == '__main__':
    unittest.main()
