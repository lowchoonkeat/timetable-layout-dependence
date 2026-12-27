import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CACHE = Path(os.environ.get('STAIR_AUTO_CACHE', ROOT / '.cache'))
RESULTS = ROOT / 'results'
SEED = 20261224
SPLITS = {'dev': 40, 'cal': 100, 'test': 60}
SPLIT_OFFSET = {'dev': 100000, 'cal': 200000, 'test': 300000}
PAGES = 4
CONDITIONS = ('clean', 'blur', 'jpeg40', 'half')
ALPHAS = (0.02, 0.05)
BOOTSTRAP = 10000
VLM_SUBSET_INSTITUTIONS = 15
VLM_SUBSET_SEED = 7
FIELDS = ('course', 'weekday', 'start', 'end', 'venue')
WIN_VIEWS = ('x2', 'x3sharp', 'bin')
REC_MODELS = ('ppv4', 'env5')
READERS = tuple('win_' + v for v in WIN_VIEWS) + tuple('rec_' + m for m in REC_MODELS)

# ---- Experiment R (real PDF) ----
REAL_PDF = ROOT.parent / 'dataset-20261224T062804Z-1-001' / 'dataset' / 'Dataset Classes Timetable-UG.pdf'
REAL_SEED = 20261224
REAL_FRACTIONS = {'dev': 0.25, 'cal': 0.40, 'test': 0.35}
REAL_DPI = 200
