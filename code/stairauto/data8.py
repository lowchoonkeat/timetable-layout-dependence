"""Round-8 data roles (truth side): data7 plus TAR UMT 202305 and 202205, split by PDF file into devT / calT.

devT: design and fitting. calT: thresholds only; its errors, readings and crops are never listed or looked at.
Each session is one batch for the cross-page prior (devT and calT together, as a deployment would see it).
202601 is not part of development and is never read here.
"""
import glob
import hashlib
import os

from . import config, data7, ref_tarumt

SESSIONS = {'202305': 20000, '202205': 30000}
ROOT = config.ROOT.parent / 'external-tarumt'


def is_devT(session, stem):
    return hashlib.sha256(f'i8|{session}|{stem}'.encode('utf-8')).digest()[0] % 2 == 0


def files(session):
    d = ROOT / session
    return sorted(glob.glob(str(d / '**' / '*.pdf'), recursive=True),
                  key=lambda p: os.path.relpath(p, d).replace('\\', '/'))


class Data8(data7.Data7):
    def __init__(self, log):
        super().__init__(log)
        self.devT, self.calT, self.session = [], [], {}
        for session, offset in SESSIONS.items():
            for pid, record in sorted(ref_tarumt.extract(files(session)).items()):
                page = offset + pid
                self.parsed[page] = (record['events'], [])
                self.group[page] = f't:{session}:{record["file"]}'
                self.session[page] = session
                stem = os.path.splitext(record['file'])[0]
                (self.devT if is_devT(session, stem) else self.calT).append(page)


def t_items(session, conditions):
    """(inst, page, condition, path) of every page image of one session (rendered by the round-7 runs; readings
    are not reused)."""
    images = config.CACHE / 'ext_i7' / f'tarumt{session}' / 'images'
    out = []
    for c in conditions:
        for path in sorted(images.glob(f'*_0_{c}.{"jpg" if c in ("jpeg40", "lowres") else "png"}')):
            out.append((SESSIONS[session] + int(path.name.split('_')[0]), 0, c, str(path)))
    return out
