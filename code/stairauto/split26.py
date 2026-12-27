"""Round 7 data roles of the COMSATS 2026 timetable, fixed in results/rounds.md before any code change."""
import hashlib


def is_dev26(group):
    """True: dev26 (design and fitting). False: cal26 (thresholds only; its errors are never looked at)."""
    return hashlib.sha256(('i7|' + group).encode('utf-8')).digest()[0] % 2 == 0
