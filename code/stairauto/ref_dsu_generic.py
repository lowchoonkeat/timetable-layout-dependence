"""Evaluation side only: the DSU text-layer reference in run_ext_new's interface (page ids in file order)."""
import pymupdf

from . import realtruth_dsu


def parse(pdf_paths):
    out, pid = {}, 0
    for name in pdf_paths:
        with pymupdf.open(name) as doc:
            for page in doc:
                r = realtruth_dsu.parse_page(page)
                out[pid] = {'events': r['events'], 'group': realtruth_dsu.group_of(r['title'], pid)}
                pid += 1
    return out
