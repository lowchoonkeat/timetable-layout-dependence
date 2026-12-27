"""Fig. 7: four failure cases on the public Bahria University pages (crops, person names blacked out).

Masking is done on the rendered pixels before the image enters the figure: every piece of text in the PDF text layer
of a crop is painted over with a solid box unless it is in the explicit list ALLOWED below (course names, rooms,
class codes, day and time labels). The list holds no person name. The crops hold no logo, legend or footer.
No TAR UMT page is used in any figure.
"""
import re
from pathlib import Path

import numpy as np
import pymupdf
from matplotlib.patches import Rectangle
from PIL import Image, ImageDraw

import figstyle as s

PDFS = s.HERE.parents[1] / 'external-bahria2026'
DPI = 300
PT = 72 / 75          # the crop corners below were measured on 75 dpi renderings
TIME = re.compile(r'\d{1,2}:\d{2}(\s*(-|to)\s*\d{1,2}:\s?\d{2})?')
ALLOWED = {
    'days': ['Mon', 'Tues', 'Tue', 'Wed', 'Mo', 'Tu', 'Monday', 'Friday'],
    'a': ['E 105', 'E 309', 'Lab 4', 'E 205', 'IICT', 'Computer Programming', 'Computer', 'Programming', 'IICT Lab',
          'Computer Programming Lab', 'Discrete', 'Mathematics'],
    'b': ['Introduction to Linguistics', 'Functional English', 'E-513', 'English Lab'],
    'c': ['BEE 1B', 'BEE 1B/BEE 1A', 'E 107', 'E 108', 'E 109', 'AP', 'OHaS', 'ItC', 'Ch', 'IS', 'FE'],
    'd': ['DLD Lab', 'DDL Group 1', 'DDLG2'],
}


def plain(t):
    return ' '.join(t.split())


def crop(stem, page_no, area, key):
    """-> (image of the area with all other text masked, {allowed or masked text: boxes in image pixels}, masked)."""
    path = next(PDFS.glob(stem + '*.pdf'))
    with pymupdf.open(path) as doc:
        page = doc[page_no]
        clip = pymupdf.Rect(*(v * PT for v in area))
        pix = page.get_pixmap(dpi=DPI, clip=clip)
        img = Image.frombytes('RGB', (pix.width, pix.height), pix.samples)
        draw = ImageDraw.Draw(img)
        k = DPI / 72
        kept, masked = [], []
        allowed = set(ALLOWED[key]) | set(ALLOWED['days'])
        for block in page.get_text('rawdict')['blocks']:
            for line in block.get('lines', []):
                for span in line['spans']:
                    text = plain(''.join(c['c'] for c in span['chars']))
                    if not text:
                        continue
                    r = pymupdf.Rect(span['bbox'])
                    if not r.intersects(clip):
                        continue
                    box = [(r.x0 - clip.x0) * k, (r.y0 - clip.y0) * k, (r.x1 - clip.x0) * k, (r.y1 - clip.y0) * k]
                    if text in allowed or TIME.fullmatch(text) or re.fullmatch(r'\d{1,2}', text):
                        kept.append((text, box))
                    else:
                        draw.rectangle([box[0] - 6, box[1] - 4, box[2] + 6, box[3] + 4], fill=(40, 40, 40))
                        masked.append(box)
    return np.asarray(img), kept, masked


def boxes_of(kept, text):
    return [b for t, b in kept if t == text]


a = crop('17daf18d', 1, (230, 65, 566, 312), 'a')
b = crop('29d7b5f2', 0, (10, 62, 333, 215), 'b')
c = crop('434302f3', 1, (14, 98, 264, 283), 'c')
d_head = crop('bebf0c9e', 1, (10, 62, 333, 118), 'd')
d_row = crop('bebf0c9e', 1, (10, 510, 333, 603), 'd')
gap = np.full((int(10 * DPI / 75), d_head[0].shape[1], 3), 255, np.uint8)
gap[gap.shape[0] // 2 - 3: gap.shape[0] // 2 + 3, ::1] = 190
offset = d_head[0].shape[0] + gap.shape[0]
d_img = np.vstack([d_head[0], gap, d_row[0]])
d_kept = d_head[1] + [(t, [x0, y0 + offset, x1, y1 + offset]) for t, (x0, y0, x1, y1) in d_row[1]]

W, COL, MARGIN = s.TWO, 3.46, 0.05
num = s.shown
NOTES = {
    'a': ('(a) Table grid not found (colored header, no frame)',
          f"No event output for this page ({num('figseven.a.accepted')} of {num('figseven.a.reference')} "
          'reference events).'),
    'b': ('(b) Field roles swapped (other position convention)',
          f"Course read as room in {num('figseven.b.room_is_course')} of {num('figseven.b.accepted')} accepted "
          f"events;\n{num('figseven.b.correct')} of {num('figseven.b.accepted')} correct."),
    'c': ('(c) Class code read as room (room is at top right)',
          f"{num('figseven.c.room_is_class_code')} of {num('figseven.c.accepted')} accepted events give the class code "
          f"as room;\n{num('figseven.c.correct')} of {num('figseven.c.accepted')} correct."),
    'd': ('(d) Time printed inside the cell not used',
          f"Printed {num('figseven.d.printed_start')}\u2013{num('figseven.d.printed_end')}; accepted output "
          f"{num('figseven.d.output_start')}\u2013{num('figseven.d.output_end')},\nthe time of the three header columns."),
}
images = {'a': a[0], 'b': b[0], 'c': c[0], 'd': d_img}
height = {k: COL * v.shape[0] / v.shape[1] for k, v in images.items()}
TITLE, NOTE, LEGEND = 0.19, 0.34, 0.28
rows = [('a', 'b'), ('c', 'd')]
row_h = [max(height[k] for k in r) + TITLE + NOTE for r in rows]
H = sum(row_h) + LEGEND + 0.05
fig = s.plt.figure(figsize=(W, H))


def panel(key, x, top):
    h = height[key]
    y = top - TITLE - h
    ax = fig.add_axes([x / W, y / H, COL / W, h / H])
    ax.imshow(images[key], interpolation='none')
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(0.5)
        spine.set_color(s.GREY)
    title, note = NOTES[key]
    fig.text(x / W, (top - 0.03) / H, title, fontsize=7.5, fontweight='bold', va='top')
    fig.text(x / W, (y - 0.05) / H, note, fontsize=7, va='top', linespacing=1.3)
    return ax


def outline(ax, box, colour, ls, pad=7):
    x0, y0, x1, y1 = box
    ax.add_patch(Rectangle((x0 - pad, y0 - pad), x1 - x0 + 2 * pad, y1 - y0 + 2 * pad, fill=False, ec=colour, lw=1.3,
                           ls=ls))


AS_COURSE, AS_ROOM, TRUE = (s.BLUE, '-'), (s.RED, (0, (3, 1.2))), (s.GREEN, (0, (1, 1)))
top = H - 0.03
axes = {}
for r, pair in enumerate(rows):
    for i, key in enumerate(pair):
        axes[key] = panel(key, MARGIN + i * (COL + 0.14), top)
    top -= row_h[r]
# (b) the printed course is taken as room, the name in the middle (masked) as course
for name in ('Introduction to Linguistics', 'Functional English'):
    for box in boxes_of(b[1], name):
        outline(axes['b'], box, *AS_ROOM)
for box in b[2]:
    if 0.3 * b[0].shape[0] < box[1] < 0.9 * b[0].shape[0] and box[0] > 0.12 * b[0].shape[1]:
        outline(axes['b'], box, *AS_COURSE)
for box in boxes_of(b[1], 'E-513'):
    outline(axes['b'], box, *TRUE)
# (c) the class code is taken as room; the printed room is not used
for box in boxes_of(c[1], 'BEE 1B') + boxes_of(c[1], 'BEE 1B/BEE 1A'):
    outline(axes['c'], box, *AS_ROOM, pad=4)
for text in ('E 107', 'E 108'):
    for box in boxes_of(c[1], text):
        outline(axes['c'], box, *TRUE, pad=4)
# (d) printed time against the header columns that were used
for box in boxes_of(d_kept, '8:30 - 9:30'):
    if box[1] > offset:
        outline(axes['d'], box, *TRUE)
for text in ('8:30 - 9:30', '10:30 - 11:30'):
    for box in boxes_of(d_kept, text):
        if box[1] < offset:
            outline(axes['d'], box, *AS_ROOM)
handles = [s.plt.Line2D([], [], color=col, ls=ls, lw=1.3, label=label) for (col, ls), label in (
    (AS_COURSE, 'taken as course'), (AS_ROOM, 'taken as room, or time used'), (TRUE, 'printed room or time not used'))]
handles.append(Rectangle((0, 0), 1, 1, color=(40 / 255,) * 3, label='person name, removed'))
fig.legend(handles=handles, loc='lower center', ncol=4, bbox_to_anchor=(0.5, 0.0))
s.save(fig, 'fig7_failures')
print('masked text pieces:', {k: len(v[2]) for k, v in (('a', a), ('b', b), ('c', c))}, 'd', len(d_head[2]) + len(d_row[2]))
