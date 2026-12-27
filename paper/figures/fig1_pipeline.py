"""Fig. 1: the frozen round-8 pipeline and the parts that the layout-given diagnostic replaces (schematic).

Drawn from the code: stairauto/obs_i8.py (grid, fill removal, line cutting, readers), stairauto/roles_i8.py (field
roles), stairauto/arms2.py and pipeline.py (M1, A, B, gate, threshold), exp_layout_given.py (diagnostic).
"""
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

import figstyle as s

W, H = s.TWO, 2.78
fig = s.plt.figure(figsize=(W, H))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W)
ax.set_ylim(0, H)
ax.axis('off')


def box(x, y, w, h, title, body='', edge=s.BLACK, fill='white'):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0,rounding_size=0.05', fc=fill, ec=edge, lw=0.8))
    if body:
        ax.text(x + w / 2, y + h - 0.07, title, ha='center', va='top', fontweight='bold', fontsize=7.2)
        ax.text(x + w / 2, y + (h - 0.2) / 2, body, ha='center', va='center', fontsize=7, linespacing=1.25)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha='center', va='center', fontsize=7.2, linespacing=1.25)


def arrow(a, b, style='-|>', rad=0.0):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle=style, mutation_scale=7, lw=0.8, color=s.BLACK, shrinkA=0,
                                 shrinkB=0, connectionstyle=f'arc3,rad={rad}'))


def bent(points):
    ax.plot([p[0] for p in points[:-1]], [p[1] for p in points[:-1]], color=s.BLACK, lw=0.8)
    arrow(points[-2], points[-1])


# upper row: from page image to field roles
top, h = 1.90, 0.82
xs = [0.06, 1.14, 2.54, 3.98, 5.60]
ws = [0.90, 1.22, 1.26, 1.44, 1.50]
box(xs[0], top, ws[0], h, 'Page image', 'PDF page\nrendered at\n200 dpi')
box(xs[1], top, ws[1], h, '1. Table grid', 'header, day and\nevent cells from\nruling lines')
box(xs[2], top, ws[2], h, '2. Lines', 'cell fill removed,\ntext lines cut\nin each cell')
box(xs[3], top, ws[3], h, '3. Six readings', 'per line: 3 PaddleOCR\nmodels, Windows OCR\non 3 renderings')
box(xs[4], top, ws[4], h, '4. Field roles', 'course, room, teacher\nby position in the cell,\nper batch; unsure\ntemplates withheld')
DASHED = {1, 4}                                  # boxes with a dashed frame: arrows end at the frame, not under it
for i in range(4):
    arrow((xs[i] + ws[i], top + h / 2), (xs[i + 1] - (0.06 if i + 1 in DASHED else 0), top + h / 2))

# lower row: decoding and release
low, h2 = 0.42, 0.92
box(5.60, low, 1.50, h2, '5. Vote', 'weighted vote of the\nsix readings; times\nand days from the\nheader and day cells')
box(3.98, low, 1.44, h2, '6. A and B', 'A: cross-page noisy\nchannel (course, room)\nB: time repair and\nconsistency constraints')
box(2.54, low, 1.26, h2, '7. Gate', 'logistic score;\nsmall-text and\nline-shape checks')
box(1.14, low, 1.22, h2, '8. Threshold', 'conformal risk\ncontrol, set on\ncalibration\ntimetables')
box(0.06, low, 0.90, h2, 'Output', 'accepted\nevents:\ncourse, day,\nstart, end,\nroom', fill='#F2F2F2')
bent([(xs[4] + ws[4] / 2, top), (xs[4] + ws[4] / 2, low + h2)])
for a, b in ((5.60, 5.42), (3.98, 3.80), (2.54, 2.36), (1.14, 1.02)):
    arrow((a, low + h2 / 2), (b, low + h2 / 2))

# what the diagnostic replaces
for x, w in ((xs[1], ws[1]), (xs[4], ws[4])):
    ax.add_patch(Rectangle((x - 0.05, top - 0.05), w + 0.10, h + 0.10, fill=False, ec=s.RED, lw=1.2, ls=(0, (4, 2))))
ax.add_patch(Rectangle((0.02, low - 0.05), 0.98, h2 + 0.10, fill=False, ec=s.BLUE, lw=1.2, ls=(0, (1, 1.5))))
handles = [Rectangle((0, 0), 1, 1, fill=False, ec=s.RED, lw=1.2, ls=(0, (4, 2)), label='from the reference: layout given'),
           Rectangle((0, 0), 1, 1, fill=False, ec=s.BLUE, lw=1.2, ls=(0, (1, 1.5)),
                     label='also from the reference: layout and times given')]
ax.legend(handles=handles, loc='lower center', bbox_to_anchor=(0.5, 0.0), ncol=2, borderaxespad=0.2)

s.save(fig, 'fig1_pipeline')
