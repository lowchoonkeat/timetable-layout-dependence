"""Fig. 2: where each field is printed inside a lesson cell at the four schools (schematic, invented text).

Positions follow the reference rules in stair-auto/stairauto: realtruth.py (COMSATS 2024), ref_comsats2026.py,
realtruth_dsu.py, ref_tarumt.py, ref_bahria.py. No page or cell of any timetable is reproduced.
"""
from matplotlib.patches import Rectangle

import figstyle as s

STYLE = {'course': (s.BLUE, '-', '#D9ECF7'), 'room': (s.RED, (0, (3, 1.5)), '#FBE3D5'),
         'teacher': (s.GREEN, (0, (1, 1.2)), '#DDF2EA'), 'group': (s.GREY, '-', '#EEEEEE')}
CODE = 'ABCD1234(L)'
# field: (role, text, x, y, anchor) in cell coordinates 0..1, y from the top
PANELS = [
    ('COMSATS 2024', 1.0, [('course', 'Applied\nGadgetry', 0.04, 0.05, 'lt'), ('teacher', 'Teacher X', 0.5, 0.53, 'cc'),
                           ('room', 'K-207', 0.96, 0.95, 'rb')]),
    ('COMSATS 2026', 1.0, [('course', 'Applied\nGadgetry', 0.96, 0.05, 'rt'), ('room', 'K-207', 0.04, 0.95, 'lb'),
                           ('group', 'G1', 0.96, 0.95, 'rb')]),
    ('DSU', 1.0, [('room', 'K-207', 0.04, 0.05, 'lt'), ('course', 'Applied\nGadgetry', 0.5, 0.50, 'cc'),
                  ('teacher', 'Teacher X', 0.96, 0.95, 'rb')]),
    ('TAR UMT, wide cell', 1.0, [('course', CODE, 0.5, 0.42, 'cc'), ('room', 'Z207', 0.04, 0.95, 'lb'),
                                 ('teacher', 'Teacher X', 0.96, 0.95, 'rb')]),
    ('TAR UMT, narrow cell', 0.62, [('course', CODE, 0.5, 0.06, 'ct'), ('teacher', 'Teacher X', 0.5, 0.50, 'cc'),
                                    ('room', 'Z207', 0.5, 0.94, 'cb')]),
    ('Bahria, most departments', 1.0, [('room', 'K-207', 0.04, 0.05, 'lt'), ('course', 'Applied\nGadgetry', 0.5, 0.50, 'cc'),
                                       ('teacher', 'Teacher X', 0.96, 0.95, 'rb')]),
    ('Bahria, Humanities', 1.0, [('course', 'Applied Gadgetry', 0.04, 0.05, 'lt'), ('teacher', 'Teacher X', 0.5, 0.48, 'cc'),
                                 ('group', 'QX-1A', 0.04, 0.95, 'lb'), ('room', 'K-207', 0.96, 0.95, 'rb')]),
    ('Bahria, Electrical', 1.0, [('group', 'QX 1A', 0.04, 0.05, 'lt'), ('room', 'K 207', 0.96, 0.05, 'rt'),
                                 ('course', 'AG', 0.5, 0.50, 'cc'), ('teacher', 'Teacher X', 0.5, 0.95, 'cb')]),
    ('Bahria, MS English', 1.0, [('course', 'Applied\nGadgetry', 0.04, 0.05, 'lt'), ('room', 'K-207', 0.5, 0.55, 'cc'),
                                 ('teacher', 'Teacher X', 0.96, 0.95, 'rb')]),
]
H_AL = {'l': 'left', 'c': 'center', 'r': 'right'}
V_AL = {'t': 'top', 'c': 'center', 'b': 'bottom'}

W, H = s.TWO, 3.95
fig = s.plt.figure(figsize=(W, H))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W)
ax.set_ylim(0, H)
ax.axis('off')
cw, ch = 1.90, 0.90
for n, (title, scale, fields) in enumerate(PANELS):
    col, row = n % 3, n // 3
    x0 = 0.30 + col * 2.36
    y1 = H - 0.27 - row * 1.17
    w = cw * scale
    x = x0 + (cw - w) / 2
    ax.text(x0 + cw / 2, y1 + 0.11, f'({"abcdefghi"[n]}) {title}', ha='center', va='center', fontsize=7.5)
    ax.add_patch(Rectangle((x, y1 - ch), w, ch, fill=False, ec=s.BLACK, lw=1.0))
    for role, text, fx, fy, anchor in fields:
        edge, ls, fill = STYLE[role]
        ax.text(x + fx * w, y1 - fy * ch, text, ha=H_AL[anchor[0]], va=V_AL[anchor[1]], fontsize=7,
                linespacing=1.05, bbox=dict(boxstyle='square,pad=0.14', fc=fill, ec=edge, ls=ls, lw=0.8))
for i, (role, label) in enumerate((('course', 'Course'), ('room', 'Room'), ('teacher', 'Teacher (not scored)'),
                                   ('group', 'Class or group code'))):
    edge, ls, fill = STYLE[role]
    ax.text(0.95 + i * 1.65, 0.16, label, ha='center', va='center', fontsize=7,
            bbox=dict(boxstyle='square,pad=0.25', fc=fill, ec=edge, ls=ls, lw=0.8))
s.save(fig, 'fig2_templates')
