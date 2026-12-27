"""Shared style and export for the figures. Values come from ../data/numbers.json only."""
import json
import warnings
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
N = json.loads((HERE.parent / 'data' / 'numbers.json').read_text(encoding='utf-8'))['numbers']
ONE, TWO = 3.5, 7.16          # IEEE column widths in inches
# Okabe-Ito (colour-blind safe); markers and hatches keep the series apart in grey
BLACK, ORANGE, SKY, GREEN, BLUE, RED, PURPLE, GREY = (
    '#000000', '#E69F00', '#56B4E9', '#009E73', '#0072B2', '#D55E00', '#CC79A7', '#777777')

plt.rcParams.update({
    'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
    'font.size': 7.5, 'axes.titlesize': 7.5, 'axes.labelsize': 7.5, 'xtick.labelsize': 7, 'ytick.labelsize': 7,
    'legend.fontsize': 7, 'legend.frameon': False, 'pdf.fonttype': 42, 'ps.fonttype': 42,
    'axes.linewidth': 0.6, 'xtick.major.width': 0.6, 'ytick.major.width': 0.6, 'xtick.major.size': 2.5,
    'ytick.major.size': 2.5, 'lines.linewidth': 0.9, 'hatch.linewidth': 0.5,
    'axes.spines.top': False, 'axes.spines.right': False, 'savefig.dpi': 300})


def val(nid):
    return N[nid]['value']


def shown(nid):
    return N[nid]['display']


def layout_problems(fig):
    """Text that leaves the figure or overlaps other text (checked on the drawn figure)."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    boxes = []
    for t in fig.findobj(matplotlib.text.Text):
        if not t.get_visible() or not t.get_text().strip():
            continue
        if t.axes is not None and not t.axes.get_visible():
            continue
        b = t.get_window_extent(renderer)
        boxes.append((t.get_text(), b, t.get_fontsize()))
    out = []
    W, H = fig.bbox.width, fig.bbox.height
    for ax in fig.axes:                                     # plotted data outside the axis limits
        (x0, x1), (y0, y1) = sorted(ax.get_xlim()), sorted(ax.get_ylim())
        for line in ax.lines:
            if line.get_transform() != ax.transData:
                continue
            for x, y in zip(line.get_xdata(), line.get_ydata()):
                if not (x0 - 1e-6 <= float(x) <= x1 + 1e-6 and y0 - 1e-6 <= float(y) <= y1 + 1e-6):
                    boxes_out = f'data outside axes: ({x}, {y})'
                    if boxes_out not in out:
                        out.append(boxes_out)
        for patch in ax.patches:
            if hasattr(patch, 'get_height') and hasattr(patch, 'get_width'):
                if not (patch.get_x() + patch.get_width() <= x1 + 1e-6 and patch.get_y() + patch.get_height() <= y1 + 1e-6):
                    out.append('bar outside axes')
    for i, (a, x, size) in enumerate(boxes):
        if size < 7:
            out.append(f'small text {size}: {a!r}')
        if x.x0 < -0.5 or x.y0 < -0.5 or x.x1 > W + 0.5 or x.y1 > H + 0.5:
            out.append(f'outside figure: {a!r}')
        for b, y, _ in boxes[i + 1:]:
            if min(x.x1, y.x1) - max(x.x0, y.x0) > 1.5 and min(x.y1, y.y1) - max(x.y0, y.y0) > 1.5:
                out.append(f'overlap: {a!r} / {b!r}')
    return out


def save(fig, name):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        problems = layout_problems(fig)
    fig.savefig(HERE / f'{name}.pdf', metadata={'CreationDate': None, 'Creator': None, 'Producer': None})
    fig.savefig(HERE / f'{name}.png', dpi=300)
    plt.close(fig)
    print(f'{name}: written' + (''.join('\n  CHECK ' + p for p in problems) if problems else ', no layout problem'))
