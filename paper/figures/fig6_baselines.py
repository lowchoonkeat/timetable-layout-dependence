"""Fig. 6: baselines and pipeline on the same clean pages: event F1, F1 difference to M4, field accuracy."""
import figstyle as s

SYSTEMS = [('Qwen2.5-VL-3B', 'etwo_{s}.VLM', None, 'etwo_{s}.boot.M4-VLM', s.PURPLE, 'v'),
           ('TRivia-3B + conv.', 'ethree_{s}.full.trivia', 'ethree_{s}.noroom.trivia', 'ethree_{s}.full.boot.M4-trivia',
            s.ORANGE, '^'),
           ('Qwen3.5-9B (4-bit)', 'ethree_{s}.full.qwen', 'ethree_{s}.noroom.qwen', 'ethree_{s}.full.boot.M4-qwen',
            s.GREEN, 'D'),
           ('Single OCR', 'ethree_{s}.full.M0', 'ethree_{s}.noroom.M0', None, s.SKY, 'o'),
           ('Full', 'ethree_{s}.full.M4', 'ethree_{s}.noroom.M4', None, s.BLUE, 's')]
SETS = [('bahria', 'Bahria 2026'), ('tarumt', 'TAR UMT 202601')]
FIELDS = [('course', 'course'), ('weekday', 'day'), ('start', 'start'), ('end', 'end'), ('venue', 'room')]
fig = s.plt.figure(figsize=(s.TWO, 4.3))
grid = fig.add_gridspec(2, 3, width_ratios=[1.25, 0.95, 1.25], left=0.145, right=0.99, top=0.87, bottom=0.08,
                        wspace=0.26, hspace=0.42)
for r, (school, title) in enumerate(SETS):
    f1 = fig.add_subplot(grid[r, 0])
    diff = fig.add_subplot(grid[r, 1], sharey=f1)
    field = fig.add_subplot(grid[r, 2])
    for i, (name, full, noroom, boot, colour, marker) in enumerate(SYSTEMS):
        y = len(SYSTEMS) - 1 - i
        v = s.val(full.format(s=school) + '.F1')
        f1.barh(y + 0.19, v, 0.36, color=colour, edgecolor=s.BLACK, linewidth=0.5)
        f1.annotate(f'{v:.1f}', (v, y + 0.19), xytext=(2, 0), textcoords='offset points', va='center', fontsize=7)
        if noroom:
            w = s.val(noroom.format(s=school) + '.F1')
            f1.barh(y - 0.19, w, 0.36, color='white', edgecolor=colour, linewidth=0.8, hatch='////')
            f1.annotate(f'{w:.1f}', (w, y - 0.19), xytext=(2, 0), textcoords='offset points', va='center', fontsize=7)
        if boot:
            d, lo, hi = (s.val(f'{boot.format(s=school)}.{k}') for k in ('diff', 'low', 'high'))
            diff.plot([lo, hi], [y, y], color=s.BLACK, lw=1.1)
            for end in (lo, hi):
                diff.plot([end, end], [y - 0.12, y + 0.12], color=s.BLACK, lw=0.8)
            diff.plot(d, y, marker=marker, ms=4.5, color=colour, mec=s.BLACK, mew=0.5)
        for x, (key, _) in enumerate(FIELDS):
            field.plot(x + (i - 2) * 0.15, s.val(f'{full.format(s=school)}.field_{key}'), marker=marker, ms=4.2,
                       color=colour, mec=s.BLACK, mew=0.4, ls='', label=name if r == 0 and x == 0 else None)
    f1.set_yticks(range(len(SYSTEMS)), [x[0] for x in SYSTEMS][::-1])
    f1.set_xlim(0, 122)
    f1.set_xticks([0, 25, 50, 75, 100])
    f1.set_ylim(-0.6, len(SYSTEMS) - 0.4)
    f1.set_title(f'({"ad"[r]}) {title}: F1 (%)', loc='left', pad=3)
    diff.tick_params(axis='y', labelleft=False)
    diff.axvline(0, color=s.BLACK, lw=0.6, ls=(0, (2, 2)))
    diff.set_title(f'({"be"[r]}) Full minus system', loc='left', pad=3)
    diff.set_xlim((-28, 52) if school == 'bahria' else (-10, 110))
    diff.set_xticks([-20, 0, 20, 40] if school == 'bahria' else [0, 50, 100])
    if r == 1:
        diff.set_xlabel('F1 difference (points)')
    else:
        diff.set_xlabel('F1 difference (points)', labelpad=1)
    field.set_yticks([0, 25, 50, 75, 100])
    field.set_xticks(range(5), [n for _, n in FIELDS])
    field.set_ylim(0, 106)
    field.set_xlim(-0.55, 4.55)
    for x in range(4):
        field.axvline(x + 0.5, color='#DDDDDD', lw=0.5)
    field.set_title(f'({"cf"[r]}) field accuracy (%)', loc='left', pad=3)
handles, labels = fig.axes[2].get_legend_handles_labels()
fig.legend(handles, labels, loc='upper center', ncol=5, bbox_to_anchor=(0.55, 1.0), handletextpad=0.3,
           columnspacing=1.0)
bars = [s.matplotlib.patches.Patch(fc=s.GREY, ec=s.BLACK, lw=0.5, label='F1, all five fields'),
        s.matplotlib.patches.Patch(fc='white', ec=s.GREY, hatch='////', label='F1, room ignored')]
fig.legend(handles=bars, loc='upper center', ncol=2, bbox_to_anchor=(0.55, 0.955))
s.save(fig, 'fig6_baselines')
