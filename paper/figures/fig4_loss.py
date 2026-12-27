"""Fig. 4: the full system as run, with the layout given, and with layout and times given (diagnostic)."""
import figstyle as s

GROUPS = [('TAR UMT\n202601', 'tarumt_new', 'tarumt'), ('Bahria\n2026', 'bahria', 'bahria')]
SERIES = [('as run', '{ext}', s.BLUE, ''), ('layout given', 'eonea_{sch}', s.ORANGE, '////'),
          ('layout and times given', 'eoneb_{sch}', 'white', 'xxxx')]
PARTS = [('normal', 'standard'), ('lowres', 'low resolution'), ('occlude', 'occluded')]
fig, axes = s.plt.subplots(2, 3, figsize=(s.TWO, 3.6), sharex=True)
fig.subplots_adjust(left=0.065, right=0.99, top=0.89, bottom=0.10, wspace=0.16, hspace=0.30)
width = 0.27
for r, (metric, label) in enumerate((('F1', 'F1 (%)'), ('selective_risk', 'Selective risk (%)'))):
    for c, (part, title) in enumerate(PARTS):
        ax = axes[r][c]
        for g, (_, ext, sch) in enumerate(GROUPS):
            for k, (name, pattern, colour, hatch) in enumerate(SERIES):
                v = s.val(f'{pattern.format(ext=ext, sch=sch)}.{part}.M4.{metric}')
                x = g + (k - 1) * width
                ax.bar(x, v, width * 0.92, color=colour, edgecolor=s.BLACK, linewidth=0.6, hatch=hatch,
                       label=name if g == 0 and r == 0 and c == 0 else None)
                base = max(v, s.val('setting.alpha')) if metric == 'selective_risk' else v   # label clear of the line
                ax.annotate(f'{v:.1f}', (x, base), xytext=(0, 2), textcoords='offset points', ha='center', va='bottom',
                            fontsize=7, rotation=90)
        if metric == 'selective_risk':
            ax.axhline(s.val('setting.alpha'), color=s.RED, lw=0.9, ls=(0, (4, 2)))
        ax.set_ylim(0, 133)
        ax.set_yticks([0, 25, 50, 75, 100])
        if c:
            ax.set_yticklabels([])
        else:
            ax.set_ylabel(label)
        ax.set_xticks([0, 1], [n for n, _, _ in GROUPS])
        ax.set_title(f'({"abcdef"[r * 3 + c]}) {title}', loc='left', pad=3)
handles, labels = axes[0][0].get_legend_handles_labels()
handles.append(s.plt.Line2D([], [], color=s.RED, lw=0.9, ls=(0, (4, 2))))
labels.append(f"{s.val('setting.alpha'):.0f}% risk criterion")
fig.legend(handles, labels, loc='upper center', ncol=4, bbox_to_anchor=(0.5, 1.0), handlelength=1.6)
s.save(fig, 'fig4_loss')
