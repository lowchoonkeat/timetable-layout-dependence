"""Fig. 3: F1, coverage and selective risk of the full system on development and test data, standard condition."""
import figstyle as s

SETS = [('COMSATS 2024 dev', 'dev_dev2.normal.M4'), ('COMSATS 2026 dev', 'dev_dev26.normal.M4'),
        ('DSU dev', 'dev_dsu.normal.M4'), ('TAR UMT dev', 'dev_devT.normal.M4'), ('TAR UMT 202601', 'tarumt_new.normal.M4'), ('Bahria 2026', 'bahria.normal.M4')]
DEV = 4
Y = [6.2, 5.2, 4.2, 3.2, 1.6, 0.6]
fig, axes = s.plt.subplots(1, 3, figsize=(s.TWO, 2.3), sharey=True)
fig.subplots_adjust(left=0.15, right=0.985, top=0.76, bottom=0.11, wspace=0.14)
for ax, (metric, title, line, top, ticks) in zip(axes, (
        ('F1', '(a) F1 (%)', None, 118, [0, 25, 50, 75, 100]),
        ('coverage', '(b) Coverage (%)', 'setting.min_coverage', 118, [0, 25, 50, 75, 100]),
        ('selective_risk', '(c) Selective risk (%)', 'setting.alpha', 56, [0, 10, 20, 30, 40, 50]))):
    for i, (y, (_, prefix)) in enumerate(zip(Y, SETS)):
        v = s.val(f'{prefix}.{metric}')
        dev = i < DEV
        ax.plot([0, v], [y, y], color='#CCCCCC', lw=0.8, zorder=1)
        ax.plot(v, y, marker='o' if dev else 's', ms=5.5, mfc='white' if dev else s.BLUE, mec=s.BLUE, mew=1.1,
                ls='', zorder=3)
        label_x = max(v, s.val(line)) if metric == 'selective_risk' else v      # never under the criterion line
        ax.annotate(f'{v:.1f}', (label_x, y), xytext=(5, 0), textcoords='offset points', va='center', fontsize=7, zorder=4)
    if line:
        ax.axvline(s.val(line), color=s.RED, lw=0.9, ls=(0, (4, 2)), zorder=2)
    ax.axhline(2.4, color=s.GREY, lw=0.5)
    ax.set_title(title, loc='left', pad=4)
    ax.set_xlim(-2.5 if metric == "selective_risk" else 0, top)
    ax.set_xticks(ticks)
    ax.set_ylim(0, 6.9)
axes[0].set_yticks(Y, [n for n, _ in SETS])
handles = [s.plt.Line2D([], [], marker='o', ls='', mfc='white', mec=s.BLUE, label='development data (exploratory)'),
           s.plt.Line2D([], [], marker='s', ls='', mfc=s.BLUE, mec=s.BLUE, label='test data (prespecified)'),
           s.plt.Line2D([], [], color=s.RED, lw=0.9, ls=(0, (4, 2)),
                        label=f"criterion: coverage {s.val('setting.min_coverage'):.0f}%, risk {s.val('setting.alpha'):.0f}%")]
fig.legend(handles=handles, loc='upper center', ncol=3, bbox_to_anchor=(0.56, 1.0))
s.save(fig, 'fig3_dev_test')
