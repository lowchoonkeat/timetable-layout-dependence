"""Fig. 5: difference in F1 of A+B to A alone and to B alone, with 95% paired bootstrap intervals."""
import figstyle as s

ROWS = [('TAR UMT, as run', 'tarumt_new'), ('TAR UMT, layout given', 'eonea_tarumt'),
        ('TAR UMT, layout and times given', 'eoneb_tarumt'), ('Bahria, as run', 'bahria'), ('Bahria, layout given', 'eonea_bahria'),
        ('Bahria, layout and times given', 'eoneb_bahria')]
Y = [6.4, 5.4, 4.4, 2.6, 1.6, 0.6]
PARTS = [('normal', '(a) standard'), ('lowres', '(b) low resolution'), ('occlude', '(c) occluded')]
COMPARE = [('M3-M2', 'o', s.BLUE, 0.17, '(A+B) minus A alone'), ('M3-M2b', 's', s.RED, -0.17, '(A+B) minus B alone')]
fig, axes = s.plt.subplots(1, 3, figsize=(s.TWO, 2.75), sharey=True)
fig.subplots_adjust(left=0.245, right=0.975, top=0.84, bottom=0.16, wspace=0.20)
for ax, (part, title) in zip(axes, PARTS):
    for y, (_, tag) in zip(Y, ROWS):
        confirm = part == 'normal' and tag in ('tarumt_new', 'bahria')
        for cmp_name, marker, colour, off, _ in COMPARE:
            key = f'ab.{tag}.{part}.{cmp_name}'
            d, lo, hi = (s.val(f'{key}.{k}') for k in ('diff', 'low', 'high'))
            ax.plot([lo, hi], [y + off, y + off], color=colour, lw=1.1, solid_capstyle='butt')
            for end in (lo, hi):
                ax.plot([end, end], [y + off - 0.09, y + off + 0.09], color=colour, lw=0.8)
            ax.plot(d, y + off, marker=marker, ms=4.2, mec=colour, mew=1.0, mfc=colour if confirm else 'white', ls='')
    ax.axvline(0, color=s.BLACK, lw=0.6, ls=(0, (2, 2)))
    ax.axhline(3.5, color=s.GREY, lw=0.5)
    ax.set_title(title, loc='left', pad=3)
    ax.set_xlabel('F1 difference (points)')
    ax.set_ylim(0, 7.0)
    ax.margins(x=0.06)
    ax.xaxis.set_major_locator(s.matplotlib.ticker.MaxNLocator(5, integer=True, prune="both"))
axes[0].set_yticks(Y, [n for n, _ in ROWS])
handles = [s.plt.Line2D([], [], marker=m, ls='-', color=c, mfc='white', label=lab) for _, m, c, _, lab in COMPARE]
handles += [s.plt.Line2D([], [], marker='o', ls='', color=s.BLACK, label='filled: prespecified'),
            s.plt.Line2D([], [], marker='o', ls='', color=s.BLACK, mfc='white', label='open: exploratory')]
fig.legend(handles=handles, loc='upper center', ncol=4, bbox_to_anchor=(0.55, 1.0))
s.save(fig, 'fig5_ab')
