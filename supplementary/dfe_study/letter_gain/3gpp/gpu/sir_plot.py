"""python sir_plot.py OUT.png: results of the letter's receivers against SIR, from sir_mean.csv"""
import sys; from pathlib import Path; import pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
r = pd.read_csv(Path(__file__).with_name('sir_mean.csv')); plt.rcParams['font.size'] = 11; fig, ax = plt.subplots(2, 2, figsize=(11, 8), sharex=True, sharey='row')
for j, (w, t) in enumerate((('nb', 'NB-IoT'), ('rc', 'RedCap'))):
    g = r[r.receiver == w]; x = g.sir_from + 1
    for y, l, k in ((g.correct_simple, 'Simple receiver', dict(color='#f47230', marker='s')), (g.correct_full, 'Full search', dict(color='#257de0', marker='o', ms=9)), (g.correct_network, 'Network decides when to stop', dict(color='#191919', ls='--', marker='D', ms=4))): ax[0, j].plot(x, 100 * y, label=l, lw=2, mec='white', mew=.8, **k)
    for y, l, k in ((g.saved, 'Network', dict(color='#191919', ls='--', marker='D')), (g.saved_linear, 'Simple linear rule', dict(color='#00a884', marker='^'))): ax[1, j].plot(x, 100 * y, label=l, lw=2, ms=6, mec='white', mew=.8, **k)
    ax[0, j].set_title(t + ': correct packets', loc='left', fontsize=12, fontweight='bold'); ax[1, j].set_title(t + ': clock cycles saved against full search', loc='left', fontsize=12, fontweight='bold'); ax[1, j].set_xlabel('Signal-to-interference ratio (dB)', color='#666666')
for a in ax.flat: a.grid(color='#e8e8e8', lw=.8); a.set_axisbelow(True); a.tick_params(colors='#666666', length=0); a.yaxis.set_major_formatter(lambda v, _: f'{v:.0f}%'); a.set_xticks(range(-2, 15, 2)); [s.set_visible(False) for s in a.spines.values()]
ax[0, 0].set_ylim(0, 100); ax[1, 0].set_ylim(0, 70); ax[0, 0].legend(frameon=False, loc='lower right'); ax[1, 0].legend(frameon=False, loc='lower right'); fig.tight_layout(); fig.savefig(sys.argv[1], dpi=170)
