"""fair_more.csv, fair_more_capacity.csv -> fair_more.png"""
import numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from pathlib import Path
H = Path(__file__).resolve().parent; d = pd.read_csv(H / 'fair_more.csv', keep_default_na=False); c = pd.read_csv(H / 'fair_more_capacity.csv'); INK, MUT, N, C = '#191919', '#666666', '#2a78d6', '#eb6834'
plt.rcParams.update({'font.size': 11, 'text.color': INK, 'axes.labelcolor': MUT, 'xtick.color': MUT, 'ytick.color': MUT}); f, ax = plt.subplots(1, 3, figsize=(15, 5.2), facecolor='#ffffff')
def style(a, t, x, y): a.set_title(t, loc='left', fontsize=12.5, color=INK, pad=12); a.set_xlabel(x); a.set_ylabel(y); a.grid(axis='y', color='#e7e7e7', lw=.8); a.set_axisbelow(True); [a.spines[s].set_visible(False) for s in ('top', 'right', 'left')]; a.spines['bottom'].set_color('#c3c2b7'); a.tick_params(length=0)
a = ax[0]; e = d[(d.part == 'saturation') & (d.sir == 4) & (d.measure == 'packets0')]; r = d[(d.part == 'interference') & (d.sir == 4) & (d.measure == 'packets0')]; e = pd.concat([e, r]).sort_values('A'); x = np.arange(len(e))
for v, col, m, n in ((e.network, N, 'o', 'Learned network'), (e.classical, C, 's', 'Best classical receiver')): a.plot(x, 100 * v, color=col, marker=m, lw=2, ms=8, mec='#ffffff', mew=1.2, label=n)
a.set_xticks(x, [f'{v:g}' if v < 100 else 'none' for v in e.A]); a.set_ylim(50, 100); a.annotate('network trained here', (3, 100 * e.network.iloc[3]), (3, 90), ha='center', color=MUT, fontsize=10, arrowprops=dict(arrowstyle='-', color=MUT, lw=.8)); style(a, 'Amplifier saturation, interferer 4 dB below', 'Saturation level (left: strong)', 'Packets without error (%)')
a = ax[1]; e = c[c.measure == 'packets0']
for w, col, m in (('network', N, 'o'), ('classical', C, 's')): q = e[e.receiver == w]; a.fill_between(q.sir, q.lo, q.hi, color=col, alpha=.15, lw=0); a.plot(q.sir, q.gain, color=col, marker=m, lw=2, ms=8, mec='#ffffff', mew=1.2)
a.axhline(1, color=MUT, lw=1, ls=(0, (4, 3))); a.text(20, 1.02, 'taking turns', ha='right', va='bottom', color=MUT, fontsize=10); a.set_ylim(.7, 2.08); a.set_xticks([0, 4, 8, 12, 16, 20]); style(a, 'Capacity gain from sharing the link', 'Interferer below signal (dB)', 'Correct packets per slot')
a = ax[2]; g = [('Trained\nchannel', r[r.sir == 8] if 0 else d[(d.part == 'interference') & (d.sir == 8) & (d.measure == 'packets0')])] + [(n, d[(d.kind == k) & (d.measure == 'packets0')]) for k, n in (('mild', 'Weak\nechoes'), ('two interferers', 'Two\ninterferers'), ('strong', 'Strong\nechoes'))]
for i, (n, q) in enumerate(g):
    for j, (v, col) in enumerate(((q.network.iloc[0], N), (q.classical.iloc[0], C))): a.bar(i + (j - .5) * .36, 100 * v, .34, color=col); a.text(i + (j - .5) * .36, 100 * v + 1.5, f'{100 * v:.0f}', ha='center', color=INK, fontsize=10)
a.set_xticks(range(4), [n for n, _ in g]); a.set_ylim(0, 105); style(a, 'Other channels, interferer 8 dB below', '', 'Packets without error (%)')
f.legend(*ax[0].get_legend_handles_labels(), loc='upper left', ncol=2, frameon=False, bbox_to_anchor=(.035, .925)); f.suptitle('Small learned receiver against the best classical receiver at the smallest budget, SNR 20 dB', x=.043, y=.985, ha='left', fontsize=14.5, color=INK); f.tight_layout(rect=(0, 0, 1, .89), w_pad=3); f.savefig(H / 'fair_more.png', dpi=170)
