"""Chart of a sweep table, BER in dB = 10 log10(BER). Usage: python plot_sweep.py [sweep.csv sweep.png]"""
import sys, numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from pathlib import Path
H = Path(__file__).resolve().parent; IN, OUT = sys.argv[1:3] if len(sys.argv) > 2 else ('sweep.csv', 'sweep.png'); d = pd.read_csv(H / IN); d[['ber', 'lo', 'hi']] = 10 * np.log10(d[['ber', 'lo', 'hi']]); INK, MUT = '#191919', '#666666'
S = [('linear DFE', 'Linear equalizer', '#eb6834', 's', 2, 0), ('trellis', 'Trellis with interference cancellation', '#1baf7a', '^', 2, 0), ('joint, whole frame, 2 x 4', 'Joint trellis, 9 passes', '#eda100', 'D', 2, 0), ('joint, from pilots', 'Joint trellis, from pilots', '#e87ba4', 'v', 2, -1), ('network 32, frozen', 'Network (ours)', '#2a78d6', 'o', 3, 0), ('joint, whole frame, 8 x 8', 'Joint trellis, 65 passes\n(about 10x the arithmetic)', '#7a7974', None, 2, 0)]
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11, 'text.color': INK, 'axes.labelcolor': MUT, 'xtick.color': MUT, 'ytick.color': MUT})
f, a = plt.subplots(figsize=(10, 6.2), facecolor='#ffffff'); a.set_facecolor('#ffffff')
off = {'linear DFE': 5, 'trellis': -4, 'joint, whole frame, 2 x 4': 0, 'joint, from pilots': 2, 'network 32, frozen': -5}
for k, n, c, m, w, _ in S:
    x = d[d.receiver == k]; a.fill_between(x.snr, x.lo, x.hi, color=c, alpha=.15, lw=0); a.plot(x.snr, x.ber, color=c, lw=w, ls='-' if m else (0, (5, 3)), marker=m, ms=8 if w > 2 else 7, mec='#ffffff', mew=1.2, label=n.replace('\n', ' '), zorder=5 if w > 2 else 3)
    a.annotate(n, (20, x.ber.iloc[-1]), xytext=(12, off.get(k, 0)), textcoords='offset points', va='center', fontsize=10, color=INK, fontweight='bold' if w > 2 else 'normal')
a.set_ylim(-29, -3); a.set_xlim(-.4, 20.3); a.set_xticks(range(0, 21, 2)); a.set_yticks(range(-28, -3, 4)); a.set_yticklabels([str(v).replace('-', '\u2212') for v in range(-28, -3, 4)])
a.grid(axis='y', color='#e7e7e7', lw=.8); a.set_axisbelow(True); [a.spines[s].set_visible(False) for s in ('top', 'right', 'left')]; a.spines['bottom'].set_color('#c3c2b7'); a.tick_params(length=0)
a.set_xlabel('SNR (dB)'); a.set_ylabel('BER in dB, 10 log10(BER). Lower is better')
f.legend(*a.get_legend_handles_labels(), loc='lower left', bbox_to_anchor=(.09, .125), frameon=False, fontsize=9.5)
e = pd.read_csv(H / IN).pivot_table(index='receiver', columns='snr', values='ber'); lead = lambda s: round(100 * (1 - e.loc['network 32, frozen', s] / e.drop(['network 32, frozen', 'joint, whole frame, 8 x 8'])[s].min()))
f.text(.075, .955, f"The network's lead grows with SNR: {lead(16)}% fewer errors at 16 dB, {lead(20)}% at 20 dB", fontsize=14, fontweight='bold'); f.text(.075, .878, 'One interferer 8 dB below the signal, 13 known and 64 data symbols.\nLead is over the best receiver except the 65-pass one. Shading: 95% intervals. \u221210 dB = 10% errors, \u221220 dB = 1%.', color=MUT, fontsize=10.5)
f.subplots_adjust(left=.075, right=.70, top=.855, bottom=.095); f.savefig(H / OUT, dpi=200, facecolor=f.get_facecolor())
