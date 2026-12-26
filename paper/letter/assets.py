"""Numbers and figures of the letter from the committed results: values.tex, fig_ber.pdf, fig_share.pdf, fig_switch.pdf. Generated files are not edited by hand."""
import numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from pathlib import Path
H = Path(__file__).resolve().parent; D = H.parents[1] / 'supplementary/dfe_study/letter_gain'; R = lambda f: pd.read_csv(D / f, keep_default_na=False); V = {}
pc = lambda x, n=0: f'{100 * x:.{n}f}'; W = dict(zip((0, 2, 4, 6, 8, 10, 12, 16, 20, 24), 'Zero Two Four Six Eight Ten Twelve Sixteen Twenty TwentyFour'.split()))
s = R('fair_seeds.csv'); s = s[s.networks == 'all ten']; t = R('fair_t4.csv'); n = R('fair_snr.csv'); c = R('fair_more_capacity.csv'); f = R('fair_fit.csv'); si = R('site.csv'); o = R('online.csv'); oc = R('online_classical.csv'); on = R('online_network.csv'); cpu = R('fair_cpu.csv'); m = R('fair_more.csv')
b = s[s.measure == 'ber'].set_index('sir'); p = s[s.measure == 'packets0'].set_index('sir')
rows = []
for q in b.index: rows.append(f"{q} & {pc(b.network[q], 2)} & {pc(b.trellis[q], 2)} & {-100 * b.difference[q]:.0f} [{-100 * b.hi[q]:.0f}, {-100 * b.lo[q]:.0f}] & {pc(p.network[q], 1)} & {pc(p.trellis[q], 1)}{'$^*$' if p.winner[q] == 'not resolved' else ''} \\\\")
V['MainRows'] = '\n'.join(rows); V['GainMin'], V['GainMax'] = (f'{-100 * x:.0f}' for x in (b.difference.max(), b.difference.min())); V['MainWins'] = str((s.winner == 'network').sum()); V['MainCells'] = str(len(s)); V['MainLosses'] = str((s.winner == 'trellis').sum())
for w, k in ((860, 'S'), (4080, 'M'), (6976, 'L')):
    for d, a in ((t, ''), (cpu, 'Cpu')): e = d[d.budget == w].winner.value_counts(); V[f'Wins{k}{a}'] = str(e.get('network', 0)); V[f'Loss{k}{a}'] = str(e.get('trellis', 0))
e = t[(t.budget > 860) & (t.measure == 'ber') & (t.sir <= 10)]; V['BigLo'], V['BigHi'] = f'{1 + e.difference.min():.1f}', f'{1 + e.difference.max():.1f}'
rows = []
for q in (8, 12, 16, 24): e = n[n.snr == q]; w = e.winner.value_counts(); g = e[e.measure == 'ber'].set_index('sir'); rows.append(f"{q} & " + ' & '.join(f"${100 * g.difference[x]:+.0f}$" + ('$^*$' if g.winner[x] == 'not resolved' else '') for x in (4, 8, 12)) + f" & {w.get('network', 0)}/{w.get('classical', 0)}/{w.get('not resolved', 0)} \\\\")
V['SnrRows'] = '\n'.join(rows); e = n[(n.snr == 16) & (n.sir == 8) & (n.measure == 'packets0')].iloc[0]; V['SixteenNet'], V['SixteenCl'] = pc(e.network, 1), pc(e.classical, 1)
c0 = c[c.measure == 'packets0'].set_index(['receiver', 'sir'])
for q in (0, 2, 4, 6, 8, 12):
    for r, k in (('network', 'Net'), ('classical', 'Cl')): V[f'Share{k}{W[q]}'] = f"{c0.sharing[r, q]:.2f}"
f = f[f.networks == 'three']; e = f[f.part == 'saturation']; w = e.winner.value_counts(); V['SatWins'], V['SatLoss'], V['SatNr'] = (str(w.get(k, 0)) for k in ('network', 'classical', 'not resolved')); g = e[e.measure == 'ber']; V['SatMin'], V['SatMax'] = f'{-100 * g.difference.max():.0f}', f'{-100 * g.difference.min():.0f}'
def one(d, **k):
    for a, v in k.items(): d = d[d[a] == v]
    return d.iloc[0]
x = one(f, kind='mild', measure='packets0'); V['MildNet'], V['MildCl'] = pc(x.network, 1), pc(x.fitted, 1); x = one(m, kind='two interferers', measure='packets0'); V['TwoNet'], V['TwoCl'] = pc(x.network, 1), pc(x.classical, 1)
for q, k in ((8, 'Eight'), (12, 'Twelve')):
    x = one(si, sir=q, measure='packets0'); V['Site' + k], V['SiteCl' + k] = pc(x.network, 1), pc(x.classical, 1)
    g = on[(on.sir == q) & (on.start == 'trained')]; V['Before' + k] = pc(g[g.when == 'before'].packets0.mean(), 1); V['ClBefore' + k] = pc(one(oc, site='strong', sir=q, pilots=0).packets0, 1)
    for a, kk in ((64, 'A'), (256, 'B'), (1024, 'C')): x = one(o, sir=q, pilots=a, measure='packets0'); V[f'On{kk}{k}'], V[f'OnCl{kk}{k}'] = pc(x.network, 1), pc(x.classical, 1); V[f'Scr{kk}{k}'] = pc(on[(on.sir == q) & (on.start == 'scratch') & (on.when == 'after') & (on.pilots == a)].packets0.mean(), 1)
ev = R('online_loop2_events.csv'); part = np.digitize(ev.packet, [1000, 4000, 5500]); ev['after'] = ev.packet - np.array([0, 1000, 4000, 5500])[part]; V['SwNew'] = f"{ev[ev.event == 'switch to new set'].after.median():.0f}"; V['SwBack'] = f"{ev[ev.event == 'stored set first'].after.median():.0f}"; V['SwDet'] = f"{ev[(ev.event == 'trigger') & (part == 1)].groupby(['seed', 'pilots', 'stream']).after.min().median():.0f}"
pr = R('pair.csv'); P = {k: e.set_index('sir') for k, e in pr.groupby('receiver')}; fx = R('cortex_m4/fixed.csv').set_index('sir'); big, cl, pa, ne = 'trellis 6976', 'classical pair', 'pair', 'network alone'
def chip(n): e = R(f'cortex_m4/{n}.csv'); return {k: g.set_index('sir')[e.columns[2]] / 1e6 for k, g in e.groupby('receiver')}
X, Xs, Xw, A4, A4s = (chip(n) for n in ('cv32int_os', 'cv32int', 'cv32wait_os', 'm4int_os', 'm4int')); rg = lambda s: (f'{s.min():.0f}', f'{s.max():.0f}'); sv = lambda c, o: rg(100 * (1 - c[pa] / c[o]))
V['PairRows'] = '\n'.join(f"{q} & {pc(fx.network_alone[q], 1)} & {pc(fx.trellis_6976[q], 1)} & {pc(fx.classical_pair[q], 1)} & \\textbf{{{pc(fx['pair'][q], 1)}}} & {X[big][q]:.2f} & {X[cl][q]:.2f} & \\textbf{{{X[pa][q]:.2f}}} \\\\" for q in fx.index)
assert (fx.lo_trellis_6 > 0).all() and (P[pa].lo_alone > 0).all() and (P[pa].hi_classical_pair > 0).all() and (fx.hi_classical > 0).all() and (P[pa].lo_classical_pair > 0).sum() == 3 == (fx.lo_classical > 0).sum(); V['PairWinsCl'] = 'three'
V['CycMin'], V['CycMax'] = sv(X, big); V['CycClMin'], V['CycClMax'] = sv(X, cl); a = [sv(c, big) for c in (X, Xs, Xw, A4, A4s)]; V['AllMin'], V['AllMax'] = min(x[0] for x in a), max(x[1] for x in a); V['ArmClMin'], V['ArmClMax'] = sv(A4s, cl)
V['MulMin'], V['MulMax'] = rg(100 * (1 - P[pa].mults / 6976)); V['RepMin'], V['RepMax'] = rg(100 * fx.repeated); V['CycNet'] = f'{X[ne][4]:.2f}'; V['CycBigMin'], V['CycBigMax'] = f'{X[big].min():.1f}', f'{X[big].max():.1f}'; V['ArmNet'], V['ArmPair'], V['ArmBig'] = (f'{A4s[k][4]:.2f}' for k in (ne, pa, big))
V['MsBig'], V['MsPair'] = f'{X[big][4] / .064:.0f}', f'{X[pa][4] / .064:.0f}'; V['FailOver'] = f'{100 * X[ne][4] / X[big].max():.0f} to {100 * X[ne][4] / X[big].min():.0f}'; V['FixDiff'] = f"{100 * max((fx['pair'] - fx.float_pair).abs().max(), (fx.trellis_6976 - fx.float_search).abs().max()):.1f}"
z = R('cortex_m4/sizes.csv'); z = z[z.build == '-Os']; q_ = z.groupby('chip').flash.sum() / 1000; V['Flash'] = f'{q_.min():.1f} to {q_.max():.1f}'; V['Ram'] = f'{(z.groupby("chip").ram.sum() + z.groupby("chip").stack.max()).max() / 1000:.1f}'
w_ = R('bandwidth.csv').set_index('name').median_db; V['FlatNb'], V['FlatRed'], V['FlatTen'] = f"{w_['NB-IoT']:.1f}", f"{w_['eRedCap']:.0f}", f"{w_['10 MHz']:.0f}"
(H / 'values.tex').write_text('% generated by assets.py\n' + ''.join(f'\\newcommand{{\\v{k}}}{{{v}}}\n' for k, v in V.items()))
plt.rcParams.update({'font.size': 8, 'font.family': 'serif', 'mathtext.fontset': 'cm', 'pdf.fonttype': 42}); N, C, G = '#2a78d6', '#eb6834', '#666666'
def fin(a, name): a.grid(color='#e7e7e7', lw=.5); a.set_axisbelow(True); [a.spines[k].set_visible(False) for k in ('top', 'right')]; a.figure.tight_layout(pad=.3); a.figure.savefig(H / name); plt.close(a.figure)
fg, a = plt.subplots(figsize=(3.45, 2.35)); L = t[(t.budget == 6976) & (t.measure == 'ber')]
a.fill_between(b.index, b.best, b.worst, color=N, alpha=.2, lw=0); a.semilogy(b.index, b.network, color=N, marker='o', ms=4.5, lw=1.4, label='Network, 860'); a.semilogy(b.index, b.trellis, color=C, marker='s', ms=4.5, lw=1.4, label='Joint trellis, 860'); a.semilogy(L.sir, L.network, color=N, marker='o', mfc='white', ms=4.5, lw=1.1, ls='--', label='Network, 6976'); a.semilogy(L.sir, L.trellis, color=C, marker='s', mfc='white', ms=4.5, lw=1.1, ls='--', label='Joint trellis, 6976')
a.set_xticks([4, 6, 8, 10, 12]); a.set_xlabel('Signal-to-interference ratio (dB)'); a.set_ylabel('Bit error rate'); a.legend(frameon=False, fontsize=7, loc='lower left'); fin(a, 'fig_ber.pdf')
fg, a = plt.subplots(figsize=(3.45, 2.1))
for r, col, mk, lb in (('network', N, 'o', 'Network'), ('classical', C, 's', 'Best classical receiver')): e = c0.loc[r]; a.fill_between(e.index, e.lo * e.turns, e.hi * e.turns, color=col, alpha=.2, lw=0); a.plot(e.index, e.sharing, color=col, marker=mk, ms=4.5, lw=1.4, label=lb)
a.axhline(1, color=G, lw=.9, ls=(0, (4, 3))); a.text(20, 1.03, 'taking turns', ha='right', color=G, fontsize=7); a.set_xticks(range(0, 21, 4)); a.set_ylim(.7, 2.08); a.set_xlabel('Signal-to-interference ratio (dB)'); a.set_ylabel('Error-free packets per slot'); a.legend(frameon=False, fontsize=7, loc='center right'); fin(a, 'fig_share.pdf')
l = R('online_loop2.csv'); fg, a = plt.subplots(figsize=(3.45, 2.1)); x = l.block * .1 + .05
for lo, hi in ((1, 4), (5.5, 6.5)): a.axvspan(lo, hi, color='#f1f1ee', lw=0); a.text((lo + hi) / 2, 101, 'strong echoes' if hi < 5 else 'strong', ha='center', color=G, fontsize=7)
for lo, hi in ((0, 1), (4, 5.5)): a.text((lo + hi) / 2, 101, 'moderate', ha='center', color=G, fontsize=7)
a.plot(x, 100 * l.without, color=G, lw=1.1, ls='--', label='No switching'); a.plot(x, 100 * l.delivered, color=N, lw=1.5, label='With switching'); a.set_ylim(0, 110); a.set_xlim(0, 6.5); a.set_yticks(range(0, 101, 25)); a.set_xlabel('Time (thousands of packets)'); a.set_ylabel('Error-free data packets (%)'); a.legend(frameon=False, fontsize=7, loc='lower left', bbox_to_anchor=(.155, .5), handlelength=1.4, borderaxespad=0); fin(a, 'fig_switch.pdf')
