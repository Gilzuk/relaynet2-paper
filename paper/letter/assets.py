"""Numbers and figure of the letter from the committed results: values.tex, fig_real.pdf. Generated files are not edited by hand."""
import numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from pathlib import Path
H = Path(__file__).resolve().parent; D = H.parents[1] / 'supplementary/dfe_study/letter_gain/3gpp/chip'; V = {}; t = pd.read_csv(D / 'rx_test.csv'); NAME = dict(EPA='EPA', ETU='ETU', robot1='Factory route')
m = t[(t.main) & (t.build == '-O3')].set_index('channel'); ms = t[(t.main) & (t.build == '-Os')].set_index('channel'); W = m.Mcycles_no_selector; f = lambda x, n=1: f'{100 * x:.{n}f}'; rg = lambda x, n=0: (f'{x.min():.{n}f}', f'{x.max():.{n}f}')
V['Rows'] = '\n'.join(f"{NAME[c]} & {f(r.correct_simple)} & {f(r.correct_no_selector)} & \\textbf{{{f(r.correct_network)}}} & {r.simple * W[c]:.2f} & {W[c]:.2f} & {r.linear_same_correct * W[c]:.2f} & \\textbf{{{r.network * W[c]:.2f}}} \\\\" for c, r in m.iterrows())
assert (m.network_hi < 1).all() and (m.lost_hi <= .005).all() and (m.network_vs_linear_hi < 1).all() and m.linear_covers.all() and (t.network_vs_linear < 1).all()
V['SaveMin'], V['SaveMax'] = rg(100 * (1 - m.network)); V['SaveLo'], V['SaveHi'] = f'{100 * (1 - m.network_hi.max()):.0f}', f'{100 * (1 - m.network_lo.min()):.0f}'; V['SaveSizeMin'], V['SaveSizeMax'] = rg(100 * (1 - ms.network)); V['LostMin'], V['LostMax'] = rg(100 * (m.correct_no_selector - m.correct_network), 1); V['LostHi'] = f'{100 * m.lost_hi.max():.2f}'
V['LinMin'], V['LinMax'] = rg(100 * (1 - m.linear_same_correct)); V['NetLinMin'], V['NetLinMax'] = rg(100 * (1 - m.network_vs_linear)); V['GainMin'], V['GainMax'] = rg(100 * (m.correct_no_selector - m.correct_simple)); V['SimpleLostMin'], V['SimpleLostMax'] = rg(100 * (1 - m.correct_simple)); V['CostMin'], V['CostMax'] = rg(1 / m.simple, 1); V['OkSimpleMin'], V['OkSimpleMax'] = rg(100 * m.correct_simple); V['OkNetMin'], V['OkNetMax'] = rg(100 * m.correct_network)
p = {(o, k): pd.read_csv(D / f'rx_parts{o}_{k}.csv').set_index('part').cycles for o in ('-O3', '-Os') for k in ('network', 'linear')}; q = p['-O3', 'network']; k = lambda x: f'{x / 1e3:.1f}'
V['Joint'], V['Dec'], V['First'], V['Rest'], V['Simple'] = f"{q['joint attempt'] / 1e6:.2f}", f"{(q['round 1'] + q['rounds 2 and 3']) / 1e6:.2f}", f"{q['round 1'] / 1e6:.2f}", f"{q['rounds 2 and 3'] / 1e6:.2f}", f"{q['simple'] / 1e3:.0f}"; V['Feat'], V['Peek'] = f"{q['features 1'] / 1e3:.0f}", f"{q['peek'] / 1e3:.0f}"; V['Judge'], V['JudgeLin'] = f"{q['one judgement']:.0f}", f"{p['-O3', 'linear']['one judgement']:.0f}"
c = {o: pd.read_csv(D / f'rx_chip{o}.csv') for o in ('-O3', '-Os')}; V['ChipBlocks'] = str(len(c['-O3'])); V['ChipDiff'] = f"{100 * max(abs(x.cycles.sum() / x.cycles_from_parts.sum() - 1) for x in c.values()):.1f}"; V['Params'] = str(sum(16 * (n + 1) + 17 for n in (8, 8, 6, 13, 13, 11)))
V['MsAll'], V['MsNet'] = f"{W['EPA'] / .064:.0f}", f"{m.network['EPA'] * W['EPA'] / .064:.0f}"
rc = pd.read_csv(D.parent / 'redcap/rc_test.csv'); r = rc[(rc.main) & (rc.build == '-O3')].set_index('channel'); U = r.Mcycles_no_selector; RN = {'TDL-A30': 'TDL-A', 'TDL-C300': 'TDL-C', 'TDL-B100': 'TDL-B$^\\ddagger$', 'robot1': 'Factory route'}
V['RcRows'] = '\n'.join(f"{RN[a]} & {f(x.correct_simple)} & {f(x.correct_no_selector)} & \\textbf{{{f(x.correct_network)}}} & {x.simple * U[a]:.1f} & {U[a]:.1f} & {x.linear_same_correct * U[a]:.1f} & \\textbf{{{x.network * U[a]:.1f}}} \\\\" for a, x in r.iterrows())
assert (r.network_hi < 1).all() and (r.lost_hi <= .005).all() and (r.network_vs_linear_hi < 1).all() and r.linear_covers.all()
V['RcSaveMin'], V['RcSaveMax'] = rg(100 * (1 - r.network)); V['RcLostMax'] = f'{100 * (r.correct_no_selector - r.correct_network).max():.1f}'; V['RcNetLinMin'], V['RcNetLinMax'] = rg(100 * (1 - r.network_vs_linear)); V['RcLinMin'], V['RcLinMax'] = rg(100 * (1 - r.linear_same_correct)); V['RcGainMin'], V['RcGainMax'] = rg(100 * (r.correct_no_selector - r.correct_simple)); V['RcCostMin'], V['RcCostMax'] = rg(1 / r.simple, 1)
pr = pd.read_csv(D.parent / 'redcap/parts-O3.csv').set_index('part').cycles; V['RcJoint'], V['RcIter'] = f"{pr['joint attempt'] / 1e6:.1f}", f"{pr['decoder iteration'] / 1e6:.2f}"
T1 = 12e-3; q = pd.read_csv(D / 'rx_parts-O3_network.csv').set_index('part').cycles                       # deadline of NB-IoT: 12 ms
dec = q['round 1'] + q['rounds 2 and 3']; V['ClkWorst'] = f"{round((q['simple'] + dec + 4 * (q['joint attempt'] + dec)) / T1 / 1e7) * 10}"; V['RcMinM'], V['RcMaxM'] = (f'{x:.1f}' for x in ((r.network * U).min(), (r.network * U).max()))
dl = pd.read_csv(D / 'deadline.csv'); w = lambda f: rg(100 * (1 - dl[dl.MHz == f].work)); V['ClkOne'] = f"{(q['joint attempt'] + dec) / T1 / 1e6:.0f}"; assert int(V['ClkOne']) < 120
(V['DlLowMin'], V['DlLowMax']), (V['DlMidMin'], V['DlMidMax']), (V['DlHighMin'], V['DlHighMax']) = w(130), w(165), w(400); V['DlLost'] = f"{100 * (dl.correct_fixed - dl.correct_network)[dl.MHz.isin([130, 165, 400])].max():.1f}"; e = dl[dl.MHz == 130]; V['DlGainMin'], V['DlGainMax'] = rg(100 * (e.correct_network - e.correct_simple))
cr = pd.read_csv(D / 'crowd.csv').fillna(0); cs = lambda k, x: cr[(cr['mode'] == 'total') & (cr.cells == k) & (cr.second_dB == x)]; (V['CrOneMin'], V['CrOneMax']), (V['CrSixMin'], V['CrSixMax']), (V['CrTwoMin'], V['CrTwoMax']) = (rg(100 * cs(*k).gain) for k in ((1, 0), (2, -6), (2, 0))); V['CrTold'], V['CrNet'] = (f'{100 * cs(2, 0)[k].mean():.0f}' for k in ('told_up_to_three', 'correct_network')); V['CrSaveMin'], V['CrSaveMax'] = rg(100 * (1 - cr.work)); assert (cr.lost_hi <= .005).all() and (cr.work_hi < 1).all()
ivl = lambda x: (f'{100 * (1 - x.network_vs_linear_hi.max()):.0f}', f'{100 * (1 - x.network_vs_linear_lo.min()):.0f}'); V['NetLinLo'], V['NetLinHi'] = ivl(m); V['RcNetLinLo'], V['RcNetLinHi'] = ivl(r); V['OverMin'], V['OverMax'] = rg(m.network / m.simple, 1)
st = pd.read_csv(D.parent / 'redcap/stopping.csv'); V['StopMin'], V['StopMax'] = rg(100 * st.saved_stopping); assert (st.correct_stopping <= st.correct_network + .0003).all()
wa, wr = pd.read_csv(D / 'wait.csv'), pd.read_csv(D.parent / 'redcap/wait.csv'); assert all(abs(x[x.wait == 1].saved_network.to_numpy() - x[x.wait == 0].saved_network.to_numpy()).max() < .002 for x in (wa, wr)); V['WaitClk'] = f'{wa[wa.wait == 1].one_attempt_with_decoding.max() / .012:.0f}'
cb, cc = pd.read_csv(D / 'rx_chip-O3.csv'), pd.read_csv(D.parent / 'redcap/rc_chip-O3_16.csv'); V['ChipBlock'] = f'{100 * abs(cb.cycles / cb.cycles_from_parts - 1).max():.0f}'; V['RcChipN'], V['RcChipDiff'] = str(len(cc)), f'{100 * (1 - cc.cycles.sum() / cc.cycles_from_parts.sum()):.0f}'
hq = pd.read_csv(D.parent / 'redcap/harq_test.csv').set_index(['second_channel', 'channel', 'receiver']); hx = lambda k: hq.xs(k, level='receiver'); hn, hl = hx('network_late'), hx('linear_late')
V['HqSaveMin'], V['HqSaveMax'] = rg(100 * hn.saved_both); V['HqLost'] = f'{100 * hn.lost_both.max():.1f}'; V['HqPoorMin'], V['HqPoorMax'] = rg(100 * hx('network').lost_both, 1); V['HqLinMin'], V['HqLinMax'] = rg(100 * (1 - hn.Mcycles_both / hl.Mcycles_both)); V['HqMore'] = f'{100 * hn.more_transmissions.max():.1f}'; assert (hn.saved_both_lo > 0).all() and (hn.lost_both <= .005).all() and (hn.more_transmissions <= .005).all() and (hn.cost_vs_linear_hi < 1).all()
hb = pd.read_csv(D / 'harq_test.csv').set_index(['second_channel', 'channel', 'receiver']); bx = lambda k: hb.xs(k, level='receiver'); bn, bl = bx('network_late'), bx('linear_late'); assert (bn.saved_both_lo > 0).all() and (bn.lost_both <= .005).all() and (bn.more_transmissions <= .005).all() and (bn.cost_vs_linear_hi < 1).all() and (bn.correct_both > bl.correct_both).all()
V['HbSaveMin'], V['HbSaveMax'] = rg(100 * bn.saved_both); V['HbLost'] = f'{100 * bn.lost_both.max():.1f}'; V['HbPoorMax'] = f"{100 * bx('network').lost_both.max():.1f}"; V['HbLinMin'], V['HbLinMax'] = rg(100 * (1 - bn.Mcycles_both / bl.Mcycles_both))
rp = pd.read_csv(D / 'rep_test.csv').set_index(['other_cell', 'signal', 'copies', 'receiver']); ra = lambda k, s='weak', m='same': rp.xs((m, s, k), level=['other_cell', 'signal', 'receiver']); rn = rp.xs('network', level='receiver'); rw = rn.xs('weak', level='signal'); assert (rn.lost <= .005).all() and (rw.saved_lo > 0).all() and (rn.saved >= -.01).all()
p1 = lambda x: f'{100 * x:.0f}'; V['RpNetOne'], V['RpSimOne'], V['RpSimSixteen'] = p1(ra('network').correct[1]), p1(ra('simple').correct[1]), p1(ra('simple').correct[16]); V['RpFullThirty'], V['RpSimThirty'] = (f"{100 * ra(k).correct[32]:.1f}" for k in ('full', 'simple')); V['RpSaveMin'], V['RpSaveMax'] = rg(100 * rw.saved); V['RpLost'] = f'{100 * rn.lost.max():.1f}'; V['RpTop'] = p1(rw.xs('same', level='other_cell').saved[2048]); V['RpRandGain'] = f"{100 * (ra('full', m='random').correct - ra('simple', m='random').correct)[lambda x: x.index >= 2].max():.0f}"; assert (abs(ra('full').correct - ra('simple').correct)[lambda x: x.index >= 128] < .004).all()
sg = pd.read_csv(D / 'starts_test.csv'); sg = sg[sg.channel != 'all'].set_index(['channel', 'receiver']); sx = lambda k: sg.xs(k, level='receiver'); sn, so = sx('network, new starts'), sx('network, letter starts'); s2 = sx('new starts, 2 attempts').correct - sx('old starts, 4 attempts').correct
assert (sx('full, new starts').more_lo > 0).all() and (sn.total_vs_old_network_hi < 1).all() and (sn.total_vs_linear_hi < 1).all() and (sn.lost_vs_new_full_hi <= .005).all() and (sn.saved_vs_new_full_lo > 0).all() and len(sn) == 4
V['StMoreMin'], V['StMoreMax'] = rg(100 * (sn.correct - so.correct), 1); V['StTwo'] = f'{np.ceil(1000 * abs(s2).max()) / 10:.1f}'; V['StSaveMin'], V['StSaveMax'] = rg(100 * sn.saved_vs_new_full); V['StLost'] = f'{100 * sn.lost_vs_new_full.max():.1f}';
GP = D.parent / 'gpu'; bt, bb, br = (pd.read_csv(GP / f'big_{x}.csv') for x in ('test', 'bins', 'repeat')); assert len(bt) == 8 and (bt.n == 1000000).all() and (bt.lost_hi <= .005).all() and (bt.cost_vs_linear_hi < 1).all()
z = br.groupby(['receiver', 'repeat'])[['lost', 'cost_vs_linear']].mean(); assert len(z) == 20 and (z.lost <= .005).all() and (z.cost_vs_linear < 1).all()                                       # ten retrainings per receiver
dv = [abs(100 * (x.saved - (1 - y.network))) for w, y_ in (('nb', m), ('rc', r)) for c, y in y_.iterrows() for x in bt[(bt.receiver == w) & (bt.channel == c)].itertuples()]; assert len(dv) == 7; V['BgDiff'] = f'{np.ceil(10 * max(dv)) / 10:.1f}'
bs = lambda w, q: rg(100 * bb[(bb.receiver == w) & (bb.snr_from == q)].groupby('sir_from').saved.mean()); (V['BgWeakMin'], V['BgWeakMax']), (V['BgStrMin'], V['BgStrMax']), (V['BgRcWeakMin'], V['BgRcWeakMax']), (V['BgRcStrMin'], V['BgRcStrMax']) = bs('nb', 5), bs('nb', 20), bs('rc', 0), bs('rc', 15); V['BgLost'] = f'{100 * bb.lost.max():.1f}'
sl = pd.read_csv(D / 'starts_linear.csv'); sl = sl[sl.starts == 'new']; assert len(sl) == 4 and (sl.hi < 1).all() and sl.covered.all(); V['StLinMin'], V['StLinMax'] = rg(100 * (1 - sl.network_vs_linear)); V['JointB'] = f"{pd.read_csv(D / 'starts_parts-O3_network.csv').set_index('part').cycles_letter_starts['joint attempt'] / 1e6:.2f}"
si, sm = pd.read_csv(GP / 'sir.csv'), pd.read_csv(GP / 'sir_mean.csv').set_index(['receiver', 'sir_from']); assert len(si) == 72 and si.n.sum() == 8000000 and (si.cost_vs_linear_hi < 1).all() and (si.lost_hi <= .003).all()          # nine SIR ranges, eight channels
for w, k in (('nb', 'Si'), ('rc', 'SiRc')):
    lo, hi = sm.loc[(w, -3)], sm.loc[(w, 13)]; V[k + 'SimLow'], V[k + 'FullLow'], V[k + 'NetLow'], V[k + 'SavLow'], V[k + 'SavHigh'] = (f'{100 * x:.0f}' for x in (lo.correct_simple, lo.correct_full, lo.correct_network, lo.saved, hi.saved)); V[k + 'LeadLow'], V[k + 'LeadHigh'] = (f'{100 * (1 - x.cost_vs_linear):.0f}' for x in (lo, hi))
ga = sorted(100 * (sm.loc[(w, 13)].correct_full - sm.loc[(w, 13)].correct_simple) for w in ('nb', 'rc')); V['SiGainHigh'] = f'{ga[1]:.0f}'; assert f'{ga[0]:.0f}' == V['SiGainHigh']; V['SiLost'] = f'{np.ceil(1000 * si.lost.max()) / 10:.1f}'
# --- cells that are not aligned (3gpp/real): the main table and figure
E = D.parent / 'real'; ol = pd.read_csv(E / 'confirm.csv'); assert len(ol) == 8 and ol[['H1', 'H2', 'H3', 'H4']].all().all(); co = pd.read_csv(E / 'confirm_sync.csv'); assert len(co) == 8 and co[['S1', 'S2', 'S3']].all().all() and [*zip(co[~co.S4].receiver, co[~co.S4].channel)] == [('nb', 'ETU')] and (co.n == co.receiver.map(dict(nb=60000, rc=40000))).all()          # S4 failed on ETU, as the letter says          # ol: assumed errors of the offsets, only for the receiver without correction; co: offsets measured by the device
assert (co[co.receiver == 'rc'].M_full / co[co.receiver == 'rc'].M_simple).between(1.75, 2).all() and (co.against_one_lo > 0).all() and (co.against_linear_lo > 0).all(); nm = {'EPA': 'EPA', 'ETU': 'ETU', 'EVA': 'EVA$^\\ddagger$', 'robot1': 'Factory route', 'TDL-A30': 'TDL-A', 'TDL-C300': 'TDL-C', 'TDL-B100': 'TDL-B$^\\ddagger$'}
eq = lambda r, k: r.M_network / (1 - r['against_' + k]); P0 = {w: pd.read_csv(E / f'parts_{w}.csv').set_index('part') for w in ('nb', 'rc')}
# third part of the protocol: real checksum, places of the decisions, information rule, faster decoders
import os; E3 = Path(os.environ.get('LETTER_DEV', E)); old = co; co = pd.read_csv(E3 / 'ablation.csv').rename(columns=dict(simple_correct='simple', full_correct='full', network_correct='network', simple_M='M_simple', full_M='M_full', network_M='M_network', perfect_M='M_perfect')); assert len(co) == 8 and (co.n == co.receiver.map(dict(nb=60000, rc=40000))).all()
RV = ('linear', 'one', 'decoder', 'information', 'lazy'); PL = ('before_decoding', 'inside_decoder', 'before_joint', 'all_but_joint'); fd = pd.read_csv(E3 / 'decoder_cost.csv'); assert co[['covered_' + k for k in RV + PL if k != 'inside_decoder']].all().all() and not co[co.receiver == 'nb'].covered_inside_decoder.any() and co[co.receiver == 'rc'].covered_inside_decoder.all()
assert (co.saved_lo >= .3).all() and (co.lost_hi <= .005).all() and all((co.loc[co['covered_' + k], f'against_{k}_lo'] > 0).all() for k in RV + PL) and (co.packets_with <= 1e-4 * co.n).all() and (fd[fd.faster == 10].lost <= .005).all()
f10 = fd[fd.faster == 10].groupby('receiver').saved.mean(); assert f10.rc >= .25 and f10.nb >= .35; assert 'LETTER_DEV' in os.environ or co.real_checksum.all(); wa_ = pd.read_csv(E3 / 'crc_waste.csv'); assert len(wa_) == 8
def row(r, n): return f"{nm[r.channel]} & {f(r.simple)} & {f(r.full)} & \\textbf{{{f(r.network)}}} & {r.M_simple:.{n}f} & {r.M_full:.{n}f} & {eq(r, 'decoder'):.{n}f} & {eq(r, 'one'):.{n}f} & {eq(r, 'information'):.{n}f} & {eq(r, 'linear'):.{n}f} & \\textbf{{{r.M_network:.{n}f}}} & {r.M_perfect:.{n}f} & {f(r.saved)} [{f(r.saved_lo)}, {f(r.saved_hi)}] \\\\"
A, B_ = (co[co.receiver == w] for w in ('nb', 'rc')); V['Rows'], V['RcRows'] = ('\n'.join(row(r, n) for _, r in x.iterrows()) for x, n in ((A, 2), (B_, 1))); V['N'], V['RcN'] = (str(x.n.iloc[0] // 1000) for x in (A, B_)); assert (B_.M_simple > B_.M_network).all()
Ao, Bo = (old[old.receiver == w] for w in ('nb', 'rc'))          # second part: errors of the measured offsets, loss against true offsets
V['Wrong'] = f'{co.wrong_decodings.sum() / 1e6:.1f}'; V['False'] = {0: 'none'}.get(int(co.passed_wrong.sum()), str(int(co.passed_wrong.sum()))); V['Crc'] = f"{int(np.ceil(pd.read_csv(E / 'crc_cost.csv').cycles.max() / 100) * 100):,}".replace(',', '\\,'); V['RcFast'], V['NbFast'] = (f'{100 * f10[w]:.0f}' for w in ('rc', 'nb')); V['RcStopMin'], V['RcStopMax'] = rg(B_.simple_stop_M, 1); V['RcTimes'] = f'{(B_.M_network / B_.simple_stop_M).mean():.1f}'; V['Verdict'] = 'all held except one, on ETU, reported below.'
def two(k, x, n=0): V[k + 'Min'], V[k + 'Max'] = rg(100 * x, n)
up = lambda x: f'{np.ceil(1e4 * x - 1e-6) / 100:.2f}'; V['LostMax'], V['RcLostMax'] = up(A.lost.max()), up(B_.lost.max())
for p_, x in (('', A), ('Rc', B_)):
    for k, c_ in (('Gain', x.full - x.simple), ('Save', x.saved), ('Perf', x.of_perfect), ('NetInfo', x.against_information), ('NetOne', x.against_one), ('NetLin', x.against_linear)): two(p_ + k, c_)
two('Waste', wa_.into_lost); two('Keep', ol.gain_kept_uncorrected); V['RcBehind'], V['Behind'] = (f'{100 * x.behind_true.max():.1f}' for x in (Bo, Ao)); assert Ao.loc[Ao.behind_true.idxmax()].channel == 'ETU'; two('Id', wa_.identity, 1); V['EtRc'], V['EnRc'] = f'{np.ceil(100 * Bo.etau_median.max()) / 100:.2f}', f'{np.ceil(Bo.enu_median.max()):.0f}'; V['LinTop'] = f'{100 * co.against_linear.max():.0f}'; n0 = P0['nb'].network; V['Joint'] = f"{n0['joint attempt'] / 1e6:.2f}"; V['Judge'] = f"{n0['one judgement']:.0f}"
r0 = P0['rc'].cycles; V['RcJoint'] = f"{r0['joint attempt'] / 1e6:.1f}"; V['RcJudge'] = f'{np.ceil((5 * 1180 + 2 * 20000) / 1000):.0f}\\,000'; V['RcParams'] = str(sum(16 * (n + 1) + 17 for n in (6, 10, 6, 7, 11)))          # judgements and features of RedCap: real/costs.py
V['Chance'] = f"{100 * (r0['joint attempt'] + r0['scaling'] + 2 * 1180 + 20000 + r0['decoder start'] + 20 * r0['decoder iteration']) / 400e6:.1f}"
sw = pd.read_csv(E / 'sweep.csv').set_index(['receiver', 'what', 'unit', 'value']).sort_index(); fu = lambda w, k, u, v: sw.loc[(w, k, u, v)]; zero = {w: fu(w, 'offset, corrected', 'us', 0).full for w in ('nb', 'rc')}; dr = lambda k, u, v, W_=('nb', 'rc'): f'{100 * max(zero[w] - fu(w, k, u, v).full for w in W_):.1f}'
V['OffOne'] = dr('offset, not corrected', 'us', 1, ('rc',)); me = 'measured with error'; V['ErrHalf'], V['ErrOne'] = (max(dr(me, 'us', u), dr(me, 'Hz', h), key=float) for u, h in ((.5, 50), (1, 100))); two('Async', pd.Series([(lambda q: q.full - q.simple)(fu(w, 'cells not aligned at all', 'us', 71)) for w in ('nb', 'rc')]))
sb = pd.read_csv(E3 / 'crc_sir.csv').groupby(['receiver', 'sir_from'])[['simple', 'full', 'network', 'M_full', 'M_network']].mean(); sb['saved'] = 1 - sb.M_network / sb.M_full
for w, k in (('nb', 'Si'), ('rc', 'SiRc')): g = sb.loc[w]; V[k + 'Sim'], V[k + 'Net'] = (f'{100 * x:.0f}' for x in (g.simple[-3], g.network[-3])); two(k + 'Sav', g.saved)
two('Hi', pd.Series([(sb.loc[(w, 13)].full - sb.loc[(w, 13)].simple) for w in ('nb', 'rc')]))
fc = pd.concat([pd.read_csv(x) for x in sorted(E.glob('full_*.csv'))]); V['ChipN'] = str(len(fc)); V['ChipDiff'] = f'{100 * max(abs(1 - x.cycles.sum() / x.cycles_from_parts.sum()) for x in (pd.concat([pd.read_csv(y) for y in E.glob(f"full_{w}_*.csv")]) for w in ("nb", "rc"))):.0f}'
en, bu = pd.read_csv(E / 'energy.csv'), pd.read_csv(E / 'budget.csv').set_index('use').saved; er, eb = (en[en.receiver == w] for w in ('rc', 'nb')); two('EnSave', er.saved_uJ / 100); two('EnRc', er.saved_reception); two('EnNb', eb.saved_reception); V['EnRadio'] = f'{er.radio_uJ.iloc[0]:.0f}'          # estimate from published power figures (energy.py)
V['EnAbout'] = f'{10 * round(10 * er.saved_reception.mean())}'; V['EnPoll'] = f"{100 * bu['connected, one packet and answer every 100 ms']:.0f}"; V['EnHour'] = f"{np.ceil(1e4 * bu['one report per hour, budget without sending'].max()) / 100:.2f}"
td = pd.read_csv(E3 / 'crc_tradeoff.csv'); td = td[td.receiver == 'rc']; at = lambda k, x: (lambda g: 100 * (1 - np.interp(x, g.lost, g.work)))(td[td.rule == k].drop_duplicates('lost').sort_values('lost'))          # RedCap: saved cycles at a given loss of packets
ne = td[td.rule == 'network']; assert abs(100 * (1 - ne[ne.price == 400].work.iloc[0]) - 100 * (1 - (B_.M_network / B_.M_full)).mean()) < .2 and all((100 * (1 - r.work) > at(k, r.lost)) for r in ne.itertuples() for k in ('linear', 'one', 'information', 'decoder') if td[td.rule == k].lost.min() <= r.lost <= td[td.rule == k].lost.max())          # the networks lie above every rule
V['TrPrices'] = {8: 'eight'}[len(ne)]; V['TrNet'], V['TrLin'], V['TrInf'], V['TrDec'] = (f'{at(k, 2e-4):.0f}' for k in ('network', 'linear', 'information', 'decoder'))
# fourth part: every set of places, thresholds alone or together, other conditions
cd = pd.read_csv(E / 'coordination.csv').set_index(['receiver', 'policy', 'channel']).sort_index(); ct = lambda w, k: cd.loc[(w, k)]; assert all(abs(ct(w, 'places ' + a).saved - x.set_index('channel')['saved_' + b]).max() < .004 for w, x in (('rc', B_), ('nb', A)) for a, b in (('before', 'before_decoding'), ('joint', 'before_joint')))          # agrees with the third part
BARS = (('In decoder', 'inside'), ('Before decoding', 'before'), ('Before joint', 'joint'), ('Both at decoder', 'before+inside'), ('Before dec., joint', 'before+joint'), ('In decoder, joint', 'inside+joint'))
def matched_cycles(w, k):
    rows = ct(w, 'places ' + k)
    assert len(rows) == 4 and rows.index.is_unique
    if not rows.covered.eq(True).all():
        # No endpoint substitution or averaging a partial set of channels.
        assert (w, k) == ('nb', 'inside') and rows.covered.eq(False).all()
        return None
    return 100 * (1 - rows.saved)

rel = {w: {n: matched_cycles(w, k) for n, k in BARS} |
       {'Everywhere': 100 * (1 - x.saved), 'Perfect': 100 * x.M_perfect / x.M_full}
       for w, x in (('rc', B_), ('nb', A))}
V['RelRcNetwork'], V['RelNbNetwork'] = (f"{rel[w]['Everywhere'].mean():.0f}" for w in ('rc', 'nb')); V['OneRc'], V['OneNb'] = (f"{min(rel[w][n].mean() for n, k in BARS if '+' not in k and rel[w][n] is not None):.0f}" for w in ('rc', 'nb')); V['PairRc'], V['PairNb'] = f"{rel['rc']['Before dec., joint'].mean():.0f}", f"{rel['nb']['In decoder, joint'].mean():.0f}"
pa, pn = ct('rc', 'places before+joint'), ct('nb', 'places inside+joint'); assert (pa.lo > 0).all(); two('PairRc', pa.fewer)
assert pa.covered.eq(True).all() and pn.covered.eq(True).all()
etu = pn.loc['ETU']
assert etu.fewer < 0 and etu.lo < 0 < etu.hi
V['PairNbMean'] = f'{100 * pn.fewer.mean():.1f}'
V['EtuLow'] = f'{100 * etu.lo:.2f}'
V['EtuHigh'] = f'{100 * etu.hi:.2f}'
# Exploratory single-seed search. Retain only sets matching all four channels.
az = pd.read_csv(E / 'all_sets.csv')
assert not az.duplicated(['receiver', 'places', 'channel']).any()
assert az.groupby('receiver').places.nunique().to_dict() == dict(rc=30, nb=62)
eligible = az.groupby(['receiver', 'places']).filter(
    lambda x: len(x) == 4 and x.covered.eq(True).all())
assert eligible.groupby('receiver').places.nunique().to_dict() == dict(rc=26, nb=47)
am = eligible.groupby(['receiver', 'number', 'places']).saved.mean()
assert am['rc', 3].idxmax() == 135 and am['nb', 4].idxmax() == 2356
for w, prefix in [('rc', 'Rc'), ('nb', 'Nb')]:
    V[prefix + 'Eligible'] = str(eligible.loc[eligible.receiver == w, 'places'].nunique())
ag = lambda w, k: (lambda x: f'{100 * x:.1f}')((1 / (1 - ct(w, k).fewer) - 1).mean()); V['AloneRc'], V['AloneNb'] = ag('rc', 'network together against network alone'), ag('nb', 'network together against network alone'); va = lambda w: ct(w, 'value against network together').fewer.mean(); V['ValueRc'] = f"{100 * va('rc'):.0f}"; assert abs(va('nb')) < .005
ow = ct('nb', 'linear own cost'); assert (ow.lo > 0).all(); two('Own', ow.fewer); assert (ct('rc', 'linear own cost').fewer > ct('rc', 'linear together').fewer).all()
fl = fd[fd.faster == 10].groupby('receiver')[['saved', 'saved_linear']].mean(); V['FastRc'], V['FastNb'] = (f'{100 * (1 - (1 - fl.saved[w]) / (1 - fl.saved_linear[w])):.0f}' for w in ('rc', 'nb'))
ou = pd.read_csv(E / 'outside.csv'); assert len(ou) == 40 and (ou.saved_lo > 0).all(); og = ou.groupby(['condition', 'receiver']).mean(numeric_only=True); assert (og.lost <= .005).all(); V['OpLost'] = f'{np.ceil(1000 * og.lost.max()) / 10:.1f}'
for w, W_ in (('rc', 'Rc'), ('nb', 'Nb')):
    for c_, k in zip('ABC', ('p10', 'p05', 'p01')): x = og.loc[(k, w)]; V[f'OpLost{W_}{c_}'], V[f'OpSave{W_}{c_}'] = f'{100 * x.lost_full:.{0 if x.lost_full >= .02 else 1}f}', f'{100 * x.saved:.0f}'
    x = og.loc[('third', w)]; V['ThGain' + W_], V['ThSave' + W_], V['StSave' + W_] = f'{100 * (x.lost_simple - x.lost_full):.0f}', f'{100 * x.saved:.0f}', f"{100 * og.loc[('strong', w)].saved:.0f}"
tl = pd.read_csv(E / 'tail.csv'); tl['cut'] = 1 - tl.network / tl.full; V['TailRc'] = f"{100 * tl[tl.receiver == 'rc'].cut.mean():.0f}"; two('TailNb', tl[tl.receiver == 'nb'].cut)
used = set(__import__('re').findall(r'\\v([A-Z][A-Za-z]*)', (H / 'letter.tex').read_text())); assert used <= set(V), used - set(V); V = {k_: x for k_, x in V.items() if k_ in used}
(H / 'values.tex').write_text('% generated by assets.py\n' + ''.join(f'\\newcommand{{\\v{a}}}{{{b}}}\n' for a, b in V.items())); print(V)
plt.rcParams.update({'font.size': 8, 'font.family': 'serif', 'mathtext.fontset': 'cm', 'pdf.fonttype': 42}); N, C, G = '#2a78d6', '#eb6834', '#666666'
def chart(out, size, k=1, **o):
    """left: correct packets against SIR; right: full receiver against the time offset; colour = standard, line = method"""
    from matplotlib.lines import Line2D
    fg, ax = plt.subplots(1, 2, figsize=size, sharey=True); st = dict(net=dict(ls='-', marker='o', ms=2.6 * k, lw=1.3 * k), full=dict(ls='', marker='o', ms=5.4 * k, mfc='none', mew=.8 * k), simple=dict(ls='--', marker='s', ms=2.8 * k, lw=1.1 * k), off=dict(ls=':', marker='^', ms=3 * k, lw=1.3 * k), on=dict(ls='-', marker='D', ms=2.6 * k, lw=1.3 * k))
    for w, c in (('rc', C), ('nb', N)):
        g = sb.loc[w]
        for m, col in (('full', 'full'), ('net', 'network'), ('simple', 'simple')): ax[0].plot(g.index + 1, 100 * g[col], color=c, **st[m])
        for m, what in (('on', 'offset, corrected'), ('off', 'offset, not corrected')): g = sw.loc[(w, what, 'us')].full; g = pd.concat([pd.Series({0.: zero[w]}), g[g.index > 0]]); ax[1].plot(g.index, 100 * g, color=c, **st[m])
    for a, x, l, tk in zip(ax, ('SIR (dB)', 'Time offset (\u00b5s)'), ((-3, 15), (-.2, 6.2)), ([-2, 2, 6, 10, 14], [0, 2, 4, 6])): a.set_xlabel(x, fontsize=8 * k); a.set_xlim(*l); a.set_xticks(tk); a.set_ylim(0, 100); a.tick_params(labelsize=7.5 * k); a.grid(color='#e7e7e7', lw=.5); a.set_axisbelow(True); [a.spines[q].set_visible(False) for q in ('top', 'right')]
    ax[0].set_ylabel('Correct packets (%)', fontsize=8 * k); L = lambda m, l, c='#444444': Line2D([], [], color=c, label=l, **st[m]); kw = dict(frameon=False, fontsize=6.8 * k, handlelength=2, labelspacing=.25, borderaxespad=.2)
    ax[0].legend(handles=[L('full', 'Full'), L('net', 'Network'), L('simple', 'Simple')], loc='lower right', **kw); ax[1].legend(handles=[L('on', 'Corrected'), L('off', 'Not corrected')], loc='lower left', **kw)
    fg.legend(handles=[Line2D([], [], color=c, lw=3 * k, label=l) for c, l in ((C, 'RedCap'), (N, 'NB-IoT'))], loc='upper center', ncol=2, frameon=False, fontsize=8 * k, handlelength=1.2, borderaxespad=0); fg.tight_layout(pad=.3, rect=(0, 0, 1, .93)); fg.savefig(out, **o)
def saved(out, size, k=1, **o):
    """left: networks at some places only, cycles in percent of the full receiver at the same share of correct packets, bar = mean, dots = the four channels; middle: saving against SIR; right: RedCap, saving against the packets lost, one point per price of a lost packet"""
    fg, ax = plt.subplots(1, 3, figsize=size, width_ratios=(1.25, .9, 1.45)); a = ax[0]; K = tuple(rel['rc'])
    for w, c, dy in (('rc', C, -.2), ('nb', N, .2)):
        for i, n in enumerate(K):
            v = rel[w][n]
            if v is None:
                a.text(2, i + dy, 'N/A', va='center', color='#444444', fontsize=6 * k)
                continue
            a.barh(i + dy, v.mean(), .34, color=c)
            a.plot(v, [i + dy] * 4, '.', ms=2.2 * k, color='#222222', mew=0)
            a.text(v.max() + 2.5, i + dy, f'{v.mean():.0f}', va='center', fontsize=5.8 * k, color='#333333')
    a.set_yticks(range(len(K)), K, fontsize=7 * k); a.invert_yaxis(); a.set_xlim(0, 108); a.set_xticks(range(0, 101, 20)); a.set_xlabel('Clock cycles (full receiver = 100)', fontsize=8 * k); a.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=c, label=l) for c, l in ((C, 'RedCap'), (N, 'NB-IoT'))], loc='lower right', frameon=False, fontsize=6.8 * k, handlelength=1.1, borderaxespad=.2)
    for w, c, m, l in (('rc', C, 'o', 'RedCap'), ('nb', N, 's', 'NB-IoT')): g = sb.loc[w]; ax[1].plot(g.index + 1, 100 * g.saved, color=c, marker=m, ms=2.8 * k, lw=1.3 * k, label=l)
    for r, c, m, ls, l in (('network', C, 'o', '-', 'Network'), ('linear', '#222222', 's', '--', 'Linear'), ('information', '#555555', '^', ':', 'Information'), ('decoder', '#888888', 'D', '-.', 'Decoder')): g = td[td.rule == r].drop_duplicates('lost').sort_values('lost'); ax[2].plot(100 * g.lost, 100 * (1 - g.work), color=c, marker=m, ls=ls, ms=2.8 * k, lw=1.2 * k, label=l)
    z = ne[ne.price == 400].iloc[0]; ax[2].plot(100 * z.lost, 100 * (1 - z.work), 'o', ms=6.5 * k, mfc='none', mec=C, mew=.9 * k); pf = 100 * (1 - td[td.rule == 'perfect'].work.iloc[0]); ax[2].axhline(pf, color='#222222', lw=.9 * k); ax[2].text(.011, pf + 2.5, 'Perfect decision (no loss)', fontsize=6.8 * k, color='#333333'); ax[2].set_xscale('log')
    for b, x, l, tk in zip(ax[1:], ('SIR (dB)', 'Packets lost (percentage points)'), ((-3, 15), (.01, .7)), ([-2, 2, 6, 10, 14], [.01, .02, .05, .1, .2, .5])): b.set_xlabel(x, fontsize=8 * k); b.set_xlim(*l); b.set_xticks(tk); b.set_ylim(0, 100); b.set_yticks(range(0, 101, 20)); b.set_ylabel('Cycles saved (%)', fontsize=8 * k); b.legend(loc='lower right', ncol=1 if b is ax[1] else 2, columnspacing=.7, handletextpad=.4, frameon=False, fontsize=6.5 * k, handlelength=1.9, labelspacing=.2, borderaxespad=.2)
    for q, b in enumerate(ax): b.tick_params(labelsize=7.5 * k); b.grid(color='#e7e7e7', lw=.5, axis='both' if q else 'x'); b.set_axisbelow(True); [b.spines[z_].set_visible(False) for z_ in ('top', 'right')]
    ax[2].set_xticks([.01, .02, .05, .1, .2, .5], ['0.01', '0.02', '0.05', '0.1', '0.2', '0.5']); ax[2].minorticks_off(); fg.tight_layout(pad=.3, w_pad=1.2); fg.savefig(out, **o)
if __name__ == '__main__':
    saved(H / 'fig_saved.pdf', (7.1, 1.85))
    chart(H / 'fig_real.pdf', (3.45, 1.9))
    import sys
    if len(sys.argv) > 1: chart(sys.argv[1], (10, 5), 1.7, dpi=170)                   # large version for viewing
