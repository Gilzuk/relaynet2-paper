"""Part A of PROTOCOL.md. Usage: python section_x.py WORKDIR -> section_x.csv"""
from common import *
S = HERE.parent / 'streaming'; rows = []
def add(test, D, hall_, hz, mu, tmu, e, t, ref):
    ok, tk = (e[:, :F] == 0).mean(1) * 100, (t[:, :F] == 0).mean(1) * 100
    lo, hi = boot(tk - ok, [1, D, hz])
    rows.append(dict(test=test, inputs=D, hall=hall_, hz=hz, mu=mu, twin_mu=tmu, trials=len(e), payload_symbols=len(e) * 404 * F,
        disagree=int(e[:, F].sum()), reproduced=ref, nn2_correct_pct=ok.mean(), twin_correct_pct=tk.mean(), twin_minus_nn2_pp=(tk - ok).mean(),
        lo=lo, hi=hi, nn2_ber=e[:, :F].sum() / len(e) / 7600, twin_ber=t[:, :F].sum() / len(t) / 7600)); print(rows[-1], flush=True)
for L, B in ((120, 60), (300, 150)):
    old = pd.read_csv(HERE.parent / 'transfer200/matched_relay/factory_46.csv')
    for hz in (5, 20, 70):
        z = run(hall_trial, [(b, L, B, hz, [(46, 'tanh', 2, 'archive', .05), (46, 'twin', 2, 'archive', .05)]) for b in range(400, 600)])
        o = old[(old.length == L) & (old.hz == hz) & (old.db == 14) & (old.method == 'NN2soft') & old.trial.between(400, 599)].sort_values('trial')
        ref = int((o.relay_errors.to_numpy() == z[:, 0, :F].sum(1)).sum()) if len(o) == 200 else 'no archive rows'
        add('fixed destination', 46, f'{L}x{B}', hz, .05, .05, z[:, 0], z[:, 1], ref)
ch = pd.read_csv(S / 'tuned_steps_choice.csv').set_index(['receiver', 'hz']).mu
fr = np.load(S / 'tuned_steps_frames.npz'); names = list(fr['variants'])
for D, r in ((46, 'NN94'), (22, 'NN22')):
    for h, hz in enumerate((5, 20, 70)):
        tw = run(hall_trial, [(b, 120, 60, hz, [(D, 'twin', 2, 'archive', m) for m in MUS]) for b in range(2600, 4600)])
        tm = MUS[int(np.argmax((tw[:, :, :F] == 0).mean((0, 2))))]; mu = float(ch[r, hz])
        z = run(hall_trial, [(b, 120, 60, hz, [(D, 'tanh', 2, 'archive', mu), (D, 'twin', 2, 'archive', tm)]) for b in range(4600, 6600)])
        ref = fr['test'][:, h, names.index(f'{r}_mu{mu:g}')]
        add('streaming, tuned', D, '120x60', hz, mu, tm, z[:, 0], z[:, 1], int((ref == z[:, 0, :F]).all(1).sum()))
pd.DataFrame(rows).to_csv(HERE / 'section_x.csv', index=False, float_format='%.6g')
