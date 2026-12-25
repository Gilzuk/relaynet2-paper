"""Amendment 1 of PROTOCOL.md. Usage: python tuned_echo.py WORKDIR -> tuned_echo.csv, tuned_echo_shift.csv"""
from common import *
MU = (.05, .1, .2, .3, .4, .6, .8); SNR = range(8, 16); RX = (('DFE+soft', 'dfe', 1, 'soft'), ('NN2+soft', 'tanh', 2, 'soft'), ('NN2+parity', 'tanh', 2, 'NN'))
c.w = np.load('codedgrid_slow.npz')['weights']
def chain(job):
    b, snr, rxs = job; x, H, N = c.inputs('Echo64', 10, 70, b); a = 10 ** (-snr / 20)
    info = np.random.default_rng([77010, b]).choice([-1., 1.], (F, 200)); out = []
    for kind, h, dec, mu in rxs:
        bits = info
        for ch, n in zip(H, N):
            t = c.source(bits, x[:P], x[P + 404 * F:]); p = np.r_[t[:P], np.zeros(len(t) - P)]
            W, v = (np.zeros(358), np.ones(1)) if kind == 'dfe' else start(h, 358, 'archive'); d, q, l = (np.empty(len(t)) for _ in range(3))
            y = c.forward(t, ch, n * a); fn(len(y), *WIN[358], h, 2 if kind == 'dfe' else 1, mu, W, v, y, p, d[:len(y)], q[:len(y)], l[:len(y)])
            q[P - 1] = p[P - 1]; bits = c.decode_data((q[SL] * q[P - 1:SL.stop - 1]).reshape(F, -1)[:, c.inv], dec)
        out.append((bits != info).sum())
    return out
# reproduction of the archive at step 0.05, 12 dB, blocks 0-39
e = run(chain, [(b, 12, [(*r[1:], .05) for r in RX]) for b in range(40)]); old = np.load('codedgrid_slow.npz')['counts'][4, :40][:, [0, 1, 3], 1]
print('blocks equal to the archive (of 40):', (e == old).sum(0), flush=True)
tune = run(chain, [(b, 12, [(*r[1:], m) for r in RX for m in MU]) for b in range(200, 400)]).mean(0).reshape(3, -1) / 7600
mu = [MU[i] for i in tune.argmin(1)]; print('tuning', dict(zip([r[0] for r in RX], tune.tolist())), 'chosen', mu, flush=True)
z = np.array([run(chain, [(b, s, [(*r[1:], m) for r, k in zip(RX, mu) for m in (k, .05)]) for b in range(800, 1200)]) for s in SNR]).reshape(len(SNR), 400, 3, 2) / 7600
w = np.random.default_rng(4).multinomial(400, np.full(400, 1 / 400), 10000) / 400; S = np.array(SNR); rows, sh = [], []
for k, lab in enumerate(('tuned', '0.05')):
    M, Q = z[..., k], (z[..., k] <= .001 + 1e-12).astype(float); bm, bq = np.einsum('ab,sbr->asr', w, M), np.einsum('ab,sbr->asr', w, Q)
    for j, r in enumerate(RX):
        for i, s in enumerate(SNR):
            lo, hi = np.quantile(bm[:, i, j] - bm[:, i, 0], [.025, .975]); pl, ph = 100 * np.quantile(bq[:, i, j] - bq[:, i, 0], [.025, .975])
            rows.append(dict(step=lab, mu=mu[j] if k == 0 else .05, receiver=r[0], snr=s, ber=M[i, :, j].mean(), pass_pct=100 * Q[i, :, j].mean(),
                diff_ber=(M[i, :, j] - M[i, :, 0]).mean(), lo=lo, hi=hi, diff_pass=100 * (Q[i, :, j] - Q[i, :, 0]).mean(), pass_lo=pl, pass_hi=ph))
        for crit, obs, bs in (('mean', M.mean(1) <= .001, bm <= .001), ('90% blocks', Q.mean(1) >= .9 - 1e-9, bq >= .9 - 1e-9)):
            f = lambda x, ax: np.where(x.any(ax), S[x.argmax(ax)], np.inf); o, B = f(obs, 0), f(bs, 1); d = B[:, j] - B[:, 0]
            sh.append(dict(step=lab, receiver=r[0], criterion=crit, first_dB=o[j], shift=o[j] - o[0], lo=np.quantile(d, .025, method='nearest'), hi=np.quantile(d, .975, method='nearest')))
pd.DataFrame(rows).to_csv(HERE / 'tuned_echo.csv', index=False, float_format='%.6g'); pd.DataFrame(sh).to_csv(HERE / 'tuned_echo_shift.csv', index=False)
print(pd.DataFrame(rows).to_string()); print(pd.DataFrame(sh).to_string())
