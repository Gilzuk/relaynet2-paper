"""Exploration 1 of SEARCH.md, development data only."""
from core import *
import sys, time
SC = {'3 taps': (3, None), '7 taps': (7, None), '11 taps': (11, None), '3 taps, interferer 6 dB': (3, 6.)}; NP = (64, 256, 4096); LAM = (.1, 1., 10., 100.); MU = (.01, .03, .1, .3)
def data(q, taps, sir, F, m, T, nc=96, n=5000):
    g = np.random.default_rng(q); X, Y, C, Z = [], [], [], []
    for j in range(nc):
        s, y = chan(g, n + 60, (5, 10, 15)[j % 3], taps, sir); z = real(y, s); X.append(feats(z, s, 40, n, F)); Y.append(s[40:n]); Z.append(z[40:n]); C.append({a: cells(s, 40, n, *a) for a in m})
    return np.ascontiguousarray(np.concatenate(X)), np.concatenate(Y), np.concatenate(Z), {a: np.concatenate([c[a] for c in C]) for a in m}
def fit(a):
    name, H = a; taps, sir = SC[name]; F = taps - 1; tr = tcfg(taps); X, Y, Z, C = data(81000000 + taps + (100 if sir else 0), taps, sir, F, tr, 0); o = {}
    if H == 0: return {'ls': ridge(X, Y, np.zeros(X.shape[1]), 0), **{t: ridge(C[t], Z, np.zeros(C[t].shape[1]), 0) for t in tr}}
    return pretrain(H, X.shape[1], H, X, Y, .001, 25)
tcfg = lambda taps: [(2, 0), (2, taps - 3), (4, 0), (4, taps - 5)] if taps > 5 else [(2, 0), (4, 0)]
def test(a):
    name, b = a; taps, sir = SC[name]; F = taps - 1; n = 25000; s, y = chan(np.random.default_rng(82000000 + b), 4200 + n, 10, taps, sir); z = real(y); z = z if z[:104] @ s[:104] >= 0 else -z; o = {}; E = 4150; S = slice(E, 4200 + n - 5)
    lin = FIT[name, 0]
    def score(k, t): o[k] = np.mean((t[S][1:] * t[S][:-1]) != (s[S][1:] * s[S][:-1]))
    for Np in NP:
        lo = 4140 - Np; X = feats(z, s, lo, 4140, F); Y = s[lo:4140].copy()
        for lam in LAM:
            t = s.copy(); w = ridge(X, Y, lin['ls'], lam); L.dfe(len(z), E, F, 0, P(w), None, P(z), P(t)); score((Np, 'linear DFE', lam), t)
            for tc in tcfg(taps):
                m, T = tc; C = cells(s, lo, 4140, m, T); w = ridge(C, z[lo:4140], lin[tc], lam); r = z[lo:4140] - C @ w
                for p in (0, 4):
                    ar = ridge(np.stack([r[p - 1 - i:len(r) - 1 - i] for i in range(p)], 1), r[p:], np.zeros(p), 1.) if p else np.zeros(1); mean, tail = w[:2 ** (m + 1)].copy(), np.r_[w[2 ** (m + 1):], 0.]
                    t = s.copy(); L.trellis(len(z), E, m, T, p, P(mean), P(tail), P(ar), 1e9, P(z), P(t)); score((Np, f'trellis {2**m} states, tail {T}, AR {p}', lam), t)
        for H in (12, 24):
            for mu in MU:
                for ps in ((1,) if Np > 1000 else (1, 5)): W, v = adapt(*FIT[name, H], X, Y, mu, ps); t = s.copy(); L.dfe(len(z), E, F, H, P(W), P(v), P(z), P(t)); score((Np, f'network {H}', (mu, ps)), t)
    return o
if __name__ == '__main__':
    t0 = time.time(); J = [(k, H) for k in SC for H in (24, 12, 0)]
    with Pool(4) as p: FIT = dict(zip(J, p.map(fit, J, chunksize=1)))
    print('fits', time.time() - t0, flush=True); rows = []
    for name in SC:
        with Pool(4) as p: r = p.map(test, [(name, b) for b in range(48)], chunksize=1)
        d = pd.DataFrame(r).mean(); d.index = pd.MultiIndex.from_tuples(d.index, names=['pilots', 'receiver', 'setting']); rows += [dict(channel=name, pilots=a, receiver=b, setting=str(c), ber=x) for (a, b, c), x in d.items()]
    d = pd.DataFrame(rows); d.to_csv(HERE / 'explore1.csv', index=False, float_format='%.5g'); b = d.loc[d.groupby(['channel', 'pilots', 'receiver'], sort=False).ber.idxmin()]; print(b.pivot_table(index=['channel', 'receiver'], columns='pilots', values='ber', sort=False).to_string()); print(time.time() - t0)
