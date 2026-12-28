"""Exploration 2 of SEARCH.md, development data only. Conditions: SNR, SIR of the interferer, impulses (share, power)."""
from core import *
import sys, time
SC = {'SNR 20, SIR 14': (20, 14., None), 'SNR 20, SIR 10': (20, 10., None), 'SNR 15, SIR 10': (15, 10., None), 'SNR 15, impulses 5%': (15, None, (.05, 2.))}
NP = (32, 64, 256, 4096); LAM = (.3, 3., 30., 300.); MU = (.003, .01, .03, .1, .3); TC = ((2, 0), (4, 0)); AR = (0, 2, 5); F = 2
lag = lambda r, p: np.stack([r[p - 1 - i:len(r) - 1 - i] for i in range(p)], 1)
def fit(a):
    name, H = a; snr, sir, imp = SC[name]; g = np.random.default_rng(83000000 + list(SC).index(name)); X, Y, Z, C = [], [], [], {t: [] for t in TC}; n = 5000
    for j in range(192):
        s, y = chan(g, n, snr + (-4, 0, 4)[j % 3], 3, sir, imp=imp); z = real(y, s); X.append(feats(z, s, 40, n - 10, F)); Y.append(s[40:n - 10]); Z.append(z[40:n - 10]); [C[t].append(cells(s, 40, n - 10, *t)) for t in TC]
    X = np.ascontiguousarray(np.concatenate(X)); Y = np.concatenate(Y)
    if H: return pretrain(H, 13, H, X, Y, .001, 20)
    o = {'ls': ridge(X, Y, np.zeros(13), 0)}
    for t in TC:
        w = o[t] = ridge(np.concatenate(C[t]), np.concatenate(Z), np.zeros(C[t][0].shape[1]), 0); R = [z - c @ ridge(c, z, w, 1.) for z, c in zip(Z, C[t])]
        for p in AR[1:]: o[t, p] = ridge(np.concatenate([lag(r, p) for r in R]), np.concatenate([r[p:] for r in R]), np.zeros(p), 0)
    return o
def test(a):
    name, b = a; snr, sir, imp = SC[name]; n = 25000; s, y = chan(np.random.default_rng(84000000 + b), 4200 + n, snr, 3, sir, imp=imp); z = real(y); z = z if z[:104] @ s[:104] >= 0 else -z; o = {}; E = 4150; S = slice(E, 4200 + n - 5); lin = FIT[name, 0]
    def score(k, t): o[k] = np.mean((t[S][1:] * t[S][:-1]) != (s[S][1:] * s[S][:-1]))
    for Np in NP:
        lo = 4140 - Np; X = feats(z, s, lo, 4140, F); Y = s[lo:4140].copy()
        for lam in LAM:
            t = s.copy(); w = ridge(X, Y, lin['ls'], lam); L.dfe(len(z), E, F, 0, P(w), None, P(z), P(t)); score((Np, 'linear DFE', lam), t)
            for tc in TC:
                C = cells(s, lo, 4140, *tc); w = ridge(C, z[lo:4140], lin[tc], lam); r = z[lo:4140] - C @ w; v = np.median(r ** 2) / .455
                for p in AR:
                    ar = ridge(lag(r, p), r[p:], lin[tc, p], lam * v) if p else np.zeros(1)
                    for c in (1e9, 9 * v, 4 * v): t = s.copy(); L.trellis(len(z), E, tc[0], 0, p, P(w), P(np.zeros(1)), P(ar), c, P(z), P(t)); score((Np, f'trellis {2 ** tc[0]} states', (lam, p, round(c / v) if c < 1e8 else 0)), t)
        for H in (12, 32):
            for mu in MU:
                for ps in ((1,) if Np > 1000 else (1, 5)): W, v = adapt(*FIT[name, H], X, Y, mu, ps); t = s.copy(); L.dfe(len(z), E, F, H, P(W), P(v), P(z), P(t)); score((Np, f'network {H}', (mu, ps)), t)
    return o
def main(T, out):
    global FIT; t0 = time.time(); J = [(k, H) for k in SC for H in (32, 12, 0)]
    with Pool(4) as p: FIT = dict(zip(J, p.map(fit, J, chunksize=1)))
    rows = []
    for name in SC:
        with Pool(4) as p: r = p.map(T, [(name, b) for b in range(48)], chunksize=1)
        d = pd.DataFrame(r).mean(); rows += [dict(channel=name, pilots=k[0], receiver=k[1], setting=str(k[2]), ber=x) for k, x in d.items()]
    d = pd.DataFrame(rows); d.to_csv(HERE / out, index=False, float_format='%.5g'); b = d.loc[d.groupby(['channel', 'pilots', 'receiver'], sort=False).ber.idxmin()]; b['x'] = b.ber.map('{:.5f} '.format) + b.setting
    print(b.pivot_table(index=['channel', 'receiver'], columns='pilots', values='x', sort=False, aggfunc='first').to_string()); print(time.time() - t0)
if __name__ == '__main__': main(test, 'explore2.csv')
