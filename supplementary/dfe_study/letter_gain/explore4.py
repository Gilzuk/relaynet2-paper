"""Exploration 4 of SEARCH.md, development data only. Frame: 5 known symbols, Np pilots, M payload symbols, 5 tail samples."""
from explore3 import link, lag, icells, blind
from core import *
import sys, time
SC = {'SIR 8, 1 interferer': (20, 8., 1), 'SIR 4, 1 interferer': (20, 4., 1), 'SIR 8, 3 interferers': (20, 8., 3), 'SIR 4, 3 interferers': (20, 4., 3)}
FR = ((8, 64), (8, 256), (16, 64), (16, 256), (32, 64), (32, 256)); F = 2; AR = (0, 2); TC = (2, 0); A0 = 5; NB = 600; BASE = 87000000
def fit(a):
    name, H = a; snr, sir, k = SC[name]; g = np.random.default_rng(BASE + list(SC).index(name)); X, Y, Z, C, U = [], [], [], [], []; n = 200
    for j in range(5000):
        s, y, _ = link(g, n, snr + (-4, 0, 4)[j % 3], sir, k); z = rot(y); z = z if z[:, 0] @ s >= 0 else -z; b = n - 5; X.append(feats2(z, s, A0, b, F)); Y.append(s[A0:b]); Z.append(z[A0:b]); C.append(cells(s, A0, b, *TC)); U.append(win(z[:, 1], A0, b))
    X = np.ascontiguousarray(np.concatenate(X)); Y = np.concatenate(Y)
    if H: return pretrain(H, 24, H, X, Y, .001, 20)
    C1, U1, Z1 = np.concatenate(C), np.concatenate(U), np.concatenate(Z); i = np.r_[:11, 22, 23]; o = {'iq': ridge(X, Y, np.zeros(24), 0), 'i': np.zeros(24)}; o['i'][i] = ridge(X[:, i], Y, np.zeros(13), 0); o['m2'] = np.linalg.solve(C1.T @ C1, C1.T @ Z1)
    for q in (0, 1):
        G = np.c_[C1, U1] if q else C1; w = o['t', q] = ridge(G, Z1[:, 0], np.zeros(G.shape[1]), 0); R = (Z1[:, 0] - G @ w).reshape(5000, -1); o['ar', q] = ridge(np.concatenate([lag(r, 2) for r in R]), R[:, 2:].ravel(), np.zeros(2), 0)
    return o
def blind2(z, s, w0, lam, g, starts=12):
    C = cells(s, 2, len(s), *TC); z = z[2:]; kn = s[2:].copy(); best = (1e18,)
    for _ in range(starts):
        q = g.normal(size=(3, 2)); q *= np.sqrt(np.sum((z - C @ w0) ** 2) / len(z)) / np.linalg.norm(q); w = w0
        for _ in range(12):
            _, i = joint2(z, w, q, kn, -1); G = np.c_[C, icells(i)]; D = np.diag(np.r_[np.full(8, lam), np.full(3, .01)]); x0 = np.r_[w0, np.zeros((3, 2))]; x = x0 + np.linalg.solve(G.T @ G + D, G.T @ (z - G @ x0)); w, q = x[:8], x[8:]
        e = np.sum((z - G @ x) ** 2) + lam * np.sum((w - w0) ** 2)
        if e < best[0]: best = (e, w.copy(), q.copy())
    return best[1:]
def grid():
    """every receiver setting; explored on development data"""
    G = [('linear DFE', (v, lam)) for v in ('i', 'iq') for lam in (3., 30., 300.)] + [('trellis', (q, lam, p)) for q in (0, 1) for lam in (3., 30., 300.) for p in AR]
    return G + [(f'network {H}', (ps, mu)) for H in (12, 32) for ps in (0, 1, 5) for mu in (.03, .1, .3)[:3 if ps else 1]] + [('joint trellis, blind', (lam,)) for lam in (3., 30.)]
def run(rec, st, lin, nets, z, s, kn, E, M, g):
    """decisions after 0, 1, 2 re-estimations"""
    n = len(z); zi, zq = np.ascontiguousarray(z[:, 0]), np.ascontiguousarray(z[:, 1]); t = s.copy(); t[E:] = 1; R = []
    if rec == 'joint trellis, blind':
        w, q = blind2(z[A0 - 2:E], s[A0 - 2:E], lin['m2'], st[0], g); x0 = np.r_[lin['m2'], np.zeros((3, 2))]; D = np.diag(np.r_[np.full(8, st[0]), np.full(3, .01)])
        for i in range(3):
            t, _ = joint2(z, w, q, kn, 5); t[n - 5:] = 1; R.append(t.copy()); u, j = joint2(z, w, q, kn, -1); G = np.c_[cells(np.r_[1., 1., u], 2, n + 2, *TC), icells(j)][A0:]; x = x0 + np.linalg.solve(G.T @ G + D, G.T @ (z[A0:] - G @ x0)); w, q = x[:8], x[8:]
        return R
    for i in range(3):
        to = E + M if i else E
        if rec == 'linear DFE':
            X = feats2(z, t, A0, to, F); X = X if st[0] == 'iq' else X * np.r_[np.ones(11), np.zeros(11), 1, 1]; w = ridge(X, t[A0:to], lin[st[0]], st[1]); L.dfe2(n, E, F, 0, P(w), None, P(z), P(t))
        elif rec == 'trellis':
            q, lam, p = st; C = cells(t, A0, to, *TC); C = np.c_[C, win(zq, A0, to)] if q else C; w = ridge(C, zi[A0:to], lin['t', q], lam); r = zi[A0:to] - C @ w; ar = ridge(lag(r, p), r[p:], lin['ar', q], lam * r.var()) if p else np.zeros(1); x = zi.copy()
            if q: x[5:n - 5] -= win(zq, 5, n - 5) @ w[8:]
            L.trellis(n, E, 2, 0, p, P(w[:8].copy()), P(np.zeros(1)), P(ar), 1e9, P(x), P(t))
        else:
            H = int(rec.split()[1]); W, v = nets[H]; ps, mu = st
            if ps: W, v = adapt(W, v, feats2(z, t, A0, to, F), t[A0:to].copy(), mu, ps)
            L.dfe2(n, E, F, H, P(W), P(v), P(z), P(t))
        R.append(t.copy())
    return R
def test(a):
    name, b = a; snr, sir, k = SC[name]; g = np.random.default_rng(BASE + 1000000 + b); s0, y, _ = link(g, 400, snr, sir, k); o = {}; lin = FIT[name, 0]; nets = {H: FIT[name, H] for H in (12, 32)}
    for Np, M in FR:
        E = A0 + Np; n = E + M + 5; z = rot(y[:n]); z = z if z[:E, 0] @ s0[:E] >= 0 else -z; s = s0[:n].copy(); kn = s.copy(); kn[E:] = 0; sl = slice(E, E + M)
        for rec, st in GRID:
            for i, t in enumerate(run(rec, st, lin, nets, z, s, kn, E, M, np.random.default_rng(b))): o[Np, M, rec, st + (i,)] = np.mean(t[sl] * t[E - 1:E + M - 1] != s[sl] * s[E - 1:E + M - 1])
    return o
if __name__ == '__main__':
    t0 = time.time(); GRID = grid(); J = [(k, H) for k in SC for H in (32, 12, 0)]
    with Pool(4) as p: FIT = dict(zip(J, p.map(fit, J, chunksize=1)))
    print('fits', time.time() - t0, flush=True); rows = []
    for name in SC:
        with Pool(4) as p: r = p.map(test, [(name, b) for b in range(NB)], chunksize=5)
        d = pd.DataFrame(r); se = d.std() / NB ** .5; d = d.mean(); rows += [dict(channel=name, pilots=k[0], payload=k[1], receiver=k[2], setting=str(k[3]), ber=x, se=se[k]) for k, x in d.items()]
        print(name, time.time() - t0, flush=True)
    d = pd.DataFrame(rows); d.to_csv(HERE / 'explore4.csv', index=False, float_format='%.5g'); K = ['channel', 'pilots', 'payload']; b = d.loc[d.groupby(K + ['receiver'], sort=False).ber.idxmin()].copy(); b['x'] = b.ber.map('{:.4f}'.format) + b.se.map('±{:.4f} '.format) + b.setting.str.replace(' ', '')
    print(b.pivot_table(index=['channel', 'receiver'], columns=['pilots', 'payload'], values='x', sort=False, aggfunc='first').to_string())
