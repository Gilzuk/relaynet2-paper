"""Exploration 3 of SEARCH.md, development data only. One frame per channel draw: 40 + Np pilots, M payload symbols."""
from core import *
import sys, time
SC = {'SNR 20, SIR 10, 1 interferer': (20, 10., 1), 'SNR 20, SIR 10, 3 interferers': (20, 10., 3), 'SNR 20, SIR 8, 1 interferer': (20, 8., 1)}
FR = ((32, 256), (32, 1000), (64, 256), (64, 1000), (64, 4000)); F = 2; AR = (2, 5); TC = (2, 0)
lag = lambda r, p: np.stack([r[p - 1 - i:len(r) - 1 - i] for i in range(p)], 1)
def link(g, n, snr, sir, k):
    s, y = chan(g, n, snr, 3); Q = []
    for _ in range(k):
        q = np.r_[1., g.uniform(.3, .7), g.uniform(.2, .5)]; q *= 10 ** (-sir / 20) / np.sqrt(k) / np.linalg.norm(q); q = q * np.exp(1j * g.uniform(0, 2 * np.pi)); y = y + lfilter(q, [1.], g.choice([-1., 1.], n)); Q.append(q)
    return s, y, Q
def fit(a):
    name, H = a; snr, sir, k = SC[name]; g = np.random.default_rng(85000000 + list(SC).index(name)); X, Y, Z, C = [], [], [], []; n = 550
    for j in range(1920):
        s, y, _ = link(g, n, snr + (-4, 0, 4)[j % 3], sir, k); z = real(y, s); X.append(feats(z, s, 40, n - 10, F)); Y.append(s[40:n - 10]); Z.append(z[40:n - 10]); C.append(cells(s, 40, n - 10, *TC))
    X = np.ascontiguousarray(np.concatenate(X)); Y = np.concatenate(Y)
    if H: return pretrain(H, 13, H, X, Y, .001, 20)
    o = {'ls': ridge(X, Y, np.zeros(13), 0)}; w = o['t'] = ridge(np.concatenate(C), np.concatenate(Z), np.zeros(8), 0); R = [z - c @ ridge(c, z, w, 1.) for z, c in zip(Z, C)]
    for p in AR: o[p] = ridge(np.concatenate([lag(r, p) for r in R]), np.concatenate([r[p:] for r in R]), np.zeros(p), 0)
    return o
def icells(i): i = np.r_[1., 1., i]; return np.stack([i[2:], i[1:-1], i[:-2]], 1)
def blind(z, s, w0, lam, g, starts=12):
    """Viterbi training of the interferer taps with s known; joint least squares for the cell means and the taps."""
    C = cells(np.r_[1., 1., s], 2, len(s) + 2, *TC); best = (1e18,)
    for _ in range(starts):
        w = ridge(C, z, w0, 30.); q = g.normal(size=3); q *= np.std(z - C @ w) / np.linalg.norm(q)
        for _ in range(12):
            _, i = joint(z, w, q, s, -1); A = np.c_[C, icells(i)]; D = np.diag(np.r_[np.full(8, lam), np.full(3, .01)]); x0 = np.r_[w0, 0, 0, 0]; x = x0 + np.linalg.solve(A.T @ A + D, A.T @ (z - A @ x0)); w, q = x[:8], x[8:]
        e = np.sum((z - A @ x) ** 2)
        if e < best[0]: best = (e, w.copy(), q.copy())
    return best[1:]
def test(a):
    name, b = a; snr, sir, k = SC[name]; g = np.random.default_rng(86000000 + b); s, y, Q = link(g, 4200, snr, sir, k); z0 = real(y); o = {}; lin = FIT[name, 0]
    for Np, M in FR:
        A0, E = 40, 40 + Np; n = E + M + 5; z = z0[:n].copy(); z *= 1 if z[:E] @ s[:E] >= 0 else -1; sl = slice(E, E + M); kn = s[:n].copy(); kn[E:] = 0
        def score(key, t): o[(Np, M) + key] = np.mean((t[sl] * t[E - 1:E + M - 1]) != (s[sl] * s[E - 1:E + M - 1]))
        def refine(key, est, its):
            t = s[:n].copy(); t[E:] = 1; est(t, E)
            for i in range(its + 1):
                if i: est(t, E + M)
                score((key[0], key[1] + (i,)), t)
        for lam in (30., 300.):
            def ls(t, to): w = ridge(feats(z, t, A0, to, F), t[A0:to], lin['ls'], lam); L.dfe(n, E, F, 0, P(w), None, P(z), P(t))
            refine(('linear DFE', (lam,)), ls, 2)
        for lam in (3., 30.):
            for p in AR:
                def tre(t, to):
                    C = cells(t, A0, to, *TC); w = ridge(C, z[A0:to], lin['t'], lam); r = z[A0:to] - C @ w; ar = ridge(lag(r, p), r[p:], lin[p], lam * r.var()); L.trellis(n, E, 2, 0, p, P(w), P(np.zeros(1)), P(ar), 1e9, P(z), P(t))
                refine(('trellis', (lam, p)), tre, 3)
        for H in (12, 32):
            for ps in (1, 5):
                def net(t, to): W, v = adapt(*FIT[name, H], feats(z, t, A0, to, F), t[A0:to].copy(), .3 if to == E else .1, ps); L.dfe(n, E, F, H, P(W), P(v), P(z), P(t))
                refine((f'network {H}', (ps,)), net, 2)
        for lam in (3.,):
            w, q = blind(z[A0:E], s[A0:E], lin['t'], lam, g); t = s[:n].copy()
            for i in range(4):
                t, j = joint(z, w, q, kn, 5); score(('joint trellis, blind', (lam, i)), t)
                t, j = joint(z, w, q, kn, -1); G = np.c_[cells(np.r_[1., 1., t], 2, n + 2, *TC), icells(j)][A0:]; x0 = np.r_[lin['t'], q]; x = x0 + np.linalg.solve(G.T @ G + lam * np.eye(11), G.T @ (z[A0:] - G @ x0)); w, q = x[:8], x[8:]
        if k == 1:
            _, yy, QQ = s, y, Q; ph = .5 * np.angle(np.sum(y[:20] ** 2)); q = (Q[0] * np.exp(-1j * ph)).real; q = q if z @ z0[:n] > 0 else -q; A = np.c_[cells(np.r_[1., 1., s], 2, 4202, *TC)]; # genie: true interferer taps, means from the whole block
            zz = z0 * np.sign(z @ z0[:n]); t, j = joint(zz, ridge(A, zz, lin['t'], 1.), q, s, -1); w = ridge(A, zz - icells(j) @ q, lin['t'], 1.); t, _ = joint(z, w, q, kn, 5); score(('joint trellis, genie', ()), t)
    return o
if __name__ == '__main__':
    t0 = time.time(); J = [(k, H) for k in SC for H in (32, 12, 0)]
    with Pool(4) as p: FIT = dict(zip(J, p.map(fit, J, chunksize=1)))
    print('fits', time.time() - t0, flush=True); rows = []
    for name in SC:
        with Pool(4) as p: r = p.map(test, [(name, b) for b in range(400)], chunksize=4)
        d = pd.DataFrame(r); se = d.std() / 20; d = d.mean(); rows += [dict(channel=name, pilots=k[0], payload=k[1], receiver=k[2], setting=str(k[3]), ber=x, se=se[k]) for k, x in d.items()]
    d = pd.DataFrame(rows); d.to_csv(HERE / 'explore3.csv', index=False, float_format='%.5g'); K = ['channel', 'pilots', 'payload']; b = d.loc[d.groupby(K + ['receiver'], sort=False).ber.idxmin()].copy(); b['x'] = b.ber.map('{:.5f} '.format) + b.setting
    print(b.pivot_table(index=['channel', 'receiver'], columns=['pilots', 'payload'], values='x', sort=False, aggfunc='first').to_string()); print(time.time() - t0)
