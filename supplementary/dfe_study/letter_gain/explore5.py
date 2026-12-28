"""Exploration 5 of SEARCH.md, development data only: joint trellis trained on the whole frame, at several budgets."""
import explore4 as X4
from explore4 import *
FR5 = ((8, 64), (8, 256), (16, 64), (16, 256)); BUD = ((1, 4), (2, 4), (4, 6), (8, 8), (16, 12)); SC5 = {'SIR 8, 1 interferer': (20, 8., 1), 'SIR 12, 1 interferer': (20, 12., 1)}
if __name__ == "__main__": SC.clear(); SC.update(SC5)
def whole(z, kn, w0, lam, g, S, K):
    n = len(z); best = (1e18,); D = np.diag(np.r_[np.full(8, lam), np.full(3, .01)]); x0 = np.r_[w0, np.zeros((3, 2))]; e0 = np.sqrt(np.mean(z[:, 1] ** 2) * 2)
    for _ in range(S):
        q = g.normal(size=(3, 2)); q *= e0 / np.linalg.norm(q); w = w0
        for _ in range(K):
            t, i = joint2(z, w, q, kn, -1); G = np.c_[cells(np.r_[1., 1., t], 2, n + 2, *TC), icells(i)][2:]; x = x0 + np.linalg.solve(G.T @ G + D, G.T @ (z[2:] - G @ x0)); w, q = x[:8], x[8:]
        e = np.sum((z[2:] - G @ x) ** 2) + lam * np.sum((w - w0) ** 2)
        if e < best[0]: best = (e, w, q)
    return joint2(z, best[1], best[2], kn, 5)[0]
def test5(a):
    name, b = a; snr, sir, k = SC[name]; g = np.random.default_rng(88000000 + b); s0, y, _ = link(g, 400, snr, sir, k); o = {}; lin = FIT[name, 0]
    for Np, M in FR5:
        E = A0 + Np; n = E + M + 5; z = rot(y[:n]); z = z if z[:E, 0] @ s0[:E] >= 0 else -z; s = s0[:n].copy(); kn = s.copy(); kn[E:] = 0; sl = slice(E, E + M)
        sc = lambda t: np.mean(t[sl] * t[E - 1:E + M - 1] != s[sl] * s[E - 1:E + M - 1])
        for S, K in BUD:
            for lam in (3., 30.): o[Np, M, f'joint, whole frame, {S} starts x {K}', (lam,)] = sc(whole(z, kn, lin['m2'], lam, np.random.default_rng(b), S, K))
        for rec, st in [('joint trellis, blind', (3.,)), ('joint trellis, blind', (30.,)), ('trellis', (1, 30., 2)), ('linear DFE', ('iq', 30.))] + [(f'network {H}', x) for H in (32, 64) for x in ((0, .1), (5, .3), (5, .1))]:
            for i, t in enumerate(run(rec, st, lin, {H: FIT[name, H] for H in (32, 64)}, z, s, kn, E, M, np.random.default_rng(b))): o[Np, M, rec, st + (i,)] = sc(t)
    return o
if __name__ == '__main__':
    t0 = time.time(); J = [(k, H) for k in SC for H in (64, 32, 0)]
    with Pool(4) as p: FIT = dict(zip(J, p.map(fit, J, chunksize=1)))
    print('fits', time.time() - t0, flush=True); rows = []
    for name in SC:
        with Pool(4) as p: r = p.map(test5, [(name, b) for b in range(NB)], chunksize=5)
        d = pd.DataFrame(r); se = d.std() / NB ** .5; d = d.mean(); rows += [dict(channel=name, pilots=k[0], payload=k[1], receiver=k[2], setting=str(k[3]), ber=x, se=se[k]) for k, x in d.items()]; print(name, time.time() - t0, flush=True)
    d = pd.DataFrame(rows); d.to_csv(HERE / 'explore5.csv', index=False, float_format='%.5g'); K = ['channel', 'pilots', 'payload']; b = d.loc[d.groupby(K + ['receiver'], sort=False).ber.idxmin()].copy(); b['x'] = b.ber.map('{:.4f}'.format) + b.se.map('±{:.4f} '.format) + b.setting.str.replace(' ', '')
    print(b.pivot_table(index=['channel', 'receiver'], columns=['pilots', 'payload'], values='x', sort=False, aggfunc='first').to_string())
