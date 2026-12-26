"""Attempt 6 of SEARCH.md and its confirmation (PROTOCOL.md). Usage: python explore6.py dev|confirm"""
import explore4 as X4
from explore4 import *
from explore5 import whole
MODE = sys.argv[1] if len(sys.argv) > 1 else 'dev'; CONF = MODE == 'confirm'; B0 = 95000000 if CONF else 89000000; NB = 3000 if CONF else 600; NETS = 5 if CONF else 1; NP6 = 8; PAY = (64, 256)
CELL = [(20, 6), (20, 8), (20, 10), (15, 8), (25, 8)]; HH = (12, 32)
def data(seed, frames=8000, n=150):
    g = np.random.default_rng(seed); X, Y, Z, C, U = [], [], [], [], []; b = n - 5
    for _ in range(frames):
        s, y, _ = link(g, n, g.uniform(14, 26), g.uniform(4, 14), 1); z = rot(y); z = z if z[:, 0] @ s >= 0 else -z; X.append(feats2(z, s, A0, b, F)); Y.append(s[A0:b]); Z.append(z[A0:b]); C.append(cells(s, A0, b, *TC)); U.append(win(z[:, 1], A0, b))
    return np.ascontiguousarray(np.concatenate(X)), np.concatenate(Y), np.concatenate(Z), np.concatenate(C), np.concatenate(U)
def fit6(a):
    r, H = a; X, Y, Z, C, U = data(B0 + r)
    if H: return pretrain(B0 + r, 24, H, X, Y, .001, 20)
    i = np.r_[:11, 22, 23]; o = {'iq': ridge(X, Y, np.zeros(24), 0), 'i': np.zeros(24)}; o['i'][i] = ridge(X[:, i], Y, np.zeros(13), 0); o['m2'] = np.linalg.solve(C.T @ C, C.T @ Z)
    for q in (0, 1): G = np.c_[C, U] if q else C; w = o['t', q] = ridge(G, Z[:, 0], np.zeros(G.shape[1]), 0); R = (Z[:, 0] - G @ w).reshape(8000, -1); o['ar', q] = ridge(np.concatenate([lag(r, 2) for r in R]), R[:, 2:].ravel(), np.zeros(2), 0)
    return o
def hybrid(z, s, kn, E, lin, lam, g, its=7):
    w, q = blind2(z[A0 - 2:E], s[A0 - 2:E], lin['m2'], lam, g); x0 = np.r_[lin['m2'], np.zeros((3, 2))]; D = np.diag(np.r_[np.full(8, lam), np.full(3, .01)]); R = []
    for i in range(its + 1):
        t, _ = joint2(z, w, q, kn, 5); t[len(z) - 5:] = 1; R.append(t); u, j = joint2(z, w, q, kn, -1); G = np.c_[cells(np.r_[1., 1., u], 2, len(z) + 2, *TC), icells(j)][A0:]; x = x0 + np.linalg.solve(G.T @ G + D, G.T @ (z[A0:] - G @ x0)); w, q = x[:8], x[8:]
    return R
CL = [('linear DFE', (v, l)) for v in ('i', 'iq') for l in (30., 300., 3000.)] + [('trellis', (q, l, p)) for q in (0, 1) for l in (3., 30., 300., 3000.) for p in AR]
def test6(a):
    (snr, sir), b = a; g = np.random.default_rng(B0 + 1000000 + b); s0, y, _ = link(g, 300, snr, sir, 1); o = {}
    for M in PAY:
        E = A0 + NP6; n = E + M + 5; z = rot(y[:n]); z = z if z[:E, 0] @ s0[:E] >= 0 else -z; s = s0[:n].copy(); kn = s.copy(); kn[E:] = 0; sl = slice(E, E + M); sc = lambda t: np.mean(t[sl] * t[E - 1:E + M - 1] != s[sl] * s[E - 1:E + M - 1]); want = lambda r, st: not CONF or st in PICK[snr, sir, M].get(r, ())
        for rec, st in CL:
            if want(rec, None) or any(want(rec, st + (i,)) for i in range(3)):
                for i, t in enumerate(run(rec, st, LIN, None, z, s, kn, E, M, None)):
                    if want(rec, st + (i,)): o[M, rec, st + (i,)] = sc(t)
        for l in (3., 30.):
            if any(want('joint, from pilots', (l, i)) for i in range(8)):
                for i, t in enumerate(hybrid(z, s, kn, E, LIN, l, np.random.default_rng(b))):
                    if want('joint, from pilots', (l, i)): o[M, 'joint, from pilots', (l, i)] = sc(t)
            for S, K in ((1, 4), (2, 4), (8, 8)):
                r = f'joint, whole frame, {S} x {K}'
                if want(r, (l,)): o[M, r, (l,)] = sc(whole(z, kn, LIN['m2'], l, np.random.default_rng(b), S, K))
        for (r, H), (W, v) in NET.items(): t = s.copy(); t[E:] = 1; L.dfe2(n, E, F, H, P(W), P(v), P(z), P(t)); o[M, f'network {H}, frozen', (r,)] = sc(t)
    return o
if __name__ == '__main__':
    t0 = time.time(); J = [(r, H) for r in range(NETS) for H in ((32,) if CONF else HH)] + [(0, 0)]
    if CONF:
        d = pd.read_csv(HERE / 'gain_dev.csv'); d = d[~d.receiver.str.startswith('network')]; d = d.loc[d.groupby(['snr', 'sir', 'payload', 'receiver']).ber.idxmin()]; PICK = {}
        for _, r in d.iterrows(): PICK.setdefault((r.snr, r.sir, r.payload), {})[r.receiver] = (eval(r.setting),)
    with Pool(4) as p: f = dict(zip(J, p.map(fit6, J, chunksize=1)))
    LIN = f.pop((0, 0)); NET = f; print('fits', time.time() - t0, flush=True); rows = []; raw = {}
    for c in CELL:
        with Pool(4) as p: r = p.map(test6, [(c, b) for b in range(NB)], chunksize=5)
        d = raw[c] = pd.DataFrame(r); se = d.std() / NB ** .5; m = d.mean(); rows += [dict(snr=c[0], sir=c[1], payload=k[0], receiver=k[1], setting=str(k[2]), ber=x, se=se[k]) for k, x in m.items()]; print(c, time.time() - t0, flush=True)
    d = pd.DataFrame(rows); d.to_csv(HERE / f'gain_{MODE}.csv', index=False, float_format='%.6g'); K = ['snr', 'sir', 'payload', 'receiver']; b = d.loc[d.groupby(K, sort=False).ber.idxmin()].copy(); b['x'] = b.ber.map('{:.4f} '.format) + b.setting.str.replace(' ', '')
    print(b.pivot_table(index=['payload', 'receiver'], columns=['snr', 'sir'], values='x', sort=False, aggfunc='first').to_string())
    if CONF:
        g = np.random.default_rng(17); wb = g.multinomial(NB, np.full(NB, 1 / NB), 10000) / NB; wr = g.multinomial(NETS, np.full(NETS, 1 / NETS), 10000) / NETS; out = []
        for c in CELL:
            for M in PAY:
                D = raw[c]; N_ = np.stack([D[k].to_numpy() for k in D if k[0] == M and k[1].startswith('network')], 1); bn = ((wb @ N_) * wr).sum(1)
                for k in D:
                    if k[0] == M and not k[1].startswith('network'):
                        x = D[k].to_numpy(); q = bn / np.maximum(wb @ x, 1e-12) - 1; dd = bn - wb @ x; out.append(dict(snr=c[0], sir=c[1], payload=M, against=k[1], setting=str(k[2]), ber=x.mean(), network=N_.mean(), difference=N_.mean() - x.mean(), lo=np.quantile(dd, .025), hi=np.quantile(dd, .975), relative=N_.mean() / max(x.mean(), 1e-12) - 1, rel_lo=np.quantile(q, .025), rel_hi=np.quantile(q, .975)))
        out = pd.DataFrame(out); out.to_csv(HERE / 'gain_confirm_differences.csv', index=False, float_format='%.6g'); print(out.to_string())
