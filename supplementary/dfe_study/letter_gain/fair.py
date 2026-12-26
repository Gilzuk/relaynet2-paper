"""Equal-arithmetic comparison; see PROTOCOL.md, part "Equal arithmetic".
python fair.py tune                     -> fair_tuning.csv
python fair.py trellis                  -> fair_trellis.npz, the trellis side of the test: frames and error counts, used by every TAG
python fair.py test TAG                 -> fair_{TAG}.csv, networks gru/h{10,24,32}_s*.pt of the set TAG (cpu: seeds 901-903, t4: 1-3)"""
import sys; ARG = sys.argv[1:]; sys.argv[1:] = ['dev']
import share, explore6 as G
from explore6 import *
LSQ = 464                                              # solving the 11 x 11 system once, real multiplications
WIDTH = {10: 860, 24: 4080, 32: 6976}; SIRS = (4, 6, 8, 10, 12); TUNE, TEST = 102000000, 103000000; T_ = 82; NP_ = 15
def cost(P1, K1, S, R): return (128 * (P1 * K1 * NP_ + (S * R + 1) * T_) + LSQ * (P1 * K1 + S * R)) / T_
def configs(b):
    """every search with a cost of 80 to 100% of the budget: P1 random starts x K1 passes on the pilots, best S kept, R passes on the frame"""
    c = [(P, K, S, R) for P in (0, 2, 4, 8, 12, 16, 24) for K in (0, 3, 5, 8, 12) for S in (1, 2, 3, 4, 6, 8, 10, 13, 16) for R in range(1, 14) if (P == 0) == (K == 0) and (P == 0 or S <= P)]
    return [x for x in c if .8 * b <= cost(*x) <= b]
def em(z, kn, w, q, w0, lam, its):
    n = len(z); D = np.diag(np.r_[np.full(8, lam), np.full(3, .01)]); x0 = np.r_[w0, np.zeros((3, 2))]
    for _ in range(its):
        t, i = joint2(z, w, q, kn, -1); X = np.c_[cells(np.r_[1., 1., t], 2, n + 2, *TC), icells(i)][2:]; x = x0 + np.linalg.solve(X.T @ X + D, X.T @ (z[2:] - X @ x0)); w, q = x[:8], x[8:]
    return np.sum((z[2:] - X @ x) ** 2) + lam * np.sum((w - w0) ** 2), w, q
def search(z, kn, w0, lam, g, P1, K1, S, R):
    e0 = np.sqrt(np.mean(z[:, 1] ** 2) * 2); st = []
    for _ in range(P1 or S): q = g.normal(size=(3, 2)); st.append((0., w0, q * e0 / np.linalg.norm(q)))
    if P1: st = sorted((em(z[:NP_ - 2], kn[:NP_ - 2], w, q, w0, lam, K1) for _, w, q in st), key=lambda a: a[0])[:S]
    _, w, q = min((em(z, kn, w, q, w0, lam, R) for _, w, q in st), key=lambda a: a[0]); return joint2(z, w, q, kn, -1)[0]
def make(b, sir, B): s, y, _ = link(np.random.default_rng(B + 1000000 + b), 300, 20, sir, 1); s = s[:T_]; z = rot(y[:T_]); return s, (z if z[:13, 0] @ s[:13] >= 0 else -z)
def job(a):
    b, sir, B, cf = a; s, z = make(b, sir, B); kn = s.copy(); kn[13:] = 0; r = []
    for c, lam in cf: t = search(z, kn, W0, lam, np.random.default_rng(b), *c); r.append(np.sum(t[13:77] * t[12:76] != s[13:77] * s[12:76]))
    return s, z, r
def prior(): X, Y, Z, C, U = share.data(97000000); return np.linalg.solve(C.T @ C, C.T @ Z)
if __name__ == '__main__':
    t0 = time.time(); W0 = prior()
    if ARG[0] == 'tune':
        rows = []; g = np.random.default_rng(3)
        for w, bud in WIDTH.items():
            C = configs(bud); C = [C[i] for i in sorted(g.permutation(len(C))[:60])]; print(bud, len(C), 'searches', flush=True)
            for sir in SIRS:                           # 150 frames for all, then 1000 frames for the ten best with two priors
                with Pool(4) as p:
                    e = np.array([r[2] for r in p.map(job, [(b, sir, TUNE, [(c, 3.) for c in C]) for b in range(150)], chunksize=4)]); top = [C[i] for i in np.argsort(e.mean(0))[:10]]; cf = [(c, l) for c in top for l in (3., 30.)]
                    e = np.array([r[2] for r in p.map(job, [(b, sir, TUNE, cf) for b in range(1000, 2000)], chunksize=10)])
                rows += [dict(width=w, budget=bud, sir=sir, search=str(c), prior=l, cost=round(cost(*c)), ber=e[:, i].mean() / 64, packets0=(e[:, i] == 0).mean(), packets3=(e[:, i] <= 3).mean()) for i, (c, l) in enumerate(cf)]
                print(sir, round(time.time() - t0), rows[int(np.argmin(e.mean(0))) - len(cf)], flush=True)
        pd.DataFrame(rows).to_csv(HERE / 'fair_tuning.csv', index=False, float_format='%.6g')
    CACHE = HERE / 'fair_trellis.npz'; N = 5000; raw = {}
    if ARG[0] != 'tune' and not CACHE.exists():
        t = pd.read_csv(HERE / 'fair_tuning.csv')
        for sir in SIRS:
            cf = []
            for w in WIDTH:
                e = t[(t.width == w) & (t.sir == sir)]
                for m, best in (('ber', e.ber.idxmin()), ('packets0', e.packets0.idxmax()), ('packets3', e.packets3.idxmax())): cf.append((eval(e.search[best]), e.prior[best]))
            with Pool(4) as p: r = p.map(job, [(b, sir, TEST, cf) for b in range(N)], chunksize=20)
            raw[sir] = (np.stack([a[0] for a in r]), np.stack([a[1] for a in r]), np.array([a[2] for a in r])); print('trellis', sir, round(time.time() - t0), flush=True)
        tmp = HERE / 'fair_trellis_tmp.npz'; np.savez_compressed(tmp, **{f'{k}{sir}': a.astype(d) for sir, r in raw.items() for k, a, d in zip('sze', r, (np.int8, np.float32, np.uint8))}); tmp.rename(CACHE)
    if ARG[0] == 'test':
        tag = ARG[1]; seeds = (901, 902, 903) if tag == 'cpu' else (1, 2, 3); c = np.load(CACHE); raw = {sir: tuple(c[f'{k}{sir}'] for k in 'sze') for sir in SIRS}
        import torch, gru
        g = np.random.default_rng(22); wb = g.multinomial(N, np.full(N, 1 / N), 4000) / N; wr = g.multinomial(3, np.full(3, 1 / 3), 4000) / 3; ci = lambda x: np.quantile(x, [.025, .975]); rows = []
        for sir, (s, z, e) in raw.items():
            s, z = torch.tensor(s, dtype=torch.float32), torch.tensor(z, dtype=torch.float32)
            for j, w in enumerate(WIDTH):
                n = np.stack([np.concatenate([gru.errors(net, z[i:i + 1000].to(gru.DEV), s[i:i + 1000].to(gru.DEV)).cpu().numpy() for i in range(0, N, 1000)]) for net in (gru.load(HERE / f'gru/h{w}_s{q}.pt') for q in seeds)], 1)
                for i, (m, f) in enumerate((('ber', lambda x: x / 64), ('packets0', lambda x: x == 0.), ('packets3', lambda x: x <= 3.))):
                    a, c = f(n.astype(float)).astype(float), f(e[:, 3 * j + i].astype(float)).astype(float); A, B = ((wb @ a) * wr).sum(1), wb @ c; d = A / B - 1 if m == 'ber' else A - B; rows.append(dict(budget=WIDTH[w], width=w, sir=sir, measure=m, network=a.mean(), trellis=c.mean(), difference=a.mean() / c.mean() - 1 if m == 'ber' else a.mean() - c.mean(), lo=ci(d)[0], hi=ci(d)[1]))
        d = pd.DataFrame(rows); d['winner'] = np.where(((d.hi < 0) & (d.measure == 'ber')) | ((d.lo > 0) & (d.measure != 'ber')), 'network', np.where((d.lo > 0) | (d.hi < 0), 'trellis', 'not resolved')); d.to_csv(HERE / f'fair_{tag}.csv', index=False, float_format='%.6g'); print(d.round(4).to_string()); print(round(time.time() - t0))
