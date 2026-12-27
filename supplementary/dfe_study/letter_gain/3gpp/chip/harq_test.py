"""Does the NB-IoT selector still save work with one retransmission? PROTOCOL.md, part "Retransmission for NB-IoT". F: blocks of harq.py; G: folder with the selectors of rx_test.py (first copy, unchanged).
python harq_test.py train H SEED F G -> F/sel2_H_SEED.pkl; python harq_test.py explore F G (threshold blocks); python harq_test.py test F G -> harq_test.csv (F/te_*.npz)"""
import sys; A_ = sys.argv[1:]; sys.argv = ['x']; import pickle, harq as H, rx_sel as R, selector, numpy as np, pandas as pd, torch; from harq import HD, split
F, G = A_[-2:]; TR, TE, MODES = ('EPA', 'ETU', 'robot0'), ('EPA', 'ETU', 'robot1'), ('static', 'new'); MU = (20e6, 30e6, 45e6, 60e6, 80e6, 100e6, 150e6, 220e6, 320e6, 500e6, 1000e6); MAIN = MU.index(60e6); OFF = [R.LO if hasattr(R, 'LO') else -2 ** 31] * 6; R.fit = lambda x, y, h, s: selector.fit(x, y, h, s, 10000 if h else 4000)
C1 = {h: pd.read_csv(HD / f"rx_parts-O3_{'network' if h else 'linear'}.csv").cycles.to_numpy() for h in (0, 16)}; NOISE, PUT, ADD = pd.read_csv(HD / 'harq_parts.csv').cycles
C2 = {h: c + np.array([NOISE + PUT + ADD, 0, 0, 0, 0, 0, 0, PUT + ADD]) for h, c in C1.items()}                      # simple, feat1, judge, round 1, peek, rounds 2 and 3, joint attempt, load + feat2
def load(names): z = [np.load(f'{F}/{n}.npz') for n in names]; return split(np.concatenate([v['o'] for v in z])), H.split2(np.concatenate([v['p'] for v in z]))
sel = lambda f, h, s: pickle.load(open(f'{f}_{h}_{s}.pkl', 'rb'))
def state(q, at, m, late):
    """second copy of the packets m, given the number of attempts on the first. late: the receiver keeps the samples of the first copy; if it made no attempt then, its first attempt on the second copy is preceded by one on the first"""
    ix = np.arange(len(at))[m]; a = at[m]; g = lambda k, s: np.stack([x[k] for x in q], 1)[ix, s]; b = np.maximum(a, 1) if late else a; ok = g('ok', b); ok[:, 0] = g('ok', a)[:, 0]; return dict(f1=g('f1', a), fd0=g('fd0', a), f2=g('f2', b), fd=g('fd', b), ok=ok), late * (a == 0) * (C1[0][6] + PUT)
_cyc = R.cycles
def second(sc, e, extra, h, t, s): r = R.run(sc, e['ok'], t); return r, _cyc(r, C2[h], s) + (r[3] > 0) * extra
def curve(sc, e, extra, h): R.cycles = lambda r, C, s: _cyc(r, C, s) + (r[3] > 0) * extra; T = R.curve(sc, e['ok'], C2[h], MU); R.cycles = _cyc; return T
def first(d, o): r = R.run(R.scores(o, d), d['ok'], OFF if o is None else o['T'][MAIN]) if o else R.run([np.zeros(len(d['ok']), int)] * 2 + [np.zeros((len(d['ok']), 4), int)] * 2 + [np.zeros(len(d['ok']), int), np.zeros((len(d['ok']), 4), int)], d['ok'], OFF); h = o['H'] if o else 0; return r, _cyc(r, C1[h], int(o is not None)).astype(float)
NONE = lambda n: [np.zeros(n, int)] * 2 + [np.zeros((n, 4), int)] * 2 + [np.zeros(n, int), np.zeros((n, 4), int)]
def policy(d, q, one, two, late=False):
    """-> correct after the first and both copies, cycles of the first and both. one: 'simple', None (no selector) or selector; two likewise"""
    simple = lambda ok, C: (ok[:, 0], np.full(len(ok), C[0] + C[3] + C[5]))
    if one == 'simple': ok, c = simple(d['ok'], C1[0]); at = np.zeros(len(ok), int)
    else: r, c = first(d, one); ok, at = r[0], r[3]
    ok, c = ok.copy(), c.astype(float).copy(); c1 = c.copy(); m = ~ok; e, x = state(q, at, m, late); n = m.sum(); fin = ok.copy()
    if two == 'simple': k, w = simple(e['ok'], C2[0])
    elif two is None: r, w = second(NONE(n), e, x, 0, OFF, 0); k = r[0]
    else: r, w = second(R.scores(two, e), e, x, two['H'], two['T'][MAIN], 1); k = r[0]
    fin[m] = k; c[m] += w + PUT * np.maximum(at[m], 1) + NOISE; return np.stack([ok, fin, c1, c], 1).astype(float)
def receivers():
    a, l = [sel(f'{G}/sel', 16, s) for s in range(3)], sel(f'{G}/sel', 0, 0); b = lambda k, h, s: sel(f'{F}/sel2{k}', h, s)
    return dict(simple=[('simple', 'simple')], full=[(None, None)], wait=[('simple', None)], network_first_only=[(o, None, True) for o in a], linear=[(l, b('', 0, 0))], network=[(o, b('', 16, s)) for s, o in enumerate(a)], linear_late=[(l, b('_late', 0, 0), True)], network_late=[(o, b('_late', 16, s), True) for s, o in enumerate(a)])
if __name__ == '__main__' and A_[0] == 'train':
    h, seed = int(A_[1]), int(A_[2]); torch.set_num_threads(1); o1 = sel(f'{G}/sel', h, seed)
    def failed(names): r = [(lambda d, q: (lambda f: [state(q, f[3], ~f[0], l) for l in (False, True)])(first(d, o1)[0]))(*load([n])) for n in names]; return [({k: np.concatenate([x[l][0][k] for x in r]) for k in r[0][l][0]}, np.concatenate([np.zeros(len(x[l][0]['ok'])) + x[l][1] for x in r])) for l in (0, 1)]
    E, L = failed([f'tr{p}_{c}_{m}' for p in range(8) for c in TR for m in MODES]), failed([f'thr_{c}_{m}' for c in TR for m in MODES])
    for k, (e, _), (th, x) in zip(('', '_late'), E, L): o = R.train(e, h, seed); o['T'] = curve(R.scores(o, th), th, x, h); pickle.dump(o, open(f'{F}/sel2{k}_{h}_{seed}.pkl', 'wb')); print(k, h, seed, 'trained on', len(e['ok']), 'thresholds on', len(th['ok']), o['T'][MAIN], flush=True)
if __name__ == '__main__' and A_[0] in ('explore', 'test'):
    torch.set_num_threads(4); V = receivers(); test = A_[0] == 'test'; rng = np.random.default_rng(44); rows = []; mu = MU[MAIN]
    for m in MODES:
        for ch in (TE if test else TR):
            d, q = load([f"{'te' if test else 'thr'}_{ch}_{m}"]); n = len(d['ok']); X = {k: np.stack([policy(d, q, *a) for a in v]) for k, v in V.items()}; W = rng.multinomial(n, np.full(n, 1 / n), 1000).astype(np.float32) / n; Wn = rng.multinomial(3, np.full(3, 1 / 3), 1000) / 3
            B = {k: np.stack([W @ x.astype(np.float32) for x in v], 1) for k, v in X.items()}; B = {k: np.einsum('rq,rqc->rc', Wn, b) if b.shape[1] == 3 else b[:, 0] for k, b in B.items()}; M = {k: v.mean((0, 1)) for k, v in X.items()}; ci = lambda v: np.quantile(v, [.025, .975])
            for k in V:
                a, b = M[k], M['full']; x, y = B[k], B['full']; r = dict(second_channel=m, channel=ch, receiver=k, correct_first=a[0], correct_both=a[1], transmissions=2 - a[0], Mcycles_first=a[2] / 1e6, Mcycles_both=a[3] / 1e6, saved_first=1 - a[2] / b[2], saved_both=1 - a[3] / b[3])
                r['saved_both_lo'], r['saved_both_hi'] = ci(1 - x[:, 3] / y[:, 3]); r['lost_both'] = b[1] - a[1]; r['lost_both_lo'], r['lost_both_hi'] = ci(y[:, 1] - x[:, 1]); r['more_transmissions'] = b[0] - a[0]; l, z = M['linear_late'], B['linear_late']; cost = lambda v: v[..., 3] + mu * (1 - v[..., 1]); r['cost_vs_linear'] = cost(a) / cost(l); r['cost_vs_linear_lo'], r['cost_vs_linear_hi'] = ci(cost(x) / cost(z)); rows.append(r)
    t = pd.DataFrame(rows); print(t[['second_channel', 'channel', 'receiver', 'correct_first', 'correct_both', 'Mcycles_both', 'saved_first', 'saved_both', 'lost_both', 'lost_both_hi', 'more_transmissions', 'cost_vs_linear', 'cost_vs_linear_hi']].round(4).to_string())
    if test: t.to_csv(HD / 'harq_test.csv', index=False, float_format='%.5g')
