"""Does the selector still save work with one HARQ retransmission? PROTOCOL.md, part "Retransmission". F: packets of harq.py; G: folder with the selectors of rc_test.py (first transmission, unchanged).
python harq_test.py train H SEED F G -> F/sel2_H_SEED.pkl (selector of the second transmission); python harq_test.py explore F G (threshold packets); python harq_test.py test F G -> harq_test.csv (F/te_*.npz)"""
import sys; A_ = sys.argv[1:]; sys.argv = ['x']; import pickle, harq as H, rc_sel as R, numpy as np, pandas as pd, torch; from harq import HR
F, G = A_[-2:]; TR, TE, MODES = ('TDL-A30', 'TDL-C300', 'robot0'), ('TDL-A30', 'TDL-C300', 'TDL-B100', 'robot1'), ('static', 'new'); MU = (100e6, 200e6, 300e6, 400e6, 600e6, 1000e6, 2000e6, 5000e6); MAIN = 3
P1 = pd.read_csv(HR / 'parts-O3.csv').cycles.tolist(); _p = pd.read_csv(HR / 'harq_parts.csv').cycles.tolist(); P2 = [P1[0], *_p, P1[4]]; JU = {16: 1180, 0: 60}; C1, C2 = (lambda h: P1 + [JU[h], 20000]), (lambda h: P2 + [JU[h], 20000]); OFF = [R.LO] * 5
def load(names):
    z = [np.load(f'{F}/{n}.npz') for n in names]; return H.split(np.concatenate([v['o'] for v in z])), H.split2(np.concatenate([v['p'] for v in z]))
pick = lambda q, s, m: {k: np.where(s.reshape(-1, *[1] * (q[0][k].ndim - 1)) == 1, q[1][k], q[0][k])[m] for k in q[0]}                  # reliabilities stored by the first transmission: 1 = joint attempt
def catchup(q, s, m):
    """the receiver also keeps the samples of the first transmission: if it skipped the joint attempt then and makes one now, it makes both. -> packets, cycles of the joint attempts per packet"""
    e = pick(q, s, m); [e[k].__setitem__((slice(None), 1), q[1][k][m, 1]) for k in ('ok', 'it', 'weak', 'bad')]; return e, P2[4] * (2 - s[m])
late = lambda h, j: (lambda c: c[:4] + [j] + c[5:])(C2(h))
sel1 = lambda h, s: pickle.load(open(f'{G}/sel_{h}_{s}.pkl', 'rb')); sel2 = lambda h, s, k='': pickle.load(open(f'{F}/sel2{k}_{h}_{s}.pkl', 'rb'))
def first(d, o, h, t=None): r = R.run(R.scores(o, d), d, OFF if t is None else t); return r, R.cycles(r, C1(h), int(t is not None)).astype(float)
def simple(d, C): return d['ok'][:, 0], C[0] + C[1] + C[2] + d['it'][:, 0] * C[3].__float__()
def policy(d, q, one, two, back=False):
    """-> correct after the first and after both transmissions, cycles of the first and of both, joint attempts. one, two: None = no selector, 'simple', or (selector, units, thresholds)"""
    base = one if isinstance(one, tuple) else None; o0 = sel1(0, 0)
    if one == 'simple': ok, c = simple(d, C1(0)); s = np.zeros(len(ok), int)
    else: r, c = first(d, base[0], base[1], base[2]) if base else first(d, o0, 0); ok, s = r[0], r[1]
    ok, c = ok.copy(), c.copy(); c1 = c.copy(); f = ~ok; e, j2 = catchup(q, s, f) if back else (pick(q, s, f), P2[4]); fin = ok.copy()
    if two == 'simple': k, w = simple(e, C2(0))
    elif two is None: r = R.run([np.zeros(f.sum(), np.int64)] * 5, e, OFF); k, w = r[0], R.cycles(r, C2(0), 0)
    else: r = R.run(R.scores(two[0], e), e, two[2]); k, w = r[0], R.cycles(r, late(two[1], j2), 1)
    fin[f] = k; c[f] += w; return np.stack([ok, fin, c1, c], 1).astype(float)
def receivers():
    n1, n2 = [sel1(16, q) for q in range(3)], [sel2(16, q) for q in range(3)]; l1, l2 = sel1(0, 0), sel2(0, 0); g = lambda o, h: (o, h, o['T'][MAIN])
    return dict(simple=[('simple', 'simple')], full=[(None, None)], wait=[('simple', None)], network_first_only=[(g(a, 16), None) for a in n1], linear=[(g(l1, 0), g(l2, 0))], network=[(g(a, 16), g(b, 16)) for a, b in zip(n1, n2)], linear_late=[(g(l1, 0), g(sel2(0, 0, '_late'), 0), True)], network_late=[(g(a, 16), g(sel2(16, q, '_late'), 16), True) for q, a in enumerate(n1)])
if __name__ == '__main__' and A_[0] == 'train':
    h, seed = int(A_[1]), int(A_[2]); torch.set_num_threads(1); o1 = sel1(h, seed)
    def failed(names): d, q = load(names); r, _ = first(d, o1, h, o1['T'][MAIN]); return (pick(q, r[1], ~r[0]), P2[4]), catchup(q, r[1], ~r[0])
    E, L = failed([f'tr{p}_{c}_{m}' for p in range(4) for c in TR for m in MODES]), failed([f'thr_{c}_{m}' for c in TR for m in MODES])
    for k, (e, _), (th, j) in zip(('', '_late'), E, L): o = R.train(e, h, seed); o['T'] = R.curve(R.scores(o, th), th, late(h, j), MU); pickle.dump(o, open(f'{F}/sel2{k}_{h}_{seed}.pkl', 'wb')); print(k, h, seed, 'trained on', len(e['ok']), 'thresholds on', len(th['ok']), o['T'][MAIN], flush=True)
if __name__ == '__main__' and A_[0] in ('explore', 'test'):
    torch.set_num_threads(4); V = receivers(); test = A_[0] == 'test'; rng = np.random.default_rng(43); rows = []
    for m in MODES:
        for ch in (TE if test else TR):
            d, q = load([f"{'te' if test else 'thr'}_{ch}_{m}"]); n = len(d['ok']); X = {k: np.stack([policy(d, q, *a) for a in v]) for k, v in V.items()}; W = rng.multinomial(n, np.full(n, 1 / n), 1000).astype(np.float32) / n; Wn = rng.multinomial(3, np.full(3, 1 / 3), 1000) / 3
            B = {k: np.stack([W @ x.astype(np.float32) for x in v], 1) for k, v in X.items()}; B = {k: np.einsum('rq,rqc->rc', Wn, b) if b.shape[1] == 3 else b[:, 0] for k, b in B.items()}; M = {k: v.mean((0, 1)) for k, v in X.items()}; ci = lambda v: np.quantile(v, [.025, .975])
            for k in V:
                a, b = M[k], M['full']; x, y = B[k], B['full']; r = dict(second_channel=m, channel=ch, receiver=k, correct_first=a[0], correct_both=a[1], transmissions=2 - a[0], Mcycles_first=a[2] / 1e6, Mcycles_both=a[3] / 1e6, saved_first=1 - a[2] / b[2], saved_both=1 - a[3] / b[3])
                r['saved_both_lo'], r['saved_both_hi'] = ci(1 - x[:, 3] / y[:, 3]); r['lost_both'] = b[1] - a[1]; r['lost_both_lo'], r['lost_both_hi'] = ci(y[:, 1] - x[:, 1]); r['more_transmissions'] = b[0] - a[0]; l, z = M['linear_late'], B['linear_late']; cost = lambda v: v[..., 3] + 400e6 * (1 - v[..., 1]); r['cost_vs_linear'] = cost(a) / cost(l); r['cost_vs_linear_lo'], r['cost_vs_linear_hi'] = ci(cost(x) / cost(z)); rows.append(r)
    t = pd.DataFrame(rows); print(t.drop(columns=['cost_vs_linear_lo', 'saved_both_lo', 'saved_both_hi', 'lost_both_lo']).round(4).to_string())
    if test: t.to_csv(HR / 'harq_test.csv', index=False, float_format='%.5g')
