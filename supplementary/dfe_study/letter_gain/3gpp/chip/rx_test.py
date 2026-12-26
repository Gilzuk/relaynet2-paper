"""Final test of the integer receiver with its selector; PROTOCOL.md, part "Complete integer receiver". Steps, F: folder with the training blocks of rx.py:
python rx_test.py parts linear|network OPT F; python rx_test.py train H SEED F; python rx_test.py test F -> rx_test.csv (test blocks F/te_*.npz); python rx_test.py chip OPT F -> rx_chip_OPT.csv"""
import sys, pickle; A = sys.argv[1:]; sys.argv = ['x']; from full import *; import rx_sel as R, selector, pandas as pd
F = A[-1]; CH = ('EPA', 'ETU', 'robot0'); TE = ('EPA', 'ETU', 'robot1'); LO = -2 ** 31; MU = (20e6, 30e6, 45e6, 60e6, 80e6, 100e6, 150e6, 220e6, 320e6, 500e6, 1000e6); MAIN = MU.index(60e6); torch.set_num_threads(1)
R.fit = lambda x, y, h, s: selector.fit(x, y, h, s, 10000 if h else 4000); L = lambda n, C: split(np.concatenate([np.load(f'{F}/{m}_{c}.npz')['o'] for m in n for c in C])); parts = lambda opt, k: np.array(pickle.load(open(HD / 'rx_parts.pkl', 'rb'))[opt + k]) if False else pd.read_csv(HD / f'rx_parts{opt}_{k}.csv').cycles.to_numpy()
def signals3(n, seed): p = [signals(c, n, seed + i) for i, c in enumerate(CH)]; return {k: np.concatenate([q[k] for q in p]) for k in 'YKNRC'}
if A[0] == 'parts':
    k, opt = A[1:3]; H = 16 if k == 'network' else 0; o = R.train({a: v[::40] for a, v in L(['big0'], CH).items()}, H); s = signals3(8, 896000000); B, P = full(opt, o, [LO] * 6, s, True, k + '_parts'); pd.DataFrame(dict(part=['simple', 'features 1', 'one judgement', 'round 1', 'peek', 'rounds 2 and 3', 'joint attempt', 'features 2'], cycles=P)).to_csv(HD / f'rx_parts{opt}_{k}.csv', index=False, float_format='%.6g'); print(opt, k, P.round().tolist(), 'model/chip', R.cycles(R.run(R.scores(o, h := split(go(s, lib()))), h['ok'], [LO] * 6), P, 1).sum() / B[:, 5].sum())
if A[0] == 'train':
    H, seed = int(A[1]), int(A[2]); o = R.train(L([f'big{i}' for i in range(4)], CH), H, seed); th = L(['thr'], CH); o['T'] = R.curve(R.scores(o, th), th['ok'], parts('-O3', 'network' if H else 'linear'), MU); pickle.dump(o, open(f'{F}/sel_{H}_{seed}.pkl', 'wb')); print(H, seed, o['T'][MAIN], flush=True)
if A[0] == 'test':
    M = {'linear': [pickle.load(open(f'{F}/sel_0_0.pkl', 'rb'))], 'network': [pickle.load(open(f'{F}/sel_16_{q}.pkl', 'rb')) for q in range(3)]}; g = np.random.default_rng(42); rows = []
    def hull(x, y):                                                                                  # lower convex hull of work over correct blocks: every point on it can be reached by mixing two settings; favours the linear rule
        o = np.argsort(x); h = []
        for p in zip(x[o], y[o]):
            while len(h) > 1 and (h[-1][0] - h[-2][0]) * (p[1] - h[-2][1]) <= (h[-1][1] - h[-2][1]) * (p[0] - h[-2][0]): h.pop()
            h.append(p)
        h = np.array(h); i = int(h[:, 1].argmin()); return h[i:]
    for ch in TE:
        d = L(['te'], [ch]); n = len(d['ok']); sc = {k: [R.scores(o, d) for o in v] for k, v in M.items()}; W = g.multinomial(n, np.full(n, 1 / n), 1000).astype(np.float32) / n; Wn = g.multinomial(3, np.full(3, 1 / 3), 1000) / 3
        for opt in ('-O3', '-Os'):
            C = {k: parts(opt, k) for k in M}; b = R.run(sc['linear'][0], d['ok'], [LO] * 6); base = np.c_[b[0], R.cycles(b, C['linear'], 0)]; simple = C['linear'][0] + C['linear'][3] + C['linear'][5]; al = lambda k: np.stack([np.stack([np.c_[r[0], R.cycles(r, C[k], 1)] for r in (R.run(s, d['ok'], t) for t in o['T'])], 1) for s, o in zip(sc[k], M[k])], 1).astype(np.float32)   # blocks, trainings, prices, (correct, cycles)
            X = {k: al(k) for k in M}; m = lambda a: a.astype(np.float64).mean(0); bt = lambda a: (W @ a.reshape(n, -1)).reshape(1000, *a.shape[1:]); B0, BL, BN = bt(base.astype(np.float32)), bt(X['linear'])[:, 0], np.einsum('rq,rqpv->rpv', Wn, bt(X['network'])); p0, pl, pn = m(base), m(X['linear'])[0], m(X['network']).mean(0); eq = lambda l, c: np.interp(c, *hull(l[:, 0], l[:, 1]).T)
            for i, mu in enumerate(MU):
                E = np.array([eq(l, x[i, 0]) for l, x in zip(BL, BN)]); e = eq(pl, pn[i, 0]); ci = lambda v: np.quantile(v, [.025, .975]); r = dict(channel=ch, build=opt, price=mu / 1e6, main=i == MAIN, correct_no_selector=p0[0], correct_simple=d['ok'][:, 0].mean(), correct_network=pn[i, 0], correct_linear=pl[i, 0], simple=simple / p0[1], network=pn[i, 1] / p0[1], linear_same_price=pl[i, 1] / p0[1], linear_same_correct=e / p0[1], network_vs_linear=pn[i, 1] / e, Mcycles_no_selector=p0[1] / 1e6)
                for nm, v in (('network', BN[:, i, 1] / B0[:, 1]), ('network_vs_linear', BN[:, i, 1] / E), ('lost', B0[:, 0] - BN[:, i, 0])): r[nm + '_lo'], r[nm + '_hi'] = ci(v)
                r['linear_covers'] = pl[:, 0].min() <= pn[i, 0] <= pl[:, 0].max(); rows.append(r)
                if opt == '-O3' or i == MAIN: print(ch, opt, f"{mu/1e6:5.0f}", '*' if i == MAIN else ' ', f"correct {p0[0]:.4f} -> {pn[i,0]:.4f} (lost {r['lost_lo']:.4f} to {r['lost_hi']:.4f}) work {r['network']:.4f} [{r['network_lo']:.4f}, {r['network_hi']:.4f}] linear {r['linear_same_correct']:.4f} ratio {r['network_vs_linear']:.4f} [{r['network_vs_linear_lo']:.4f}, {r['network_vs_linear_hi']:.4f}] covers {r['linear_covers']}", flush=True)
    pd.DataFrame(rows).to_csv(HD / 'rx_test.csv', index=False, float_format='%.5g')
if A[0] == 'chip':
    opt = A[1]; o = pickle.load(open(f'{F}/sel_16_0.pkl', 'rb')); s = signals3(16, 897000000); h = split(go(s, lib())); B, _ = full(opt, o, o['T'][MAIN], s, False, 'final'); r = R.run(R.scores(o, h), h['ok'], o['T'][MAIN]); m = R.cycles(r, parts(opt, 'network'), 1); same = np.array_equal(np.c_[r[0], r[1], r[2], r[3]].astype(int), B[:, 1:5]); print(opt, 'same decisions and results', same, 'cycles chip', B[:, 5].mean(), 'from the parts', m.mean(), 'ratio', B[:, 5].sum() / m.sum()); pd.DataFrame(np.c_[B, m], columns=['block', 'correct', 'first_rounds', 'full_decodings', 'joint_attempts', 'cycles', 'cycles_from_parts']).to_csv(HD / f'rx_chip{opt}.csv', index=False, float_format='%.0f')
