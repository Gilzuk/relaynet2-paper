"""The selector with 1 to 2048 copies of the NB-IoT block; PROTOCOL.md, part "Repetitions". F: blocks of rep.py; G: folder with the selectors of rx_test.py (used unchanged for 1, 2 and 4 copies: one group).
More than one group: the simple stage of all groups is always decoded; if it fails, two questions: is a joint attempt on the first half of the groups worth it, and after a failed decoding, on the other half?
python rep_test.py train H SEED F G; python rep_test.py explore F G; python rep_test.py test F G -> rep_test.csv"""
import sys; A_ = sys.argv[1:]; sys.argv = ['x']; import pickle, rep, rx_sel as R, selector, numpy as np, pandas as pd, torch; from rep import HD, split, split3
F, G = A_[-2:]; CH = dict(tr=('EPA', 'ETU', 'robot0'), thr=('EPA', 'ETU', 'robot0'), te=('EPA', 'ETU', 'robot1')); INTER, SIGNAL = ('same', 'random'), ('weak', 'strong'); COPIES = [2 ** i for i in range(12)]; MU = (20e6, 30e6, 45e6, 60e6, 80e6, 100e6, 150e6, 220e6); MAIN = MU.index(60e6); MAIN1 = 3; LO = -2 ** 31
C1 = {h: pd.read_csv(HD / f"rx_parts-O3_{'network' if h else 'linear'}.csv").cycles.to_numpy() for h in (0, 16)}; COPY, SCALE, CHAN, GROUP, JOINT, SUM = pd.read_csv(HD / 'rep_parts.csv').cycles; FEAT, R1, PEEK, R3 = C1[0][[1, 3, 4, 5]]; DEC = R1 + R3 + SUM
load = lambda k, c, m, s, r: np.load(f'{F}/{k}_{c}_{m}_{s}_{r}.npz')['o']; sel = lambda f, h, s: pickle.load(open(f'{f}_{h}_{s}.pkl', 'rb')); groups = lambda r: max(r // 4, 1)
pad = lambda X: np.concatenate([X, np.zeros((len(X), 13 - X.shape[1]), X.dtype)], 1); inputs = lambda d: [np.c_[d['f1'], d['fd0']], np.c_[d['f1'][:, :7], d['f2'][:, 0]]]
def scores(o, d): return [R.judge(o, i, x) for i, x in enumerate(inputs(d))]
def base(r): N = groups(r); return r * COPY * (r > 1) + (SCALE if r > 1 else 0) * N                 # receiving: the same for all receivers
def run(s, d, N, t, judge):
    """N > 1 groups -> correct, cycles without receiving. judge 0: no selector"""
    ok = d['ok']; f = ~ok[:, 0]; c = np.full(len(ok), N * (CHAN + GROUP - FEAT) + DEC); a = f & (s[0] >= t[0]); b = a & ~ok[:, 1] & (s[1] >= t[1]); h = N // 2
    c += (f * (N * (CHAN + GROUP) + PEEK + judge) + (a & ~ok[:, 1]) * judge) * (judge > 0) + a * (h * JOINT + DEC) + b * ((N - h) * JOINT + DEC); return ok[:, 0] | (a & ok[:, 1]) | (b & ok[:, 2]), c     # after a failure the features are computed in a second pass over the groups
def train(cells, thr, H, seed):
    fit = lambda x, y: selector.fit(x.astype(np.float32), y, H, seed, 10000 if H else 4000); o = dict(H=H, W1=[], B1=[], W2=[], B2=[]); D = [d for _, d in cells]; f = [~d['ok'][:, 0] for d in D]; X = [inputs(d) for d in D]
    T = [(np.concatenate([x[0][m] for x, m in zip(X, f)]), np.concatenate([d['ok'][m, 1:].any(1) for d, m in zip(D, f)])), (np.concatenate([x[1][m & ~d['ok'][:, 1]] for x, d, m in zip(X, D, f)]), np.concatenate([d['ok'][m & ~d['ok'][:, 1], 2] for d, m in zip(D, f)]))]
    for x, y in T:
        x = x.astype(np.float32); m, s = x.mean(0), x.std(0) + 1e-6; g = fit(x, y); L = [l for l in (g.net if H else [g.net]) if hasattr(l, 'weight')]; w = L[0].weight.detach().numpy() / s; b = L[0].bias.detach().numpy() - w @ m; q = np.clip(np.round(w * 65536), -32767, 32767); o['W1'].append(q); o['B1'].append(np.round(b * 65536 + (w * 65536 - q) @ m)); o['W2'].append(np.clip(np.round(L[1].weight.detach().numpy()[0] * 4096), -32767, 32767) if H else np.zeros(1)); o['B2'].append(np.round(L[1].bias.item() * 4096 * 4096) if H else 0)
    o = {k: v if k == 'H' else np.array(v).astype(np.int64) for k, v in o.items()}; S = [(N, d, scores(o, d)) for N, d in thr]; J = C1[H][2]; q = np.r_[np.arange(0, 1, .02)]; P = [np.r_[LO, np.quantile(np.concatenate([s[i][~d['ok'][:, 0]] for _, d, s in S]), q).astype(np.int64), 2 ** 31 - 1] for i in (0, 1)]; o['T'] = []
    for mu in MU:                                                                                    # price per lost block and group; every case counts equally
        cost = lambda t: np.mean([(lambda g, c: c.mean() / N + mu * (1 - g.mean()))(*run(s, d, N, t, J)) for N, d, s in S]); t = [LO, LO]
        for _ in range(3):
            for i in (0, 1): t[i] = min(P[i], key=lambda v: cost([v if j == i else t[j] for j in (0, 1)]))
        o['T'].append([int(v) for v in t])
    print(H, seed, 'trained on', [len(y) for _, y in T], 'could be saved', [round(float(y.mean()), 3) for _, y in T], 'thresholds', o['T'][MAIN], flush=True); return o
def policy(o, r, h, S1, S3):
    """-> per block: correct, cycles"""
    N = groups(r)
    if N == 1:
        d = split(o); C = C1[16 if h == 'network' else 0]
        if h == 'simple': g, c = d['ok'][:, 0], np.full(len(o), C[0] + C[3] + C[5])
        elif h == 'full': n = len(o); q = R.run([np.zeros(n, int)] * 2 + [np.zeros((n, 4), int)] * 2 + [np.zeros(n, int), np.zeros((n, 4), int)], d['ok'], [LO] * 6); g, c = q[0], R.cycles(q, C, 0)
        else: q = R.run(R.scores(S1, d), d['ok'], S1['T'][MAIN1]); g, c = q[0], R.cycles(q, C, 1)
    else:
        d = split3(o); z = [np.zeros(len(o), np.int64)] * 2
        if h == 'simple': g, c = run(z, d, N, [1, 1], 0)
        elif h == 'full': g, c = run(z, d, N, [LO, LO], 0)
        else: g, c = run(scores(S3, d), d, N, S3['T'][MAIN], C1[S3['H']][2])
    return np.stack([g, c + base(r)], 1).astype(float)
if __name__ == '__main__' and A_[0] == 'train':
    h, s = int(A_[1]), int(A_[2]); torch.set_num_threads(1); L = lambda k: [(groups(r), split3(load(k, c, m, g, r))) for c in CH[k] for m in INTER for g in SIGNAL for r in COPIES[3:]]; pickle.dump(train(L('tr'), L('thr'), h, s), open(f'{F}/rep_{h}_{s}.pkl', 'wb'))
if __name__ == '__main__' and A_[0] in ('explore', 'test'):
    test = A_[0] == 'test'; k = 'te' if test else 'thr'; rng = np.random.default_rng(45); rows = []; V = dict(simple=[(None, None)], full=[(None, None)], linear=[(sel(f'{G}/sel', 0, 0), sel(f'{F}/rep', 0, 0))], network=[(sel(f'{G}/sel', 16, s), sel(f'{F}/rep', 16, s)) for s in range(3)])
    for m in INTER:
        for g in SIGNAL:
            for r in COPIES[0 if test else 3:]:
                X = {h: [] for h in V}
                for c in CH[k]: o = load(k, c, m, g, r); [X[h].append(np.stack([policy(o, r, h, *a) for a in v])) for h, v in V.items()]
                n = [x.shape[1] for x in X['full']]; W = [rng.multinomial(j, np.full(j, 1 / j), 1000).astype(np.float32) / j for j in n]; Wn = rng.multinomial(3, np.full(3, 1 / 3), 1000) / 3; bt = lambda x: np.mean([(lambda z: np.einsum('rq,rqc->rc', Wn, z) if z.shape[1] == 3 else z[:, 0])(np.stack([w @ y.astype(np.float32) for y in v], 1)) for w, v in zip(W, x)], 0); B = {h: bt(x) for h, x in X.items()}; M = {h: np.mean([v.mean((0, 1)) for v in x], 0) for h, x in X.items()}; ci = lambda v: np.quantile(v, [.025, .975]); worst = lambda h: max(v.mean((0, 1))[0] - y.mean((0, 1))[0] for v, y in zip(X['full'], X[h])); price = 60e6 * groups(r); cost = lambda v: v[..., 1] + price * (1 - v[..., 0])
                for h in V: a, x = M[h], B[h]; b, y = M['full'], B['full']; q = dict(other_cell=m, signal=g, copies=r, receiver=h, blocks=sum(n), correct=a[0], Mcycles=a[1] / 1e6, saved=1 - a[1] / b[1], lost=b[0] - a[0], lost_worst_channel=worst(h)); q['saved_lo'], q['saved_hi'] = ci(1 - x[:, 1] / y[:, 1]); q['lost_lo'], q['lost_hi'] = ci(y[:, 0] - x[:, 0]); q['cost_vs_linear'] = cost(a) / cost(M['linear']); q['cost_vs_linear_lo'], q['cost_vs_linear_hi'] = ci(cost(x) / cost(B['linear'])); rows.append(q)
    t = pd.DataFrame(rows); print(t[['other_cell', 'signal', 'copies', 'receiver', 'blocks', 'correct', 'Mcycles', 'saved', 'saved_lo', 'lost', 'lost_hi', 'lost_worst_channel', 'cost_vs_linear', 'cost_vs_linear_hi']].round(4).to_string())
    if test: t.to_csv(HD / 'rep_test.csv', index=False, float_format='%.5g')
