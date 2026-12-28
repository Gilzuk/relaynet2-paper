"""Test of the stored starts, NB-IoT; PROTOCOL.md, part "Better starts". python starts_test.py explore F (threshold blocks); python starts_test.py test F -> starts_test.csv (F: training folder with the test logs te of starts_rx.py)"""
import sys; B_ = sys.argv[1:]; sys.argv = ['x']; from starts_rx import *; F = B_[1]; TE = ('EPA', 'ETU', 'EVA', 'robot1') if B_[0] == 'test' else CH; tag = 'te' if B_[0] == 'test' else 'th'; g = np.random.default_rng(42); q95 = lambda v: np.quantile(v, [.025, .975]); PK = lambda n: pickle.load(open(f'{F}/{n}.pkl', 'rb')); S = {}; rows = []
CN, CL = parts(True, '-O3', 'network'), parts(True, '-O3', 'linear'); C0N, C0L = parts(False, '-O3', 'network'), parts(False, '-O3', 'linear')
ARMS = {'full, letter': ('old', None, C0L), 'full, new starts': ('new', None, CL), 'network, letter starts': ('old', [f'old_16_{i}' for i in range(3)], C0N), 'linear, letter starts': ('old', ['old_0_0'], C0L), 'network, new starts': ('new', [f'new_16_{i}' for i in range(3)], CN), 'linear, new starts': ('new', ['new_0_0'], CL)}
for ch in TE:
    D = {w: load(F, w, [tag], [ch]) for w in ('old', 'new')}; n = len(D['old']['ok']); assert np.array_equal(D['old']['ok'][:, 0], D['new']['ok'][:, 0]); X = {}
    for a, (w, sel, C) in ARMS.items():
        d = D[w]
        if sel is None: r = R.run(R.scores(PK(f'{w}_0_0'), d), d['ok'], [LO] * 6); v = [np.c_[r[0], R.cycles(r, C, 0), r[3]]]
        else: v = [np.c_[r[0], R.cycles(r, C, 1), r[3]] for r in (R.run(R.scores(o, d), d['ok'], o['T']) for o in map(PK, sel))]
        X[a] = np.mean(v, 0)
    S[ch] = X; pre = {w: [100 * D[w]['ok'][:, :k + 1].any(1).mean() for k in range(5)] for w in D}; print(ch, n, 'delivered after 0 to 4 attempts, letter', np.round(pre['old'], 2).tolist(), 'new', np.round(pre['new'], 2).tolist(), flush=True)
    rows += [dict(channel=ch, receiver=f'{w} starts, {k} attempts', blocks=n, correct=pre[w][k] / 100) for w in D for k in range(5)]
tot = lambda m: m[..., 1] + 60e6 * (1 - m[..., 0])
for ch in (*TE, 'all'):
    ids = TE if ch == 'all' else [ch]; M = {a: np.mean([S[c][a].mean(0) for c in ids], 0) for a in ARMS}; B = {a: 0 for a in ARMS}
    for c in ids:
        n = len(S[c]['full, letter']); W = g.multinomial(n, np.full(n, 1 / n), 1000) / n
        for a in ARMS: B[a] = B[a] + W @ S[c][a] / len(ids)
    for a in ARMS:
        r = dict(channel=ch, receiver=a, blocks=sum(len(S[c][a]) for c in ids), correct=M[a][0], Mcycles=M[a][1] / 1e6, attempts=M[a][2], saved=1 - M[a][1] / M['full, letter'][1], more=M[a][0] - M['full, letter'][0], total=tot(M[a]) / 1e6); r['saved_lo'], r['saved_hi'] = q95(1 - B[a][:, 1] / B['full, letter'][:, 1]); r['more_lo'], r['more_hi'] = q95(B[a][:, 0] - B['full, letter'][:, 0])
        if a == 'network, new starts': f = 'full, new starts'; r['lost_vs_new_full'] = M[f][0] - M[a][0]; r['lost_vs_new_full_lo'], r['lost_vs_new_full_hi'] = q95(B[f][:, 0] - B[a][:, 0]); r['saved_vs_new_full'] = 1 - M[a][1] / M[f][1]; r['saved_vs_new_full_lo'], r['saved_vs_new_full_hi'] = q95(1 - B[a][:, 1] / B[f][:, 1])
        if a == 'network, new starts':
            for o, k in (('network, letter starts', 'old_network'), ('linear, new starts', 'linear')): r[f'total_vs_{k}'] = tot(M[a]) / tot(M[o]); r[f'total_vs_{k}_lo'], r[f'total_vs_{k}_hi'] = q95(tot(B[a]) / tot(B[o]))
        rows.append(r)
r = pd.DataFrame(rows); pd.set_option('display.width', 260); pd.set_option('display.max_columns', 40); print(r[r.Mcycles.notna()][['channel', 'receiver', 'correct', 'more', 'more_lo', 'more_hi', 'saved', 'saved_lo', 'saved_hi', 'attempts', 'total', 'total_vs_old_network', 'total_vs_old_network_hi', 'total_vs_linear', 'total_vs_linear_hi']].round(4).to_string())
print(r[r.lost_vs_new_full.notna()][['channel'] + [c for c in r if 'new_full' in c]].round(4).to_string())
if B_[0] == 'test': r.to_csv(HD / 'starts_test.csv', index=False, float_format='%.5g')
