"""Receiver with memory: training and test. PROTOCOL.md, part "Memory of the channels". F: folder with the logs of mem_make.py.
python mem_test.py train H SEED F (selector with memory); python mem_test.py nomem H SEED F (same data and recipe, memory never used); python mem_test.py tune NAME F; python mem_test.py explore F
python mem_test.py test CASE F OUT [DEVICES SEED] -> means per device; python mem_test.py collect OUT -> mem_test.csv"""
import sys, pickle, glob; ARG = sys.argv[1:]; sys.argv = ['x']; from mem import *; torch.set_num_threads(1); F = ARG[2] if ARG[0] == 'test' else ARG[-1]
L = lambda p: unpack(np.concatenate([np.load(f)['o'] for f in sorted(glob.glob(f'{F}/{p}*.npz'))])); C = lambda H, opt='-O3': pd.read_csv(HD / f"mem_parts{opt}_{'network' if H else 'linear'}.csv").cycles.to_numpy()
def forget(d): d = dict(d); d['have'] = np.zeros(len(d['have']), bool); d['f1'] = d['f1'].copy(); d['f1'][:, 8:] = 0; return d
if ARG[0] in ('train', 'nomem', 'tune'):
    if ARG[0] == 'tune': f = f'{F}/{ARG[1]}.pkl'; o = pickle.load(open(f, 'rb')); mem = 'train' in ARG[1]                     # thresholds again, after the cycles were measured with trained weights
    else: mem = ARG[0] == 'train'; H, seed = int(ARG[1]), int(ARG[2]); f = f'{F}/{ARG[0]}_{H}_{seed}.pkl'; g = (lambda d: d) if mem else forget; o = train(g(L('tr')), H, seed)
    V = L('th') if mem else forget(L('th')); c = C(o['H']).copy(); c[8] *= mem; o['T'] = tune(o, V, c); pickle.dump(o, open(f, 'wb')); print(ARG[:-1], o['T'], flush=True)
if ARG[0] == 'explore':
    d = L('dv'); z = forget(d); c0 = C(0).copy(); base = lambda ok, m: (ok.any(1), None); rows = []
    def full(d, mem): ok = np.where(d['have'][:, None], d['ok'][:, :4], d['ok'][:, 1:]); g = d['ok0'] | ok.any(1); at = np.where(d['ok0'], 0, np.where(ok.any(1), ok.argmax(1) + 1, 4)); return g, c0[0] + (c0[3] + c0[5]) * (1 + at) + at * (c0[6] + c0[7]) + mem * c0[8]
    R0 = full(z, 0); res = {'full': R0, 'full + memory': full(d, 1)}
    for f in sorted(glob.glob(f'{F}/*_*_*.pkl')): o = pickle.load(open(f, 'rb')); m = 'train' in f; q = d if m else z; r = run(scores(o, q), q, o['T']); res[Path(f).stem] = (r[0], cost(r, C(o['H']), m))
    for k, (a, b) in res.items(): print(f'{k:14s} delivered {a.mean():.4f} saved {1 - b.mean() / R0[1].mean():.4f} cycles + price x lost {(b.mean() + 60e6 * (1 - a.mean())) / 1e6:.3f}')

CASES = [(k, fd, ms) for k, fd in (('EPA', 5), ('ETU', 1), ('EVA', 5)) for ms in (30, 120, 480)]; NAMES = ['full', 'full + memory', 'network + memory', 'linear + memory', 'network']
if ARG[0] == 'test':
    i, out = int(ARG[1]), ARG[3]; m, seed = (int(ARG[4]), int(ARG[5])) if len(ARG) > 4 else (500, 957000001 + i); k, fd, ms = CASES[i]; P = lambda n: pickle.load(open(f'{F}/{n}.pkl', 'rb')); s = sequences(k, m, seed, fd, ms); z = P('train_0_0'); c0 = C(0); op = looplib(f'open{i}', z, [LO] * 6); per = lambda v: v.reshape(m, T).mean(1); res = {}
    for nm, mem in (('full', 0), ('full + memory', 1)): o = loop(s, op, mem); res[nm] = [[per(o[:, 0]), per(c0[0] + mem * c0[8] + o[:, 1] * c0[3] + o[:, 2] * c0[5] + o[:, 3] * (c0[6] + c0[7])), per(o[:, 3])]]
    for nm, fs, mem in (('network + memory', [f'train_16_{q}' for q in range(3)], 1), ('linear + memory', ['train_0_0'], 1), ('network', [f'nomem_16_{q}' for q in range(3)], 0)):
        res[nm] = []
        for q, n in enumerate(fs): w = P(n); o = loop(s, looplib(f'sel{i}{mem}{w["H"]}{q}', w, w['T']), mem); c = C(w['H']); res[nm].append([per(o[:, 0]), per(c[0] + c[1] + mem * c[8] + o[:, 6] * c[2] + o[:, 1] * (c[3] + c[4]) + o[:, 2] * c[5] + o[:, 3] * (c[6] + c[7])), per(o[:, 3])])
    if len(ARG) > 4:                                                                                 # rehearsal: without a memory the closed loop must agree with run() on a log
        w = P('nomem_16_0'); d = forget(unpack(log(s, loglib(f'c{i}')))); r = run(scores(w, d), d, w['T']); o = loop(s, looplib(f'chk{i}', w, w['T']), 0); print('loop = log', np.array_equal(np.c_[r[0], r[1], r[2], r[3], r[4]].astype(int), o[:, [0, 1, 2, 3, 6]]))
    np.savez(f'{out}/case{i}.npz', **{n: np.mean(v, 0) for n, v in res.items()}); print(CASES[i], {n: np.mean(v, 0).mean(1).round(4).tolist() for n, v in res.items()}, flush=True)
if ARG[0] == 'collect':
    D = [np.load(f'{F}/case{i}.npz') for i in range(9)]; rows = []; g = np.random.default_rng(42); q = lambda v: np.quantile(v, [.025, .975])
    for name, ids in [('%s%d, %d ms' % c, [i]) for i, c in enumerate(CASES)] + [('all', range(9))]:
        X = {n: np.concatenate([D[i][n] for i in ids], 1) for n in NAMES}; n = X['full'].shape[1]; W = g.multinomial(n, np.full(n, 1 / n), 4000) / n; B = {k: W @ v.T for k, v in X.items()}; M = {k: v.mean(1) for k, v in X.items()}; tot = lambda v: v[..., 1] + 60e6 * (1 - v[..., 0])
        for k in NAMES:
            r = dict(case=name, receiver=k, devices=n, blocks=n * T, correct=M[k][0], Mcycles=M[k][1] / 1e6, attempts=M[k][2], saved=1 - M[k][1] / M['full'][1], more_delivered=M[k][0] - M['full'][0]); r['saved_lo'], r['saved_hi'] = q(1 - B[k][:, 1] / B['full'][:, 1]); r['more_lo'], r['more_hi'] = q(B[k][:, 0] - B['full'][:, 0])
            if k == 'network + memory':
                for o in ('linear + memory', 'network'): t = o.split()[0]; r[f'cost_vs_{t}'] = 1 + (tot(M[k]) - tot(M[o])) / M[o][1]; r[f'cost_vs_{t}_lo'], r[f'cost_vs_{t}_hi'] = q(1 + (tot(B[k]) - tot(B[o])) / B[o][:, 1])
            rows.append(r)
    r = pd.DataFrame(rows); r.to_csv(HD / 'mem_test.csv', index=False, float_format='%.5g'); pd.set_option('display.width', 250); pd.set_option('display.max_columns', 30); print(r[['case', 'receiver', 'correct', 'more_delivered', 'more_lo', 'more_hi', 'saved', 'saved_lo', 'saved_hi', 'attempts', 'cost_vs_linear', 'cost_vs_linear_hi', 'cost_vs_network', 'cost_vs_network_hi']].round(4).to_string())
