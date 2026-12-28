"""Final test of the 12 ms deadline of NB-IoT; PROTOCOL.md, part "Deadline". F: folder with the blocks and selectors of rx_test.py. python deadline_test.py tune MHZ F; python deadline_test.py test F (new blocks F/dl_*.npz) -> deadline.csv"""
import sys, pickle; from deadline import *; import pandas as pd; from pathlib import Path; F = sys.argv[-1]; MHZ = (100, 130, 165, 240, 400); MU = 60e6; NAMES = ('sel_0_0', 'sel_16_0', 'sel_16_1', 'sel_16_2'); MAIN = 3
sp = lambda o: (lambda a: dict(f1=o[:, :8], f2=a[:, :, :6], fd0=o[:, 8:13], fd=a[:, :, 6:11], ok=np.c_[o[:, 13], a[:, :, 11]].astype(bool)))(o[:, 14:62].reshape(-1, 4, 12)); P = lambda k: pd.read_csv(HD / f"rx_parts-O3_{'linear' if k == 'sel_0_0' else 'network'}.csv").cycles.to_numpy(); M = {k: pickle.load(open(f'{F}/{k}.pkl', 'rb')) for k in NAMES}
if sys.argv[1] == 'tune':
    f = int(sys.argv[2]); B = f * 12e3; D = [sp(np.load(f'{F}/thr_{c}.npz')['o']) for c in ('EPA', 'ETU', 'robot0')]; d = {k: np.concatenate([x[k] for x in D]) for k in D[0]}; r = {}
    s = scores(M['sel_0_0'], d); r['order'] = max((True, False), key=lambda o: run_deadline(s, d['ok'], [LO] * 6, P('sel_0_0'), 0, B, o)[0].mean())
    for k in NAMES: r[k] = tune(scores(M[k], d), d['ok'], P(k), B, [M[k]['T'][MAIN], [LO] * 6, [2 ** 40] + [LO] * 5], MU)
    pickle.dump(r, open(f'{F}/dl_{f}.pkl', 'wb')); print(f, 'simple stage decoded' if r['order'] else 'joint attempt at once', flush=True)
else:
    g = np.random.default_rng(43); rows = []; ci = lambda v: np.quantile(v, [.025, .975])
    for ch in ('EPA', 'ETU', 'robot1'):
        d = sp(np.load(f'{F}/dl_{ch}.npz')['o']); n = len(d['ok']); sc = {k: scores(M[k], d) for k in NAMES}; W = g.multinomial(n, np.full(n, 1 / n), 1000).astype(np.float32) / n; Wn = g.multinomial(3, np.full(3, 1 / 3), 1000) / 3; bt = lambda x: np.stack([W @ x[0].astype(np.float32), W @ (x[1] / 1e6).astype(np.float32)], 1); mn = lambda x: np.array([x[0].mean(), x[1].mean() / 1e6]); J = lambda a: a[..., 1] + MU / 1e6 * (1 - a[..., 0])
        for f in MHZ:
            t = pickle.load(open(f'{F}/dl_{f}.pkl', 'rb')); B = f * 12e3; X = {'fixed': run_deadline(sc['sel_0_0'], d['ok'], [LO] * 6, P('sel_0_0'), 0, B, t['order']), **{k: run_deadline(sc[k], d['ok'], t[k], P(k), 1, B) for k in NAMES}}; R = {k: bt(v) for k, v in X.items()}; m = {k: mn(v) for k, v in X.items()}
            N = [k for k in NAMES if '_16_' in k]; rn = np.einsum('rq,qrv->rv', Wn, np.stack([R[k] for k in N])); mN = np.mean([m[k] for k in N], 0); o = np.mean([mn(run_deadline(sc[k], d['ok'], M[k]['T'][MAIN], P(k), 1, B)) for k in N], 0); a, b = 'fixed', 'sel_0_0'
            r = dict(channel=ch, MHz=f, order='simple first' if t['order'] else 'joint at once', correct_simple=d['ok'][:, 0].mean(), correct_fixed=m[a][0], correct_linear=m[b][0], correct_network=mN[0], correct_network_old_thresholds=o[0], Mcycles_fixed=m[a][1], Mcycles_linear=m[b][1], Mcycles_network=mN[1])
            for nm, v, q in (('gain', rn[:, 0] - R[a][:, 0], mN[0] - m[a][0]), ('work', rn[:, 1] / R[a][:, 1], mN[1] / m[a][1]), ('cost_minus_linear', J(rn) - J(R[b]), J(mN) - J(m[b]))): r[nm] = q; r[nm + '_lo'], r[nm + '_hi'] = ci(v)
            rows.append(r); print(ch, f, r['order'], ' '.join(f'{k} {v:.4f}' for k, v in r.items() if not isinstance(v, (str, int))), flush=True)
    pd.DataFrame(rows).to_csv(HD / 'deadline.csv', index=False, float_format='%.5g')
