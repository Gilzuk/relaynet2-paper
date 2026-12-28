"""EXPLORATION: does the selector decide better if it remembers the blocks before ("momentum")? NB-IoT, one copy, sequences of 40 blocks of one device: SNR (5 to 25 dB) and SIR (-3 to 15 dB) fixed per sequence, both channels EPA or ETU with Jakes fading (exact J0 correlation per tap), new noise, data and symbols of the other cell in every block.
Cases: Doppler 1 or 5 Hz (the NB-IoT tests of TS 36.101 use EPA5 and ETU1) and 10, 40 or 160 ms between blocks (assumed). Memory: running averages (weight 1/2 for the newest) and last values of two outcomes the receiver sees itself: did the simple stage deliver, did the search deliver.
python history.py make OUT SEED SEQUENCES; python history.py test F SEED -> history_SEED.json in F; python history.py collect F -> history.csv"""
import sys; A_ = sys.argv[1:]; sys.argv = ['x']; import json, glob, numpy as np, pandas as pd, torch, rx, link, rx_sel as R, selector; from scipy.special import j0; from scipy.stats import rankdata
torch.set_num_threads(1); T = 40; CASES = [(k, fd, ms) for k in ('EPA', 'ETU') for fd in (1, 5) for ms in (10, 40, 160)]; LO = -2 ** 31; HD = rx.HD
if A_[0] == 'make':
    out, seed, m = A_[1], int(A_[2]), int(A_[3]); f = rx.lib(); O, I = [], []
    for ci, (k, fd, ms) in enumerate(CASES):
        g = torch.Generator().manual_seed(seed * 100 + ci); d, p = np.array(link.PDP[k][0]) * 1e-9, 10 ** (np.array(link.PDP[k][1]) / 10); p = p / p.sum(); E = np.exp(-2j * np.pi * d[:, None] * np.arange(12) * 15e3); t = np.arange(T) * ms * 1e-3; w, V = np.linalg.eigh(j0(2 * np.pi * fd * (t[:, None] - t))); L = V * np.sqrt(np.maximum(w, 0)); n = m * T
        ch = [torch.tensor(((np.einsum('ij,mjl->mil', L, link.cn(g, m, T, len(p)).numpy()) * p ** .5) @ E).reshape(n, 12)).to(torch.complex64) for _ in range(2)]; link.channel = lambda *a: ch; snr, sir = (5 + 20 * torch.rand(m, generator=g)).repeat_interleave(T), (-3 + 18 * torch.rand(m, generator=g)).repeat_interleave(T)
        c, x, y, *_ = link.blocks3(k, n, snr, sir, g); Y, N = rx.quant(y, 10 ** (-snr / 10)); O.append(rx.go(dict(Y=Y, K=x[:, :8].numpy().astype(np.uint8).copy(), N=N, R=np.round(np.random.default_rng(seed * 100 + ci).normal(size=(n, 4, 4, 2)) / 2 ** .5 * 4096).astype(np.int16), C=c.numpy().astype(np.uint8).copy()), f)); I += [ci] * n
    np.savez_compressed(out, o=np.concatenate(O), case=np.array(I)); print(out, len(I), flush=True)
def hist(simple, tried, found):
    """what the receiver saw, (sequences, T) each -> (sequences, T, 4): averages and last values of simple stage and search, +-1, 0 at the start"""
    e = np.zeros((len(simple), 2)); l = np.zeros((len(simple), 2)); H = np.zeros((*simple.shape, 4))
    for t in range(simple.shape[1]):
        H[:, t] = np.c_[e, l]; v = np.where(simple[:, t], 1., -1.); e[:, 0] = (e[:, 0] + v) / 2; l[:, 0] = v; q = tried[:, t]; v = np.where(found[:, t], 1., -1.); e[q, 1] = (e[q, 1] + v[q]) / 2; l[q, 1] = v[q]
    return H
def feats(d, H):
    X = [x[..., :n].astype(np.float32) for x, n in zip(R.inputs(d), R.NI)]
    if H is None: return X
    h = H.reshape(-1, 4).astype(np.float32); return [np.concatenate([x, h if x.ndim == 2 else np.repeat(h[:, None], 4, 1)], -1) for x in X]
def train(d, H, units, seed):
    ok = d['ok']; X = feats(d, H); fail = ~ok[:, 1:]; later = np.stack([ok[:, i + 2:].any(1) if i < 3 else np.zeros(len(ok), bool) for i in range(4)], 1); use = fail.copy(); use[:, -1] = False; fl = lambda x: x.reshape(-1, x.shape[-1]); return [selector.fit(x, y, units, seed, 4000) for x, y in ((X[0], ok[:, 0]), (X[1], ok[:, 1:].any(1)), (fl(X[2]), ok[:, 1:].ravel()), (X[3][use], later[use]), (X[4], ok[:, 0]), (fl(X[5]), ok[:, 1:].ravel()))]
def score(f, X): return [np.round(g(x.reshape(-1, x.shape[-1])).reshape(x.shape[:-1]) * 65536).astype(np.int64) for g, x in zip(f, X)]
def seen(r, ok): sg = r[0] & ok[:, 0] & (r[3] == 0); return sg.reshape(-1, T), (r[3] > 0).reshape(-1, T), (r[0] & (r[3] > 0)).reshape(-1, T)
def closed(f, d, th):
    """the receiver with its own memory, block after block"""
    n = len(d['ok']) // T; idx = np.arange(n * T).reshape(n, T); e, l = np.zeros((n, 2)), np.zeros((n, 2)); out = [np.zeros(n * T, int) for _ in range(5)]; HH = np.zeros((n, T, 4))
    for t in range(T):
        i = idx[:, t]; q = {k: v[i] for k, v in d.items()}; H = np.c_[e, l]; HH[:, t] = H; r = R.run(score(f, feats(q, H)), q['ok'], th); [o.__setitem__(i, v) for o, v in zip(out, r)]; sg = r[0] & (r[3] == 0); v = np.where(sg, 1., -1.); e[:, 0] = (e[:, 0] + v) / 2; l[:, 0] = v; u = r[3] > 0; v = np.where(r[0], 1., -1.); e[u, 1] = (e[u, 1] + v[u]) / 2; l[u, 1] = v[u]
    out[0] = out[0].astype(bool); return tuple(out), HH
if A_[0] == 'test':
    F, seed = A_[1], int(A_[2]); L = lambda p: (lambda Z: (rx.split(np.concatenate([z['o'] for z in Z])), np.concatenate([z['case'] for z in Z])))([np.load(f) for f in sorted(glob.glob(f'{F}/{p}*.npz'))]); (D, _), (V, _), (E, ce) = L('tr'), L('th'), L('ev'); C0 = pd.read_csv(HD / 'rx_parts-O3_linear.csv').cycles.to_numpy(); rows = []
    fr = lambda d: R.run([np.zeros(len(d['ok']), np.int64)] * 2 + [np.zeros((len(d['ok']), 4), np.int64)] * 2 + [np.zeros(len(d['ok']), np.int64), np.zeros((len(d['ok']), 4), np.int64)], d['ok'], [LO] * 6); full = fr(E); ok = E['ok']; at = np.where(ok[:, 0], 0, np.where(ok[:, 1:].any(1), ok[:, 1:].argmax(1) + 1, 0)); g = ok.any(1); res = {'full': (full[0], R.cycles(full, C0, 0)), 'perfect foresight': (g, C0[0] + g * (C0[3] + C0[5]) + at * (C0[6] + C0[7]))}
    for u, nm in ((16, 'network'), (0, 'linear')):
        C = pd.read_csv(HD / f"rx_parts-O3_{'network' if u else 'linear'}.csv").cycles.to_numpy(); f = train(D, None, u, seed); th = R.curve(score(f, feats(V, None)), V['ok'], C, (60e6,))[0]; r = R.run(score(f, feats(E, None)), ok, th); res[nm] = (r[0], R.cycles(r, C, 1))
        CH = C.copy(); CH[2] *= 1.4; CH[1] += 100; r0 = fr(D); H = hist(*seen(r0, D['ok'])); HV = hist(*seen(fr(V), V['ok']))         # a judgement with four more inputs: + 40% assumed
        for _ in range(2): f = train(D, H, u, seed); th = R.curve(score(f, feats(V, HV)), V['ok'], CH, (60e6,))[0]; H, HV = closed(f, D, th)[1], closed(f, V, th)[1]        # second training on the memory of the own decisions
        r, HE = closed(f, E, th); res[nm + ' + memory'] = (r[0], R.cycles(r, CH, 1))
    for ci in (*range(12), -1):
        m = np.ones(len(ce), bool) if ci < 0 else ce == ci
        for k, (a, b) in res.items(): rows.append(dict(seed=seed, case='all' if ci < 0 else '%s %d Hz %d ms' % CASES[ci], receiver=k, blocks=int(m.sum()), correct=a[m].mean(), saved=1 - b[m].mean() / res['full'][1][m].mean(), lost=res['full'][0][m].mean() - a[m].mean(), total=(b[m].mean() + 60e6 * (1 - a[m].mean())) / 1e6))
    if seed == 0: y = ok.astype(bool); z = pd.DataFrame(dict(c=ce, y=y[:, 0], prev=np.r_[False, y[:-1, 0]], t=np.arange(len(ce)) % T))[lambda q: q.t > 0]; print('simple stage: P(fails | previous failed), P(fails | previous worked):'); print({('%s %d Hz %d ms' % CASES[c]): (round(1 - q.y[~q.prev].mean(), 2), round(1 - q.y[q.prev].mean(), 2)) for c, q in z.groupby('c')})
    json.dump(rows, open(f'{F}/history_{seed}.json', 'w')); print(pd.DataFrame(rows)[lambda q: q.case == 'all'].round(4).to_string(), flush=True)
if A_[0] == 'collect': r = pd.concat([pd.DataFrame(json.load(open(f))) for f in sorted(glob.glob(f'{A_[1]}/history_*.json'))]); r.to_csv(HD / 'history.csv', index=False, float_format='%.6g'); print(r.groupby(['case', 'receiver'])[['correct', 'saved', 'lost', 'total']].mean().unstack().round(4)[['saved', 'lost', 'total']].to_string())
