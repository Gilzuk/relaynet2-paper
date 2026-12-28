"""Large confirmation on a GPU; PROTOCOL.md, part "Eight million packets". Receivers: gpu.py (same integers as the CPU). Selectors: those of the final tests, unchanged (selectors.json).
python big.py test nb|rc CHANNEL PART PACKETS -> out/test_...npz (counts, sums and products of correct and cycles per receiver, in 4 SNR x 3 SIR bins)
python big.py repeat nb|rc R -> out/repeat_...json: selectors trained from zero on new packets, then measured on new packets
python big.py collect -> big_test.csv, big_bins.csv, big_repeat.csv"""
import sys, json, time, csv; from pathlib import Path; A_ = sys.argv[1:]; sys.argv = ['x']; from gpu import *; import torch, rx_sel, rc_sel, selector
torch.set_num_threads(1); LO = -2 ** 31; O = HG / 'out'; O.mkdir(exist_ok=True); CH = dict(nb=('EPA', 'ETU', 'EVA', 'robot1'), rc=('TDL-A30', 'TDL-B100', 'TDL-C300', 'robot1')); TR = dict(nb=('EPA', 'ETU', 'robot0'), rc=('TDL-A30', 'TDL-C300', 'robot0')); MU = dict(nb=60e6, rc=400e6); SIZE = dict(nb=(100000, 20000), rc=(45000, 15000)); BATCH = 10000; NAMES = ('full', 'simple')
col = lambda f, k: [float(r[k]) for r in csv.DictReader(open(f))]
def cost(w, H):
    if w == 'nb': return np.array(col(T3 / f"chip/rx_parts-O3_{'network' if H else 'linear'}.csv", 'cycles'))
    return [*col(T3 / 'redcap/parts-O3.csv', 'cycles'), 1180 if H else 60, 20000]                     # as in ../redcap/rc_test.py
def draw(w, ch, n, seed):
    """-> output of the receiver, SNR, SIR"""
    if w == 'rc': s, snr, sir, _ = rc.packets(ch, n, seed); return go(w, s), snr, sir
    g = torch.Generator().manual_seed(seed); snr, sir = (5 + 20 * torch.rand(n, generator=g)).numpy(), (-3 + 18 * torch.rand(n, generator=g)).numpy(); return go(w, rx.signals(ch, n, seed)), snr, sir       # the first two draws of signals()
def many(w, chs, n, seed): return np.concatenate([draw(w, c, min(BATCH, n - j), seed + 1000 * i + j // BATCH)[0] for i, c in enumerate(chs) for j in range(0, n, BATCH)])
def vector(w, o, sel):
    """per packet: correct and cycles of full search, simple stage, then every selector"""
    R = rx_sel if w == 'nb' else rc_sel; d = (rx if w == 'nb' else rc).split(o); c = cost(w, 0); a = d['ok'] if w == 'nb' else d; f = R.run(R.scores(sel[-1], d), a, [LO] * (6 if w == 'nb' else 5)); v = [f[0], R.cycles(f, c, 0), d['ok'][:, 0], np.full(len(o), c[0] + c[3] + c[5]) if w == 'nb' else c[0] + c[1] + c[2] + d['it'][:, 0] * c[3]]
    for q in sel: r = R.run(R.scores(q, d), a, q['T']); v += [r[0], R.cycles(r, cost(w, q['H']), 1)]
    return np.stack(v, 1).astype(np.float64)
def load_sel(w): return [{k: v if k == 'H' else np.array(v, np.int64) for k, v in s.items()} for s in json.load(open(HG / 'selectors.json'))[w]]   # three networks, then the linear rule
def test(w, ch, part, n):
    check(w); sel = load_sel(w); base = (950000000 if w == 'nb' else 960000000) + 1000000 * CH[w].index(ch) + 10000 * part; m = 4 + 2 * len(sel); N, S, P = np.zeros(12, int), np.zeros((12, m)), np.zeros((12, m, m)); t = time.time()
    for i in range(n // BATCH):
        o, snr, sir = draw(w, ch, BATCH, base + i); v = vector(w, o, sel); b = np.minimum((snr - (5 if w == 'nb' else 0)) // 5, 3).astype(int) * 3 + np.minimum((sir + 3) // 6, 2).astype(int)
        for q in range(12): x = v[b == q]; N[q] += len(x); S[q] += x.sum(0); P[q] += x.T @ x
        if i % 5 == 0: print(w, ch, (i + 1) * BATCH, round(time.time() - t), 's', (S.sum(0) / N.sum()).round(4).tolist(), flush=True)
    np.savez(O / f'test_{w}_{ch}_{part}.npz', n=N, s=S, p=P)
def repeat(w, r, small=1):
    check(w); base = (970000000 if w == 'nb' else 980000000 - 5000000) + 100000 * r; R, sp = (rx_sel, rx.split) if w == 'nb' else (rc_sel, rc.split); n, nt = (v // small for v in SIZE[w]); t = time.time(); D, th = sp(many(w, TR[w], n, base)), sp(many(w, TR[w], nt, base + 10000)); print('packets', round(time.time() - t), 's', flush=True); sel = []
    rx_sel.fit = lambda x, y, h, s: selector.fit(x, y, h, s, 10000 if h else 4000)
    for H in (16, 0): o = R.train(D, H, 100 + r); o['T'] = np.array(R.curve(R.scores(o, th), th['ok'] if w == 'nb' else th, cost(w, H), (MU[w],))[0]); sel.append(o); print('trained', H, round(time.time() - t), 's', o['T'], flush=True)
    res = []
    for i, ch in enumerate(CH[w]): v = np.concatenate([vector(w, draw(w, ch, BATCH, base + 20000 + 1000 * i + j)[0], sel) for j in range(max(1, 10 // small))]); res.append(dict(channel=ch, n=len(v), s=v.sum(0).tolist(), p=(v.T @ v).tolist())); print(ch, v.mean(0).round(4).tolist(), flush=True)
    json.dump(dict(receiver=w, repeat=r, sel=[{k: v if k == 'H' else v.tolist() for k, v in o.items()} for o in sel], res=res), open(O / f'repeat_{w}_{r}.json', 'w'))
def measures(w, n, s, p, nets):
    """means and 95% intervals (delta method): saved cycles, lost packets, cycles + price x lost packets against the linear rule; networks averaged"""
    m = s / n; V = (p / n - np.outer(m, m)) / n; k = len(m); e = lambda i: np.eye(k)[i]; no, nc = (sum(e(4 + 2 * j + i) for j in range(nets)) / nets for i in (0, 1)); lo, lc = e(k - 2), e(k - 1); ci = lambda x, g: (x, x - 1.96 * (g @ V @ g) ** .5, x + 1.96 * (g @ V @ g) ** .5); r = lambda a, b: ci(1 - m @ a / (m @ b), -(a / (m @ b) - b * (m @ a) / (m @ b) ** 2))
    a, b = nc + MU[w] * (e(0) - no), lc + MU[w] * (e(0) - lo); x = r(a, b); return dict(n=n, correct_full=m[0], correct_simple=m[2], correct_network=m @ no, correct_linear=m @ lo, Mcycles_full=m[1] / 1e6, saved=r(nc, e(1)), saved_linear=r(lc, e(1))[0], lost=ci(m[0] - m @ no, e(0) - no), lost_linear=m[0] - m @ lo, cost_vs_linear=(1 - x[0], 1 - x[2], 1 - x[1]))
def row(d, **k):
    for a, v in d.items(): k.update({a: v[0], a + '_lo': v[1], a + '_hi': v[2]} if isinstance(v, tuple) else {a: v})
    return k
def collect():
    import pandas as pd; T, B, Z = [], [], []
    for w in CH:
        for ch in CH[w]:
            F = [np.load(f) for f in sorted(O.glob(f'test_{w}_{ch}_*.npz')) if not f.stem.endswith('_99')]                 # part and repeat 99: rehearsals
            if F:
                n, s, p = (sum(f[k] for f in F) for k in 'nsp'); T.append(row(measures(w, n.sum(), s.sum(0), p.sum(0), 3), receiver=w, channel=ch))
                for q in range(12): B.append(row(measures(w, n[q], s[q], p[q], 3), receiver=w, channel=ch, snr_from=(5 if w == 'nb' else 0) + 5 * (q // 3), sir_from=-3 + 6 * (q % 3)))
        for f in sorted((f for f in O.glob(f'repeat_{w}_*.json') if not f.stem.endswith('_99')), key=lambda f: int(f.stem.split('_')[2])): j = json.load(open(f)); Z += [row(measures(w, x['n'], np.array(x['s']), np.array(x['p']), 1), receiver=w, repeat=j['repeat'], channel=x['channel']) for x in j['res']]
    for r, f in ((T, 'big_test'), (B, 'big_bins'), (Z, 'big_repeat')): r and pd.DataFrame(r).to_csv(HG / f'{f}.csv', index=False, float_format='%.6g')
    pd.set_option('display.width', 250); pd.set_option('display.max_columns', 40); k = ['receiver', 'channel', 'n', 'correct_full', 'correct_network', 'saved', 'saved_lo', 'saved_hi', 'lost', 'lost_lo', 'lost_hi', 'cost_vs_linear', 'cost_vs_linear_lo', 'cost_vs_linear_hi']; print(pd.DataFrame(T)[k].round(4).to_string()) if T else 0; print(pd.DataFrame(Z)[['repeat'] + k].round(4).to_string()) if Z else 0
if A_ and A_[0] == 'test': test(A_[1], A_[2], int(A_[3]), int(A_[4]))
if A_ and A_[0] == 'repeat': repeat(A_[1], int(A_[2]), *map(int, A_[3:]))
if A_ and A_[0] == 'collect': collect()
