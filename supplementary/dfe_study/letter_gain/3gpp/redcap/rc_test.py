"""Final test of the RedCap receiver with its selector; PROTOCOL.md, part "RedCap". F: folder with the packets of rc.py.
python rc_test.py train H SEED F; python rc_test.py chip OPT H PER F -> rc_chip_OPT_H.csv (PER packets per channel, main setting); python rc_test.py test F -> rc_test.csv (test packets F/te_*.npz)"""
import pickle; from rc import *; from rc import _a; import rc_sel as R, pandas as pd; from parts import build
F = _a[-1]; CH = ('TDL-A30', 'TDL-C300', 'robot0'); TE = ('TDL-A30', 'TDL-C300', 'TDL-B100', 'robot1'); MU = (100e6, 200e6, 300e6, 400e6, 600e6, 1000e6, 2000e6, 5000e6); MAIN = MU.index(400e6)
L = lambda n, C: split(np.concatenate([np.load(f'{F}/{m}_{c}.npz')['o'] for m in n for c in C]))
JUDGE = {('-O3', 16): 1180, ('-O3', 0): 60, ('-Os', 16): 2300, ('-Os', 0): 160}; FEATURES = 20000                       # one judgement (rounded up from the chip); features per stage, an upper estimate checked by the complete runs
def costs(opt, H): return [*pd.read_csv(HR / f'parts{opt}.csv').cycles.tolist(), JUDGE[opt, H], FEATURES]
if _a[1] == 'train':
    H, seed = int(_a[2]), int(_a[3]); torch.set_num_threads(1); o = R.train(L(['tr0', 'tr1', 'tr2'], CH), H, seed); th = L(['thr'], CH); o['T'] = R.curve(R.scores(o, th), th, costs('-O3', H), MU); pickle.dump(o, open(f'{F}/sel_{H}_{seed}.pkl', 'wb')); print(H, seed, o['T'][MAIN], flush=True)
if _a[1] == 'chip':
    opt, H, per = _a[2], int(_a[3]), int(_a[4]); o = pickle.load(open(f'{F}/sel_{H}_0.pkl', 'rb')); D = [packets(k, per, 930000 + i)[0] for i, k in enumerate(CH)]; s = {k: np.concatenate([d[k] for d in D]) for k in 'YKNRC'}; d = split(go(s, lib())); t = o['T'][MAIN]; r = R.run(R.scores(o, d), d, t); n = len(s['Y'])
    hdr = f"#define NP_ {n}\n#define HID {max(H, 1)}\n#define TANH {int(H > 0)}\n#define CK {R.CK}\n" + tables() + arr('Y', 'int16_t', s['Y']) + arr('K', 'uint8_t', s['K']) + arr('N0', 'int32_t', s['N']) + arr('RN', 'int16_t', s['R'][:, 0]) + arr('BITS', 'uint8_t', s['C']) + arr('W1', 'int16_t', o['W1']) + arr('B1', 'int32_t', o['B1']) + arr('W2', 'int16_t', o['W2']) + arr('B2', 'int32_t', o['B2']) + arr('TH', 'int32_t', [max(v, -2 ** 31 + 1) for v in t]) + arr('TAB', 'int16_t', R.TAB)
    out = build('full.c', hdr, opt, f'full{H}'); B = np.array([l for l in out if len(l) == 6 and l[0].isdigit()], int); J = int([l for l in out if l and l[0] == 'J'][0][1]); assert len(B) == n; m = R.cycles(r, costs(opt, H), 1)
    print(opt, H, 'same decisions and results', np.array_equal(np.c_[r[0], r[1], r[2], r[3]].astype(int), B[:, 1:5]), 'chip/model', B[:, 5].sum() / m.sum(), 'judgement', J, 'attempts', r[1].sum(), 'of', n)
    pd.DataFrame(np.c_[B, m], columns=['packet', 'correct', 'joint_attempts', 'decoder_starts', 'iterations', 'cycles', 'cycles_from_parts']).to_csv(HR / f'rc_chip{opt}_{H}.csv', index=False, float_format='%.0f')
if _a[1] == 'test':
    torch.set_num_threads(4); M = {'linear': [pickle.load(open(f'{F}/sel_0_0.pkl', 'rb'))], 'network': [pickle.load(open(f'{F}/sel_16_{q}.pkl', 'rb')) for q in range(3)]}; HH = dict(linear=0, network=16); g = np.random.default_rng(42); rows = []
    def hull(x, y):                                                                                  # as in ../chip/rx_test.py: lower convex hull, favours the linear rule
        o = np.argsort(x); h = []
        for p in zip(x[o], y[o]):
            while len(h) > 1 and (h[-1][0] - h[-2][0]) * (p[1] - h[-2][1]) <= (h[-1][1] - h[-2][1]) * (p[0] - h[-2][0]): h.pop()
            h.append(p)
        h = np.array(h); return h[int(h[:, 1].argmin()):]
    for ch in TE:
        d = L(['te'], [ch]); n = len(d['ok']); sc = {k: [R.scores(o, d) for o in v] for k, v in M.items()}; W = g.multinomial(n, np.full(n, 1 / n), 1000).astype(np.float32) / n; Wn = g.multinomial(3, np.full(3, 1 / 3), 1000) / 3
        for opt in ('-O3', '-Os'):
            C = {k: costs(opt, HH[k]) for k in M}; b = R.run(sc['linear'][0], d, [R.LO] * 5); base = np.c_[b[0], R.cycles(b, C['linear'], 0)]; c0 = C['linear']; simple = (c0[0] + c0[1] + c0[2] + d['it'][:, 0] * c0[3]).mean(); al = lambda k: np.stack([np.stack([np.c_[r[0], R.cycles(r, C[k], 1)] for r in (R.run(s, d, t) for t in o['T'])], 1) for s, o in zip(sc[k], M[k])], 1).astype(np.float32)
            X = {k: al(k) for k in M}; m = lambda a: a.astype(np.float64).mean(0); bt = lambda a: (W @ a.reshape(n, -1)).reshape(1000, *a.shape[1:]); B0, BL, BN = bt(base.astype(np.float32)), bt(X['linear'])[:, 0], np.einsum('rq,rqpv->rpv', Wn, bt(X['network'])); p0, pl, pn = m(base), m(X['linear'])[0], m(X['network']).mean(0); eq = lambda l, c: np.interp(c, *hull(l[:, 0], l[:, 1]).T); ci = lambda v: np.quantile(v, [.025, .975])
            for i, mu in enumerate(MU):
                E = np.array([eq(l, x[i, 0]) for l, x in zip(BL, BN)]); e = eq(pl, pn[i, 0]); r = dict(channel=ch, build=opt, price=mu / 1e6, main=i == MAIN, correct_no_selector=p0[0], correct_simple=d['ok'][:, 0].mean(), correct_network=pn[i, 0], correct_linear=pl[i, 0], simple=simple / p0[1], network=pn[i, 1] / p0[1], linear_same_price=pl[i, 1] / p0[1], linear_same_correct=e / p0[1], network_vs_linear=pn[i, 1] / e, Mcycles_no_selector=p0[1] / 1e6)
                for nm, v in (('network', BN[:, i, 1] / B0[:, 1]), ('network_vs_linear', BN[:, i, 1] / E), ('lost', B0[:, 0] - BN[:, i, 0])): r[nm + '_lo'], r[nm + '_hi'] = ci(v)
                r['linear_covers'] = pl[:, 0].min() <= pn[i, 0] <= pl[:, 0].max(); rows.append(r)
                if opt == '-O3' or i == MAIN: print(ch, opt, f"{mu/1e6:5.0f}", '*' if i == MAIN else ' ', f"correct {r['correct_simple']:.4f} {p0[0]:.4f} -> {pn[i,0]:.4f} (lost {r['lost_lo']:.4f} to {r['lost_hi']:.4f}) Mcycles {p0[1]/1e6:.2f} work {r['network']:.4f} [{r['network_lo']:.4f}, {r['network_hi']:.4f}] linear {r['linear_same_correct']:.4f} ratio {r['network_vs_linear']:.4f} [{r['network_vs_linear_lo']:.4f}, {r['network_vs_linear_hi']:.4f}] covers {r['linear_covers']}", flush=True)
    pd.DataFrame(rows).to_csv(HR / 'rc_test.csv', index=False, float_format='%.5g')
