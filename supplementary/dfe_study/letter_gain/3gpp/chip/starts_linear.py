"""Network against the linear rule in the test of the stored starts, measured as in the letter (cycles at the same share of correct blocks), on the same test blocks as starts_test.py. Added after the test: starts_test.py divides by cycles + price x ALL lost blocks, also those that no receiver saves, so its 0.994 looks smaller than the 5 to 8% of the letter although the lead is the same.
python starts_linear.py run CHANNEL F OUT; python starts_linear.py collect OUT -> starts_linear.csv"""
import sys; B_ = sys.argv[1:]; sys.argv = ['x']; from starts_rx import *; MU = (20e6, 30e6, 45e6, 60e6, 80e6, 100e6, 150e6, 220e6); TE = ('EPA', 'ETU', 'EVA', 'robot1')
if B_[0] == 'run':
    ch, F, O = B_[1:]; PK = lambda n: pickle.load(open(f'{F}/{n}.pkl', 'rb')); g = np.random.default_rng(42); rows = []; vec = lambda o, d, t, C: (lambda r: np.c_[r[0], R.cycles(r, C, 1)])(R.run(R.scores(o, d), d['ok'], t))
    def same(l, n):                                                                                  # cycles of the rule at the share n[0]: lower convex hull, as in rx_test.py (favours the rule)
        h = []
        for p in l[np.argsort(l[:, 0])]:
            while len(h) > 1 and (h[-1][0] - h[-2][0]) * (p[1] - h[-2][1]) <= (h[-1][1] - h[-2][1]) * (p[0] - h[-2][0]): h.pop()
            h.append(p)
        h = np.array(h); h = h[int(h[:, 1].argmin()):]; return np.interp(n[0], h[:, 0], h[:, 1])
    for w in ('old', 'new'):
        CN, CL = (parts(w == 'new', '-O3', k) for k in ('network', 'linear')); th, d, l = load(F, w, ['th']), load(F, w, ['te'], [ch]), PK(f'{w}_0_0'); T = R.curve(R.scores(l, th), th['ok'], CL, MU); L = np.stack([vec(l, d, t, CL) for t in T], 1); N = np.stack([vec(o, d, o['T'], CN) for o in (PK(f'{w}_16_{i}') for i in range(3))], 1); n = len(L); m, k = L.mean(0), N.mean((0, 1)); b = []
        for _ in range(500): i = np.bincount(g.integers(0, n, n), minlength=n) / n; q = g.integers(0, 3, 3); a, c = np.tensordot(i, L, 1), np.tensordot(i, N, 1)[q].mean(0); b.append(c[1] / same(a, c))
        rows.append(dict(channel=ch, starts=dict(old='letter', new='new')[w], correct=k[0], Mcycles=k[1] / 1e6, network_vs_linear=k[1] / same(m, k), lo=np.quantile(b, .025), hi=np.quantile(b, .975), covered=m[:, 0].min() <= k[0] <= m[:, 0].max()))
    pd.DataFrame(rows).to_csv(f'{O}/lin_{ch}.csv', index=False); print(rows, flush=True)
if B_[0] == 'collect': r = pd.concat([pd.read_csv(f'{B_[1]}/lin_{c}.csv') for c in TE]); r.to_csv(HD / 'starts_linear.csv', index=False, float_format='%.5g'); print(r.round(4).to_string())
