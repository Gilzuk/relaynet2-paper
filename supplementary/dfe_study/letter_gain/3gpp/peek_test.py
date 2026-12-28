"""Confirmation of the selector with a peek into the decoder; PROTOCOL.md, part "Selector with a peek". python peek_test.py TRAINING_FOLDER -> peek.csv; test blocks peek_test/*.npz (peek_data.py)"""
from peek import *; import pandas as pd; from pathlib import Path
HD = Path(__file__).parent; S = sys.argv[1]; torch.set_num_threads(4); g = np.random.default_rng(42); LOSS = .002; USE = (0, 1, 2, 3, 5, 6)
def load(f): P = [np.load(x) for x in f]; return {k: np.concatenate([p[k] for p in P]) for k in P[0]}
tr = load([f'{S}/tr_{c}.npz' for c in ('EPA', 'ETU', 'robot0')]); te = {c: load([HD / f'peek_test/{c}.npz']) for c in ('EPA', 'ETU', 'robot1')}; rows = []; R = {'linear': [rules4(tr, 0)], 'network': [rules4(tr, 16, q) for q in range(3)]}; ST = {k: [scores4(r, tr) for r in v] for k, v in R.items()}; SE = {(k, c): [scores4(r, d) for r in v] for k, v in R.items() for c, d in te.items()}
for D in (.3, 1., 3.):
    T = {k + e: [choose4(s, tr['ok'], D, LOSS, u) for s in v] for k, v in ST.items() for e, u in (('', (0, 1, 2, 3)), (' + peek', USE))}
    for c, d in te.items():
        n = len(d['ok']); O = {'no selector': [run4(SE['linear', c][0], d['ok'], [-1e9] * 7, D)]} | {k: [run4(s, d['ok'], t, D) for s, t in zip(SE[k.split()[0], c], v)] for k, v in T.items()}; w = g.multinomial(n, np.full(n, 1 / n), 1000) / n; wn = g.multinomial(3, np.full(3, 1 / 3), 1000) / 3
        A = {k: [np.stack([np.asarray(o[j], float) for o in v], 1) for j in range(4)] for k, v in O.items()}; b = lambda k, j: ((w @ A[k][j]) * wn).sum(1) if A[k][j].shape[1] == 3 else (w @ A[k][j])[:, 0]
        for k in A:
            r = dict(decoding_per_attempt=D, channel=c, selector=k, blocks0=A[k][0].mean(), work=A[k][1].mean(), decodings=A[k][2].mean(), attempts=A[k][3].mean())
            for o, nm in (('no selector', 'none'), ('linear + peek', 'linear_peek'), ('network', 'network')): q = np.quantile(b(k, 1) / b(o, 1), [.025, .975]); r |= {f'work_vs_{nm}': r['work'] / A[o][1].mean(), f'lo_{nm}': q[0], f'hi_{nm}': q[1], f'blocks_vs_{nm}': r['blocks0'] - A[o][0].mean()}
            rows.append(r); print(D, c, k.ljust(15), f"correct {r['blocks0']:.4f} ({100*r['blocks_vs_none']:+.2f}) work {r['work']:.3f} = {r['work_vs_none']:.3f} [{r['lo_none']:.3f}, {r['hi_none']:.3f}] | vs linear+peek {r['work_vs_linear_peek']:.3f} [{r['lo_linear_peek']:.3f}, {r['hi_linear_peek']:.3f}] | vs network without peek {r['work_vs_network']:.3f} [{r['lo_network']:.3f}, {r['hi_network']:.3f}]", flush=True)
pd.DataFrame(rows).to_csv(HD / 'peek.csv', index=False, float_format='%.5g')
