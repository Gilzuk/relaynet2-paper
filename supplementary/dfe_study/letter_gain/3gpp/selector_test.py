"""Confirmation of the neural selector; PROTOCOL.md, part "Selector". python selector_test.py TRAINING_FOLDER -> selector.csv; training blocks from sel_data.py with the seeds 792001 to 792006, test blocks sel_test/*.npz"""
from selector import *; import pandas as pd; from pathlib import Path
HD = Path(__file__).parent; S = sys.argv[1]; torch.set_num_threads(4); g = np.random.default_rng(41); LOSS = .002
def load(f): P = [np.load(x) for x in f]; return {k: np.concatenate([p[k] for p in P]) for k in P[0]}
tr = load([f'{S}/{a}_{c}.npz' for a in ('tr', 'tr2') for c in ('EPA', 'ETU', 'robot0')]); te = {c: load([HD / f'sel_test/{c}.npz']) for c in ('EPA', 'ETU', 'robot1')}; rows = []
R = {'threshold': [rules(tr, -1)], 'linear': [rules(tr, 0)], 'network': [rules(tr, 16, q) for q in range(5)]}; ST = {k: [scores(r, tr) for r in v] for k, v in R.items()}; SE = {(k, c): [scores(r, d) for r in v] for k, v in R.items() for c, d in te.items()}
for D in (.3, 1., 3.):
    T = {k: [choose(s, tr['ok'], 1., D, LOSS) for s in v] for k, v in ST.items()}
    for c, d in te.items():
        n = len(d['ok']); O = {'no selector': [run(SE['linear', c][0], d['ok'], [-1e9] * 4, 1., D)]} | {k: [run(s, d['ok'], t, 1., D) for s, t in zip(SE[k, c], T[k])] for k in R}; w = g.multinomial(n, np.full(n, 1 / n), 1000) / n; wn = g.multinomial(5, np.full(5, .2), 1000) / 5
        A = {k: [np.stack([np.asarray(o[j], float) for o in v], 1) for j in range(4)] for k, v in O.items()}; b = lambda k, j: ((w @ A[k][j]) * wn).sum(1) if A[k][j].shape[1] == 5 else (w @ A[k][j])[:, 0]
        for k in A:
            x = [a.mean() for a in A[k]]; r = dict(decoding_per_attempt=D, channel=c, selector=k, blocks0=x[0], cost=x[1], decodings=x[2], attempts=x[3], share=x[1] / A['no selector'][1].mean())
            for o in ('no selector', 'linear'): q = np.quantile(b(k, 1) / b(o, 1), [.025, .975]); e = np.quantile(b(k, 0) - b(o, 0), [.025, .975]); r |= {f'cost_vs_{o[:2]}': x[1] / A[o][1].mean(), f'cost_vs_{o[:2]}_lo': q[0], f'cost_vs_{o[:2]}_hi': q[1], f'blocks_vs_{o[:2]}': x[0] - A[o][0].mean(), f'blocks_vs_{o[:2]}_lo': e[0], f'blocks_vs_{o[:2]}_hi': e[1]}
            rows.append(r)
d = pd.DataFrame(rows); d.to_csv(HD / 'selector.csv', index=False, float_format='%.5g')
for r in rows: print(f"{r['decoding_per_attempt']} {r['channel']:7s}{r['selector']:12s} correct {r['blocks0']:.4f} cost {r['cost']:.3f} decodings {r['decodings']:.2f} attempts {r['attempts']:.2f} | cost/no selector {r['cost_vs_no']:.3f} | cost/linear {r['cost_vs_li']:.3f} [{r['cost_vs_li_lo']:.3f}, {r['cost_vs_li_hi']:.3f}] | correct - no selector {100*r['blocks_vs_no']:+.2f} points, - linear {100*r['blocks_vs_li']:+.2f} [{100*r['blocks_vs_li_lo']:+.2f}, {100*r['blocks_vs_li_hi']:+.2f}]")
