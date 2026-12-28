"""fixed_SIR.npz -> fixed.csv: the comparisons of pair.py for the fixed-point receivers, on the same frames; error-free packets, 95% intervals over frames and networks."""
import numpy as np, pandas as pd; from pathlib import Path
HD = Path(__file__).resolve().parent; g = np.random.default_rng(37); rows = []; N = 5000
for sir in (4, 6, 8, 10, 12):
    e = np.load(HD / f'fixed_{sir}.npz')['e'].astype(int); n, l, h = e[:, :10] == 0, e[:, 10:11] == 0, e[:, 11:] == 0; R = {'network alone': n, 'pair': n | h, 'trellis 6976': h, 'classical pair': l | h}; fl = pd.read_csv(HD.parent / 'pair.csv'); fl = fl[fl.sir == sir].set_index('receiver').packets0
    wb = g.multinomial(N, np.full(N, 1 / N), 2000) / N; wr = g.multinomial(10, np.full(10, .1), 2000) / 10; m = lambda x: ((wb @ x) * wr).sum(1) if x.shape[1] == 10 else (wb @ x)[:, 0]; P = m(R['pair'] * 1.)
    r = dict(sir=sir, **{k.replace(' ', '_'): v.mean() for k, v in R.items()}, repeated=1 - n.mean(), float_pair=fl['pair'], float_search=fl['trellis 6976'])
    for k in ('trellis 6976', 'classical pair'): d = P - m(R[k] * 1.); r |= {f'gain_{k[:9].strip().replace(" ", "_")}': R['pair'].mean() - R[k].mean(), f'lo_{k[:9].strip().replace(" ", "_")}': np.quantile(d, .025), f'hi_{k[:9].strip().replace(" ", "_")}': np.quantile(d, .975)}
    rows.append(r)
d = pd.DataFrame(rows); d.to_csv(HD / 'fixed.csv', index=False, float_format='%.6g'); print(d.round(4).T.to_string())
