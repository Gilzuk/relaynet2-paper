"""Share of the cycles of the full receiver that goes into packets it does not deliver; test packets. python wasted.py FOLDER -> wasted.csv (descriptive)"""
import sys; F = sys.argv[1]; from test import *; import pandas as pd; R = []
for w, C in (('nb', ('EPA', 'ETU', 'EVA', 'robot1')), ('rc', ('TDL-A30', 'TDL-B100', 'TDL-C300', 'robot1'))):
    for c in C: d = data(w, load(sorted(glob.glob(f'{F}/te*_{w}_{c}.npz')))[0]); g, m = out(w, d, [np.zeros_like(v) for v in best_path(w, d)], [LO] * NQ[w], 0); R.append(dict(receiver=w, channel=c, n=len(g), lost=1 - g.mean(), cycles_into_lost=m[~g].sum() / m.sum()))
pd.DataFrame(R).to_csv(HM / 'wasted.csv', index=False, float_format='%.5g'); print(pd.DataFrame(R))
